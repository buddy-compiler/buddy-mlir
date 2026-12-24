# ===- pack_decode_weights.py --------------------------------------------------
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===---------------------------------------------------------------------------
#
# Repack matmul weights into N-panel layout for the decode (m == 1, GEMV) phase.
# See docs/DecodeWeightPacking.md.
#
# ===---------------------------------------------------------------------------

from .. import Graph, NodeType
from ..operation import AddMMOp, MatmulOp, PlaceholderOp

# Which operand is the weight (B in A @ B): mm(lhs, rhs), addmm(bias, lhs, rhs).
# Both op types matter -- Qwen2's q/k/v projections carry a bias and so import as
# AddMMOp, everything else as MatmulOp -- and missing one is not a missed
# optimisation but a wrong model; see the all-or-nothing check at the end.
_WEIGHT_OPERAND = {MatmulOp: 1, AddMMOp: 2}


def pack_decode_matmul_weights(
    graph: Graph, vecsize: int = 32, ime_shapes=None, ime_widths=None
):
    """Rewrite every matmul weight in `graph` into panel-blocked layout:

        Bpacked[n / V][k][n % V] == B[k, n]        V = vecsize

    The declared shape stays [K, N]; only the byte order changes, so nothing
    downstream sees a difference. -matmul-vectorization-decode-packed is the
    kernel that reads it. See docs/DecodeWeightPacking.md for why.

    Call this on the decode graph. Only share the packed A100 panels with
    prefill when its GEMM lowering explicitly consumes the same packed layout.
    Ordinary prefill expects row-major B. This function *rebinds* entries in
    `graph._params_ref` -- a per-graph list -- rather than mutating the tensors,
    which prefill's graph still shares by reference. Do not "optimise" the clone
    away into an in-place permute.

    Args:
        graph (Graph): the decode Graph. Mutated in place.
        vecsize (int): panel width. Must equal the vector-size given to
            -matmul-vectorization-decode-packed, and must divide every
            RVV-packed weight's N.
        ime_shapes: optional KxN strings. Selected weights use A100
            [N/width][K/8][width/8][8][8] layout; all other weights keep the RVV
            panel layout. The compiler's IME selection must match this list.
        ime_widths: panel width per selected shape (legacy default: 32).

    Returns:
        list[int]: indices into graph._params_ref that were repacked.
    """
    if graph._params_ref is None:
        raise RuntimeError(
            "pack_decode_matmul_weights: graph has no _params_ref; it can "
            "only run on a graph imported with its parameters."
        )

    # graph.params[i] is the placeholder for graph._params_ref[i], so a name
    # gives the index outright. (Matching on shape and dtype, the way
    # eliminate_transpose does, is ambiguous the moment two weights share a
    # shape -- and here many do.)
    name_to_index = {p.name: i for i, p in enumerate(graph.params)}

    ime_shapes = set(ime_shapes or [])
    widths = dict.fromkeys(ime_shapes, 32) if ime_widths is None else ime_widths
    if set(widths) != ime_shapes:
        raise ValueError("IME packing widths must match selected shapes")
    packed_indices = []
    unpacked = 0
    for node in graph.body:
        operand = _WEIGHT_OPERAND.get(type(node))
        if operand is None or len(node.args) <= operand:
            continue

        weight_name = str(node.args[operand])
        index = name_to_index.get(weight_name)
        if index is None or not isinstance(
            graph.node_table.get(weight_name), PlaceholderOp
        ):
            unpacked += 1  # B is a computed value: nothing static to prepack.
            continue
        if index in packed_indices:
            # Packing it twice would apply the permutation twice.
            raise RuntimeError(
                f"pack_decode_matmul_weights: weight '{weight_name}' feeds "
                "more than one matmul; refusing to pack it twice."
            )

        weight = graph._params_ref[index]
        if weight.dim() != 2:
            unpacked += 1
            continue
        k, n = weight.shape
        width = widths.get(f"{k}x{n}")
        if width is None and n % vecsize != 0:
            raise RuntimeError(
                f"pack_decode_matmul_weights: weight '{weight_name}' has "
                f"N={n}, not divisible by vecsize={vecsize}."
            )

        # Rebind, never mutate: prefill's graph holds the same tensor object.
        if width is not None:
            if width not in (8, 16, 24, 32) or n % width or k % 8:
                raise RuntimeError(
                    f"Invalid A100 GEMV width {width} for {k}x{n}"
                )
            # Store [N/width, K/8, width/8, N8, K8] in the weight blob.
            graph._params_ref[index] = (
                weight.detach()
                .reshape(k // 8, 8, n // width, width // 8, 8)
                .permute(2, 0, 3, 4, 1)
                .contiguous()
                .reshape(k, n)
            )
        else:
            graph._params_ref[index] = (
                weight.detach()
                .reshape(k, n // vecsize, vecsize)
                .permute(1, 0, 2)
                .contiguous()
                .reshape(k, n)
            )
        packed_indices.append(index)

    # The packed kernel selects per matmul, by shape; it cannot tell a packed
    # weight from a plain one. So packing *every* matmul weight is not a nicety
    # but the precondition for compiling this graph with it -- one weight left
    # behind is a wrong model, with no crash and no failing test.
    if unpacked:
        raise RuntimeError(
            f"pack_decode_matmul_weights: {unpacked} matmul(s) in this graph "
            f"take a weight that could not be packed ({len(packed_indices)} "
            "were packed). The packed decode kernel cannot distinguish them "
            "and would read those weights as if they were panel-packed. "
            "Either make them packable or do not pack this graph."
        )

    return packed_indices


def align_graph_parameters(reference, params, graph, graph_params):
    """Rebuild the wrapper in reference order, retaining unused parameter slots."""
    # GraphDriver uses placeholder order to compute offsets. Align by the
    # original parameter objects before packing rebinds the decode tensors.
    nodes = dict(zip(graph_params, graph.params, strict=True))
    if (
        len(nodes) != len(graph_params)
        or len(set(params)) != len(params)
        or not nodes.keys() <= set(params)
    ):
        raise ValueError(
            "Stage parameters must be a unique subset of the reference graph"
        )
    shared = Graph(graph._ops_registry, graph._func_name)
    for i, (param, meta) in enumerate(
        zip(params, reference.params_shapes, strict=True)
    ):
        node = nodes.get(param)
        if node is None:
            # Keep the offset of subsequent parameters in the shared blob.
            node = PlaceholderOp()
            node.name = f"unused_shared_weight_{i}"
            node.tensor_meta = meta
        shared.add_node(node, NodeType.FakeNode)
    for node in graph.inputs:
        shared.add_node(node, NodeType.InputNode)
    for node in graph.body:
        if not isinstance(node, PlaceholderOp):
            shared.add_node(node)
    return shared


def _projection_weights(graph, params, shapes, *, single_row):
    """Identify packed parameters by identity and reject incompatible uses."""
    bindings = {
        node.name: param
        for node, param in zip(graph.params, params, strict=True)
    }
    projections = {}
    for node in graph.body:
        rhs = _WEIGHT_OPERAND.get(type(node))
        if rhs is None:
            continue
        name = str(node.args[rhs])
        weight = bindings.get(name)
        if weight is None or weight.dim() != 2:
            raise ValueError("Shared projections require a static matrix RHS")
        k, n = weight.shape
        if f"{k}x{n}" not in shapes:
            raise ValueError(f"Unconfigured projection {k}x{n}")
        lhs = graph.node_table[str(node.args[rhs - 1])]
        rows, inner = lhs.tensor_meta["shape"]
        if inner != k or (single_row and rows != 1):
            raise ValueError("Incompatible shared projection dimensions")
        if name in projections:
            raise ValueError(f"Multiple projections share parameter {name}")
        projections[name] = node

    # Check uses outside the RHS position too, including graph outputs
    # (OutputOp has arguments but no parent edges).
    for node in graph.body:
        args = [arg for arg in node.args if isinstance(arg, str)]
        for name in set(node.parents).union(args) & projections.keys():
            if projections[name] is not node or args.count(name) != 1:
                raise ValueError(
                    f"Non-projection use of packed parameter {name}"
                )
    return {bindings[name] for name in projections}


def pack_shared_matmul_weights(prefill, decode, ime_shapes, *, extra_pairs=()):
    """Check each prefill/decode pair before packing the common RHS once.

    Each stage is a (graph, original parameters) pair. The matrices keep
    their logical shape, so a shape match alone cannot establish sharing.
    Return replacement tensors keyed by the original parameter objects.
    """
    shapes = set(ime_shapes)
    graph, params = decode
    selected = _projection_weights(graph, params, shapes, single_row=True)
    consumers = [(prefill, False)]
    for full, step in extra_pairs:
        consumers.extend([(full, False), (step, True)])
    for stage, single in consumers:
        weights = _projection_weights(*stage, shapes, single_row=single)
        if weights != selected:
            raise ValueError("Shared stages use different projection weights")
    indices = pack_decode_matmul_weights(graph, ime_shapes=shapes)
    return {params[i]: graph._params_ref[i] for i in indices}
