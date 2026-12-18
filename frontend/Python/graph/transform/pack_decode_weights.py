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

from .. import Graph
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

    ONLY call this on the decode graph. Prefill's matmul kernel expects
    row-major B and would read packed bytes as if they were row-major, without
    complaint. What keeps it safe is that this *rebinds* entries in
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


def pack_quantized_matmul_weights(graphs, vecsize=64):
    """Pack shared W8A16 parameters once for all consuming graphs.

    Recognize parameter -> FP16 cast -> per-column scale -> matmul at graph
    level. Validate every INT8 parameter/consumer in every graph before any
    mutation. Both phases receive the same packed tensor object. The graph
    retains logical [K,N] shapes; the lowering carries the explicit panel
    attribute to the dedicated GEMV/GEMM passes. No wrapper IR is inspected.
    """
    import torch

    from ..operation import ConvertElementTypeOp, MulOp
    from ..type import TensorDType

    if type(vecsize) is not int or vecsize <= 0:
        raise ValueError("Panel width must be a positive integer")
    plans = []
    sources = {}
    for graph in graphs:
        if graph._params_ref is None:
            raise ValueError("Packing requires imported graph parameters")
        indices = {node.name: i for i, node in enumerate(graph.params)}
        plan = {}
        for node in graph.body:
            if not isinstance(node, MatmulOp):
                continue
            mul = graph.node_table.get(str(node.args[1]))
            if not isinstance(mul, MulOp):
                continue
            for cast_name, scale_name in (mul.args, mul.args[::-1]):
                cast = graph.node_table.get(str(cast_name))
                if not isinstance(cast, ConvertElementTypeOp):
                    continue
                index = indices.get(str(cast.args[0]))
                if index is None:
                    continue
                weight = graph._params_ref[index]
                if weight.dtype != torch.int8:
                    continue
                scale = graph.node_table.get(str(scale_name))
                placeholder = graph.node_table[str(cast.args[0])]
                if "packed_panel" in node.kwargs:
                    raise ValueError("Matmul weight is already packed")
                if (
                    weight.dim() != 2
                    or not weight.is_contiguous()
                    or cast.tensor_meta["dtype"] != TensorDType.Float16
                    or not isinstance(scale, PlaceholderOp)
                    or scale.tensor_meta["dtype"] != TensorDType.Float16
                    or tuple(scale.tensor_meta["shape"]) != (1, weight.shape[1])
                    or weight.shape[1] % vecsize
                    or weight.shape[0] % 128
                    or set(placeholder._children) != {cast.name}
                    or set(cast._children) != {mul.name}
                    or set(mul._children) != {node.name}
                ):
                    raise ValueError("Unsupported W8A16 packed weight/consumer")
                if index in plan:
                    raise ValueError("Repeated INT8 weight consumer")
                key = (weight.data_ptr(), tuple(weight.shape))
                sources[key] = weight
                plan[index] = (key, node)
                break
        expected = {
            i for i, p in enumerate(graph._params_ref) if p.dtype == torch.int8
        }
        if set(plan) != expected or not expected:
            raise ValueError(
                "Not every INT8 parameter has a supported matmul consumer"
            )
        plans.append(plan)
    if not plans or any(
        {v[0] for v in p.values()} != set(sources) for p in plans
    ):
        raise ValueError("Graphs do not share the same INT8 weight set")

    packed = {}
    for key, weight in sources.items():
        k, n = weight.shape
        data = (
            weight.detach()
            .reshape(k, n // vecsize, vecsize)
            .permute(1, 0, 2)
            .contiguous()
        )
        if not torch.equal(data.permute(1, 0, 2).reshape(k, n), weight):
            raise RuntimeError("Packed weight round-trip failed")
        packed[key] = data.reshape(k, n)
    for graph, plan in zip(graphs, plans):
        for index, (key, node) in plan.items():
            graph._params_ref[index] = packed[key]
            node.kwargs["packed_panel"] = vecsize
    return [sorted(plan) for plan in plans]
