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
# Pack matrix weights for IME prefill (GEMM) and decode (GEMV).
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


def _pack_ime_panel(weight, width):
    """Store [N/width, K/8, width/8, N8, K8] with the original logical shape."""
    k, n = weight.shape
    return (
        weight.detach()
        .reshape(k // 8, 8, n // width, width // 8, 8)
        .permute(2, 0, 3, 4, 1)
        .contiguous()
        .reshape(k, n)
    )


def _prefill_panels(graph: Graph, ime_widths: dict) -> dict[int, int]:
    """Validate every consumer before rewriting any parameter binding."""
    import torch

    from ..type import TensorDType

    params = graph._params_ref
    if params is None:
        raise ValueError("IME packing requires bound parameters")
    indices = {param.name: i for i, param in enumerate(graph.params)}
    selected = {}
    for op in graph.body:
        rhs = _WEIGHT_OPERAND.get(type(op))
        if rhs is None:
            continue
        weight = graph.node_table[op.args[rhs]]
        dims = tuple(weight.tensor_meta["shape"])
        if len(dims) != 2 or len(op.tensor_meta["shape"]) != 2:
            continue
        k, n = dims
        rows = op.tensor_meta["shape"][0]
        width = ime_widths.get(f"{k}x{n}")
        if not width or rows < 8 or rows % 8:
            continue
        idx = indices.get(weight.name)
        if (
            idx is None
            or idx in selected
            or len(weight._children) != 1
            or weight.tensor_meta["dtype"] != TensorDType.Float16
            or width != 32
            or k % 8
            or n % width
            or params[idx].dtype != torch.float16
            or tuple(params[idx].shape) != dims
        ):
            raise ValueError(f"Invalid or shared IME GEMM weight {weight.name}")
        selected[idx] = width
    return selected


def pack_prefill_matmul_weights(
    graph: Graph, ime_widths: dict, *, shared_graphs=()
) -> list[int]:
    """Pack each projection once for graphs sharing an ordered weight buffer.

    A parameter may have one compatible GEMM consumer in each graph. Reject
    mismatched layouts or bindings before replacing any graph's parameters.
    """
    panels = _prefill_panels(graph, ime_widths)
    params = graph._params_ref
    bindings = [params]
    for other in shared_graphs:
        if _prefill_panels(other, ime_widths) != panels:
            raise ValueError("Incompatible IME projection layouts")
        other_params = other._params_ref
        if any(
            other_params[i].data_ptr() != params[i].data_ptr()
            or other_params[i].shape != params[i].shape
            or other_params[i].stride() != params[i].stride()
            for i in panels
        ):
            raise ValueError("Expected shared IME projection weights")
        bindings.append(other_params)
    for idx, width in panels.items():
        packed = _pack_ime_panel(params[idx], width)
        for binding in bindings:
            binding[idx] = packed
    return list(panels)


def mark_packed_ime_arguments(subgraph, names):
    """Bind packed panels by input name, independent of blob order."""
    if not names:
        return
    import buddy_mlir.ir as ir

    if not names.issubset(node.name for node in subgraph.inputs):
        raise ValueError("Packed IME weight missing from subgraph inputs")
    module = subgraph._imported_module
    with module.context:
        (func,) = module.body.operations
        try:
            existing = func.attributes["arg_attrs"]
        except KeyError:
            existing = None
        attrs = []
        for index, node in enumerate(subgraph.inputs):
            arg = (
                {item.name: item.attr for item in existing[index]}
                if existing is not None
                else {}
            )
            if node.name in names:
                arg["buddy.ime_n32k8"] = ir.UnitAttr.get()
            attrs.append(ir.DictAttr.get(arg))
        func.attributes["arg_attrs"] = ir.ArrayAttr.get(attrs)
        module.operation.verify()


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
            graph._params_ref[index] = _pack_ime_panel(weight, width)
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
