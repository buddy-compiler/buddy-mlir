# ===- fuse_ops.py -------------------------------------------------------------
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
# Construct op fusion pattern.
#
# ===---------------------------------------------------------------------------

from torch.fx.immutable_collections import immutable_list

from .. import DeviceType, Graph
from ..operation import (
    AddMMOp,
    AddOp,
    CloneOp,
    ExpandOp,
    FlashAttentionForCpuPrefillOp,
    GQAAttentionFusedOp,
    IndexPutOp,
    MatmulOp,
    Op,
    PermuteOp,
    PlaceholderOp,
    ScaledDotProductFlashAttentionForCpuOp,
    TransposeMatmulFusedOp,
    UnsqueezeOp,
    ViewOp,
)
from ..source_meta import merge_source_meta

classicfuse_register = {
    "transpose_matmul_fusion": TransposeMatmulFusedOp,
    "flash_attention_prefill_fusion": FlashAttentionForCpuPrefillOp,
    "gqa_attention_fusion": GQAAttentionFusedOp,
}

# TODO: classify op type for op fusion
# OP_TYPE_FUSABLE = [
#     OpType.BroadcastType, OpType.ElementwiseType, OpType.ReshapeType
# ]
# OP_TYPE_UNFUSABLE = [OpType.Unfusable, OpType.ConcatType]
# OP_TYPE_FUSABLE_BY_SPECIFIC_PASS = []
# ANCHOR_OP_TYPE = []


def decompose_addmm_to_mm_add(graph: Graph):
    """
    Decompose:

        addmm(bias, lhs, rhs)

    into:

        mm(lhs, rhs)
        add(bias, mm)

    This enables the existing classic_fuse_check() to further fuse:

        mm(lhs, permute(weight))

    into:

        fusedmm(lhs, weight)

    Finally the lowered MLIR becomes:

        linalg.matmul_transpose_b + tosa.add
    """

    for node in list(graph.body):
        if not isinstance(node, AddMMOp):
            continue

        # AddMMOp arguments should be:
        #   args[0] = bias
        #   args[1] = lhs
        #   args[2] = rhs
        #
        # Expected argument structure: [bias, lhs, rhs]
        if len(node.args) < 3:
            continue

        bias_name = str(node.args[0])
        lhs_name = str(node.args[1])
        rhs_name = str(node.args[2])

        if bias_name not in graph.node_table:
            continue
        if lhs_name not in graph.node_table:
            continue
        if rhs_name not in graph.node_table:
            continue

        bias_node = graph.node_table[bias_name]
        lhs_node = graph.node_table[lhs_name]
        rhs_node = graph.node_table[rhs_name]

        # Be conservative: only decompose addmm whose rhs is permute(weight, [1, 0]).
        # This targets the MHA Q/K/V pattern:
        #   addmm(bias, x, permute(W))
        if not isinstance(rhs_node, PermuteOp):
            continue
        if len(rhs_node.args) < 2:
            continue
        if rhs_node.args[1] != immutable_list([1, 0]):
            continue

        # Create:
        #   mm(lhs, rhs)
        mm_node = MatmulOp()
        mm_node.name = node.name + "_decomposed_mm"
        mm_node._arguments = [lhs_name, rhs_name]
        mm_node._parents = [lhs_name, rhs_name]
        mm_node._children = [node.name]
        mm_node.tensor_meta = node.tensor_meta.copy()
        mm_node._source_meta = node._source_meta

        # Create:
        #   add(bias, mm)
        #
        # Reuse the original addmm name for the AddOp.
        # This avoids changing downstream users such as view_5.
        add_node = AddOp()
        add_node.name = node.name
        add_node._arguments = [bias_name, mm_node.name]
        add_node._parents = [bias_name, mm_node.name]
        add_node._children = list(node._children)
        add_node.tensor_meta = node.tensor_meta.copy()
        add_node._source_meta = node._source_meta

        # Replace original AddMMOp in graph.body with:
        #   mm_node
        #   add_node
        idx = graph.body.index(node)
        graph.body[idx] = mm_node
        graph.body.insert(idx + 1, add_node)

        # Update node_table.
        graph.node_table[mm_node.name] = mm_node
        graph.node_table[add_node.name] = add_node

        # Update lhs children:
        #   lhs: addmm -> addmm_decomposed_mm
        if node.name in lhs_node._children:
            lhs_node._children.remove(node.name)
        if mm_node.name not in lhs_node._children:
            lhs_node._children.append(mm_node.name)

        # Update rhs children:
        #   permute: addmm -> addmm_decomposed_mm
        if node.name in rhs_node._children:
            rhs_node._children.remove(node.name)
        if mm_node.name not in rhs_node._children:
            rhs_node._children.append(mm_node.name)

        # Bias still feeds the node named "addmm", but that node is now AddOp.
        if node.name not in bias_node._children:
            bias_node._children.append(node.name)

        # Downstream children still reference "addmm".
        # Since add_node reuses node.name, usually no change is needed.
        # Keep this normalization for safety.
        for child_name in add_node._children:
            if child_name not in graph.node_table:
                continue

            child_node = graph.node_table[child_name]

            for i, arg in enumerate(child_node.args):
                if str(arg) == node.name:
                    child_node.args[i] = add_node.name

            for i, parent_name in enumerate(child_node._parents):
                if parent_name == node.name:
                    child_node._parents[i] = add_node.name


def classic_fuse_check(graph: Graph):
    """
    Function to identifies and fuses PermuteOp operations with preceding
    MatmulOp operations in a computation graph to optimize performance.

    Args:
        graph (Graph): The computation graph to analyze and optimize.

    Returns:
        None
    """
    for op in graph.body:
        pattern = None
        if isinstance(op, MatmulOp):
            parentop = [graph.node_table[str(i)] for i in op._parents]
            for target in parentop:
                if isinstance(target, PermuteOp) and target.args[
                    1
                ] == immutable_list([1, 0]):
                    pattern = target, parentop, "transpose_matmul_fusion"
        if pattern:
            transpose_matmul_fusion(
                graph, op, pattern[0], pattern[1], pattern[2]
            )


def transpose_matmul_fusion(
    graph: Graph, node, target: Op, parents: list[Op], pattern: str
):
    """
    Function to fuse some typical operations into one operation.
    Such as transpose + matmul
    Args:
    - graph (Graph): The input graph to be simplified.
    - node (Op): The operation to be fused.
    - target (Op): The target operation to be fused.
    - parents (List[Op]): The parents of the node to be fused.
    - pattern (str): The pattern of the fusion.
    Returns:
    - None: Modifies the input graph in place.
    """
    fused_op = classicfuse_register.get(pattern)()
    original_order = {op: index for index, op in enumerate(graph.body)}
    absorbed = [node]
    if target._children == [node.name]:
        absorbed.append(target)
    fused_source_meta = merge_source_meta(
        *(op._source_meta for op in sorted(absorbed, key=original_order.get))
    )
    # matmulop -> fusedmatmulopnode
    fused_op.name = "fused" + node.name
    graph.displace_node(node, fused_op)
    fused_op._source_meta = fused_source_meta
    fused_op.args.pop(fused_op.args.index(target.name))
    fused_op._parents.pop(fused_op._parents.index(target.name))
    fused_op.args.extend(target.args)

    fused_op._parents.extend(target._parents)
    targets_parent = [graph.node_table[i] for i in target._parents]
    for i in targets_parent:
        i.add_children(fused_op.name)
    target._children.pop(target._children.index(fused_op.name))

    if graph.check_delete_node(target):
        graph.delete_node(target, targets_parent)


def apply_classic_fusion(graph: Graph):
    """
    Function to fuse some typical operations into one operation and fuse
    all operations into one graph.

    Args:
    - graph (Graph): The input graph to be simplified.

    Returns:
    - None: Modifies the input graph in place.
    """
    new_op_group = []
    device = DeviceType.CPU
    # Run the first round of op fusion
    decompose_addmm_to_mm_add(graph)
    classic_fuse_check(graph)
    for op in graph.body:
        if isinstance(op, PlaceholderOp):
            continue
        new_op_group.append(op)
    graph.op_groups = {}
    graph.op_groups["subgraph0"] = new_op_group
    graph.group_map_device = {"subgraph0": device}


def simply_fuse(graph: Graph):
    """
    Function to fuse all operations into one graph.

    Args:
    - graph (Graph): The input graph to be simplified.

    Returns:
    - None: Modifies the input graph in place.
    """
    new_op_group = []
    device = DeviceType.CPU
    for op in graph.body:
        if isinstance(op, PlaceholderOp):
            continue
        new_op_group.append(op)
    graph.op_groups = {}
    graph.op_groups["subgraph0"] = new_op_group
    graph.group_map_device = {"subgraph0": device}


def flash_attention_prefill(graph: Graph):
    """
    Replace ScaledDotProductFlashAttentionForCpuOp with
    FlashAttentionForCpuPrefillOp.
    """
    new_op_group = []
    device = DeviceType.CPU
    replace_attention_op(graph)

    for op in graph.body:
        if isinstance(op, PlaceholderOp):
            continue
        new_op_group.append(op)

    graph.op_groups = {"subgraph0": new_op_group}
    graph.group_map_device = {"subgraph0": device}


def replace_attention_op(graph: Graph):
    """
    Replace ScaledDotProductFlashAttentionForCpuOp with
    FlashAttentionForCpuPrefillOp.
    """
    cnt = 1
    for op in list(graph.body):
        if isinstance(op, ScaledDotProductFlashAttentionForCpuOp):
            new_op = classicfuse_register.get(
                "flash_attention_prefill_fusion"
            )()
            new_op.name = f"FlashAttentionForCpuPrefillOp_{cnt}"
            cnt += 1
            graph.displace_node(op, new_op)


def gqa_attention_fusion(graph: Graph):
    """
    Function to fuse GQA Attention operations into one operation and fuse
    all operations into one graph.

    Args:
    - graph (Graph): The input graph to be simplified.

    Returns:
    - None: Modifies the input graph in place.
    """
    new_op_group = []
    device = DeviceType.CPU
    explicit_gqa_attention_fusion(graph)
    gqa_attention_fusion_check(graph)
    for op in graph.body:
        if isinstance(op, PlaceholderOp):
            continue
        new_op_group.append(op)
    graph.op_groups = {}
    graph.op_groups["subgraph0"] = new_op_group
    graph.group_map_device = {"subgraph0": device}


def gqa_attention_fusion_check(graph: Graph):
    """Detect GQA SDPA + KV-cache-update subgraph and fuse it.

    Two equivalent KV-write patterns are relevant for LLMs:

    1. ``View <- Clone <- Expand <- Unsqueeze <- IndexPut`` from the native
       static-cache lowering.
    2. ``View <- Clone <- Expand <- Unsqueeze <- Where`` from the transformer
       StaticCache monkey-patch used while aten index-copy support catches up.

    Only the IndexPut path is enabled here. The Where path is graph-equivalent,
    but on Tenstorrent it currently lowers to a TTNN decode kernel that can hit
    an SFPI compiler issue. Re-enable it once the backend side is fixed.
    """
    cnt = 1
    for op in graph.body:
        # === GQA Attention pattern ===
        if not isinstance(op, ScaledDotProductFlashAttentionForCpuOp):
            continue

        k_view_node = graph.node_table.get(op._parents[1], None)
        v_view_node = graph.node_table.get(op._parents[2], None)
        if not (
            isinstance(k_view_node, ViewOp) and isinstance(v_view_node, ViewOp)
        ):
            continue

        # Key branch: View <- Clone <- Expand <- Unsqueeze <- IndexPut
        k_clone = graph.node_table.get(k_view_node._parents[0], None)
        if not isinstance(k_clone, CloneOp):
            continue
        k_expand = graph.node_table.get(k_clone._parents[0], None)
        if not isinstance(k_expand, ExpandOp):
            continue
        k_cache_unsqueeze = graph.node_table.get(k_expand._parents[0], None)
        if not isinstance(k_cache_unsqueeze, UnsqueezeOp):
            continue
        k_index_put = graph.node_table.get(k_cache_unsqueeze._parents[0], None)
        if not isinstance(k_index_put, IndexPutOp):
            continue

        # Value branch: View <- Clone <- Expand <- Unsqueeze <- IndexPut
        v_clone = graph.node_table.get(v_view_node._parents[0], None)
        if not isinstance(v_clone, CloneOp):
            continue
        v_expand = graph.node_table.get(v_clone._parents[0], None)
        if not isinstance(v_expand, ExpandOp):
            continue
        v_cache_unsqueeze = graph.node_table.get(v_expand._parents[0], None)
        if not isinstance(v_cache_unsqueeze, UnsqueezeOp):
            continue
        v_index_put = graph.node_table.get(v_cache_unsqueeze._parents[0], None)
        if not isinstance(v_index_put, IndexPutOp):
            continue
        replace_gqa_attention_with_fused_op(
            graph,
            op,
            k_view_node,
            k_clone,
            k_expand,
            k_cache_unsqueeze,
            k_index_put,
            v_view_node,
            v_clone,
            v_expand,
            v_cache_unsqueeze,
            v_index_put,
            "gqa_attention_fusion",
            unique_index=cnt,
        )
        cnt += 1


def replace_gqa_attention_with_fused_op(
    graph: Graph,
    sdpa_node: Op,
    k_view: Op,
    k_clone: Op,
    k_expand: Op,
    k_cache_unsqueeze: Op,
    k_index_put: Op,
    v_view: Op,
    v_clone: Op,
    v_expand: Op,
    v_cache_unsqueeze: Op,
    v_index_put: Op,
    pattern: str,
    unique_index: int = 1,
):
    """
    Fuse GQA subgraph
    into one GQAAttentionFusedOp.
    """
    fused_cls = classicfuse_register.get(pattern)
    fused_op = fused_cls()
    fused_op.name = f"GQAAttentionFusedOp_{unique_index}"

    original_order = {op: index for index, op in enumerate(graph.body)}
    absorbed = [sdpa_node]
    for branch in (
        (k_view, k_clone, k_expand, k_cache_unsqueeze),
        (v_view, v_clone, v_expand, v_cache_unsqueeze),
    ):
        removed_names = set()
        for index, branch_node in enumerate(branch):
            if index == 0 or all(
                child in removed_names for child in branch_node._children
            ):
                absorbed.append(branch_node)
                removed_names.add(branch_node.name)
            else:
                break
    fused_source_meta = merge_source_meta(
        *(op._source_meta for op in sorted(absorbed, key=original_order.get))
    )

    # replace SDPA node with GQAAttentionFusedOp
    graph.displace_node(sdpa_node, fused_op)
    fused_op._source_meta = fused_source_meta

    # clear old KV View input inherited by SDPA
    # assume sdpa_node.args[0] is Query, keep unchanged
    # args[1] and args[2] are k_view and v_view, need to pop
    fused_op.args.pop(fused_op.args.index(k_view.name))
    fused_op._parents.pop(fused_op._parents.index(k_view.name))
    fused_op.args.pop(fused_op.args.index(v_view.name))
    fused_op._parents.pop(fused_op._parents.index(v_view.name))

    for k_parent in k_cache_unsqueeze._parents:
        fused_op._parents.append(k_parent)
        fused_op.args.append(k_parent)
        k_parent_node = graph.node_table.get(k_parent)
        if (
            k_parent_node is not None
            and fused_op.name not in k_parent_node._children
        ):
            k_parent_node.add_children(fused_op.name)
    for v_parent in v_cache_unsqueeze._parents:
        fused_op._parents.append(v_parent)
        fused_op.args.append(v_parent)
        v_parent_node = graph.node_table.get(v_parent)
        if (
            v_parent_node is not None
            and fused_op.name not in v_parent_node._children
        ):
            v_parent_node.add_children(fused_op.name)

    k_view._children.clear()
    if graph.check_delete_node(k_view):
        graph.delete_node(k_view, [k_clone])
    if graph.check_delete_node(k_clone):
        graph.delete_node(k_clone, [k_expand])
    if graph.check_delete_node(k_expand):
        graph.delete_node(k_expand, [k_cache_unsqueeze])
    if graph.check_delete_node(k_cache_unsqueeze):
        k_unsqueeze_parents = [
            graph.node_table.get(p, None) for p in k_cache_unsqueeze._parents
        ]
        graph.delete_node(k_cache_unsqueeze, k_unsqueeze_parents)

    # Note: We don't delete IndexPut operations here. They will be handled
    # by the OutputOp filtering in gqa_attention_fusion() which removes
    # index_put outputs from the graph output.

    v_view._children.clear()
    if graph.check_delete_node(v_view):
        graph.delete_node(v_view, [v_clone])
    if graph.check_delete_node(v_clone):
        graph.delete_node(v_clone, [v_expand])
    if graph.check_delete_node(v_expand):
        graph.delete_node(v_expand, [v_cache_unsqueeze])
    if graph.check_delete_node(v_cache_unsqueeze):
        v_unsqueeze_parents = [
            graph.node_table.get(p, None) for p in v_cache_unsqueeze._parents
        ]
        graph.delete_node(v_cache_unsqueeze, v_unsqueeze_parents)

    # Keep both IndexPut ops alive. GQAAttentionFusedOp now uses them as direct
    # parents and deleting either one here can leave dangling parent names.


def explicit_gqa_attention_fusion(graph: Graph):
    """Fuse decomposed FP16 decode attention before MLIR export.

    Recognize QK + additive mask -> FP32 stable softmax -> FP16 PV, with
    grouped KV expansion. Q is already scaled; keep that multiply (and its
    FP16 rounding) outside the fused operation. Shapes are derived from the
    graph, not a model/template. Return the number of fused regions.
    """
    from ..operation import (
        AmaxOp,
        BatchMatmulOp,
        ConvertElementTypeOp,
        DivOp,
        ExpOp,
        SubOp,
        SumDimOp,
    )
    from ..type import TensorDType

    class NoMatch(Exception):
        pass

    def require(condition):
        if not condition:
            raise NoMatch

    def shape(node):
        return tuple(node.tensor_meta.get("shape", ()))

    def dtype(node):
        return node.tensor_meta.get("dtype")

    count = 0
    for root in list(graph.body):
        if not isinstance(root, ViewOp) or len(shape(root)) != 4:
            continue
        absorbed = set()

        def get(name, cls, absorbed=absorbed):
            node = graph.node_table.get(str(name))
            require(isinstance(node, cls))
            absorbed.add(node)
            return node

        def flattened(name):
            view = get(name, ViewOp)
            expand = get(view.args[0], ExpandOp)
            source = graph.node_table[str(expand.args[0])]
            dims = shape(source)
            require(len(dims) == 4 and shape(expand) == dims)
            require(shape(view) == (dims[0] * dims[1], dims[2], dims[3]))
            return source

        def unrepeated(node, target):
            view = get(node.name, ViewOp)
            clone = get(view.args[0], CloneOp)
            expand = get(clone.args[0], ExpandOp)
            unsqueeze = get(expand.args[0], UnsqueezeOp)
            require(unsqueeze.args[1] == 2)
            source = graph.node_table[str(unsqueeze.args[0])]
            dims = shape(source)
            require(len(dims) == 4 and dims[0] == target[0])
            require(dims[1] > 0 and target[1] % dims[1] == 0)
            require(dims[2:] == target[2:] and shape(view) == target)
            require(shape(unsqueeze) == (dims[0], dims[1], 1, *dims[2:]))
            require(
                shape(expand)
                == (dims[0], dims[1], target[1] // dims[1], *dims[2:])
            )
            require(shape(clone) == shape(expand))
            require(dtype(source) == TensorDType.Float16)
            return source

        try:
            batch, heads, rows, dim = shape(root)
            require(
                rows == 1
                and dim % 16 == 0
                and dtype(root) == TensorDType.Float16
            )
            pv = get(root.args[0], BatchMatmulOp)
            require(shape(pv) == (batch * heads, rows, dim))
            probs = flattened(pv.args[0])
            cast_back = get(probs.name, ConvertElementTypeOp)
            require(dtype(cast_back) == TensorDType.Float16)
            divide = get(cast_back.args[0], DivOp)
            exponential = get(divide.args[0], ExpOp)
            total = get(divide.args[1], SumDimOp)
            require(total.args == [exponential.name, [-1], True])
            sub = get(exponential.args[0], SubOp)
            maximum = get(sub.args[1], AmaxOp)
            cast_up = get(sub.args[0], ConvertElementTypeOp)
            require(maximum.args == [cast_up.name, [-1], True])
            require(dtype(cast_up) == TensorDType.Float32)
            require(
                all(
                    dtype(n) == TensorDType.Float32
                    for n in [divide, exponential, total, sub, maximum]
                )
            )
            add = get(cast_up.args[0], AddOp)
            require(len(add.args) == 2 and add.kwargs.get("alpha", 1) == 1)
            qk_view = get(add.args[0], ViewOp)
            qk = get(qk_view.args[0], BatchMatmulOp)
            query = flattened(qk.args[0])
            transpose = get(flattened(qk.args[1]).name, PermuteOp)
            require(list(transpose.args[1]) == [0, 1, 3, 2])
            repeated_k = graph.node_table[str(transpose.args[0])]
            require(len(shape(repeated_k)) == 4)
            length = shape(repeated_k)[2]
            require(length > 0 and length % 16 == 0)
            target = (batch, heads, length, dim)
            key = unrepeated(repeated_k, target)
            value = unrepeated(flattened(pv.args[1]), target)
            require(shape(key) == shape(value))
            require(
                shape(query) == (batch, heads, 1, dim)
                and dtype(query) == TensorDType.Float16
            )
            require(shape(qk) == (batch * heads, 1, length))
            require(shape(qk_view) == (batch, heads, 1, length))
            require(
                shape(add) == shape(qk_view)
                and dtype(add) == TensorDType.Float16
            )
            mask = graph.node_table[str(add.args[1])]
            require(
                shape(mask)
                in ((batch, 1, 1, length), (batch, heads, 1, length))
            )
            require(dtype(mask) == TensorDType.Float16)
        except (NoMatch, KeyError, IndexError):
            continue

        fused = GQAAttentionFusedOp()
        fused.name = root.name + "_gqa"
        source_meta = merge_source_meta(
            *(n._source_meta for n in graph.body if n in absorbed or n is root)
        )
        graph.displace_node(root, fused)
        for parent in list(fused._parents):
            producer = graph.node_table[parent]
            producer._children[:] = [
                n for n in producer._children if n != fused.name
            ]
        fused._arguments = [query.name, key.name, value.name]
        fused._args_index = [0, 0, 0]
        fused._keyword_arguments = {
            "attn_mask": mask.name,
            "scale": 1.0,
            "kv_splits": 1,
        }
        fused._parents = [query.name, key.name, value.name, mask.name]
        fused._tensor_meta = {
            "shape": [shape(root)],
            "dtype": [TensorDType.Float16],
        }
        fused._source_meta = source_meta
        for name in fused._parents:
            graph.node_table[name].add_children(fused.name)
        for node in reversed(list(graph.body)):
            if node in absorbed and not node._children:
                graph.delete_node(
                    node, [graph.node_table[p] for p in node._parents]
                )
        count += 1
    return count
