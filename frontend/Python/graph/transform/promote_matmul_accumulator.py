# ===- promote_matmul_accumulator.py -------------------------------------------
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
# Accumulate f16 and bf16 matmuls in f32.
#
# ===---------------------------------------------------------------------------

from .. import Graph
from ..operation import ConvertElementTypeOp, MatmulOp
from ..type import TensorDType

_HALF = (TensorDType.Float16, TensorDType.BFloat16)


def promote_matmul_accumulator(graph: Graph):
    """Make each f16 or bf16 MatmulOp of `graph` accumulate in f32: the
    matmul multiplies its half operands into an f32 result, and a
    ConvertElementTypeOp rounds that result to the half type once, after the
    whole reduction.

    A matrix unit that multiplies half operands into f32 tiles (the XSAI
    mma, docs/XSAIAMEQwen3.md) computes such a matmul as it is.

    The ConvertElementTypeOp takes the matmul's name, so its users are
    unchanged; the matmul is renamed `<name>_f32`. Run it after fusion
    (apply_classic_fusion turns a matmul of a transposed operand into a
    TransposeMatmulFusedOp, which keeps its type): it adds the conversion to
    the op group of the matmul."""
    for node in list(graph.body):
        if not isinstance(node, MatmulOp):
            continue
        half = node.tensor_meta["dtype"]
        if half not in _HALF:
            continue
        name = node.name
        node.name = f"{name}_f32"

        convert = ConvertElementTypeOp()
        convert.name = name
        convert._arguments = [node.name, half]
        convert._parents = [node.name]
        convert._children = node._children
        convert._tensor_meta = dict(node.tensor_meta)
        convert._source_meta = node._source_meta

        node._children = [name]
        node._tensor_meta = dict(node.tensor_meta, dtype=TensorDType.Float32)
        for parent in node._parents:
            children = graph.node_table[parent]._children
            children[:] = [
                node.name if child == name else child for child in children
            ]

        graph.node_table[node.name] = node
        graph.node_table[name] = convert
        graph.body.insert(graph.body.index(node) + 1, convert)
        for group in graph.op_groups.values():
            if node in group:
                group.insert(group.index(node) + 1, convert)
