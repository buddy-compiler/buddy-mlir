# ===- utils.py ----------------------------------------------------------------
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
# The element utils of mlir element type and attribute.
#
# ===---------------------------------------------------------------------------

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, linalg, scf, tensor

from ..graph import TensorDType

LARGE_SPLAT_TENSOR_ELEMENT_THRESHOLD = 10_000
LARGE_ZERO_TENSOR_ELEMENT_THRESHOLD = LARGE_SPLAT_TENSOR_ELEMENT_THRESHOLD


def _argument(node, index, name, default=None):
    if len(node.args) > index:
        return node.args[index]
    return getattr(node, "kwargs", {}).get(name, default)


def _index(value):
    kind = ir.IndexType.get()
    return arith.ConstantOp(kind, ir.IntegerAttr.get(kind, value)).result


def _loops(bounds, states, body, indices=()):
    if not bounds:
        return body(indices, states)
    lower, upper, step = bounds[0]
    loop = scf.ForOp(lower, upper, step, iter_args=states)
    with ir.InsertionPoint(loop.body):
        result = _loops(
            bounds[1:],
            list(loop.inner_iter_args),
            body,
            (*indices, loop.induction_variable),
        )
        scf.YieldOp(result)
    return list(loop.results)


def _integer_sign_cast(value, target_type):
    if value.type == target_type:
        return value
    return ir.Operation.create(
        "builtin.unrealized_conversion_cast",
        operands=[value],
        results=[target_type],
    ).results[0]


def _static_element_count(shape: list[int]) -> int | None:
    if not shape:
        return 1
    count = 1
    for dim in shape:
        try:
            dim = int(dim)
        except (TypeError, ValueError):
            return None
        if dim < 0:
            return None
        count *= dim
    return count


def zero_tensor_value(
    shape: list[int],
    element_type: ir.Type,
    zero_attr: ir.Attribute,
    element_threshold: int = LARGE_ZERO_TENSOR_ELEMENT_THRESHOLD,
) -> ir.Value:
    """Create a zero tensor value without materializing huge f32 literals."""
    return splat_tensor_value(shape, element_type, zero_attr, element_threshold)


def splat_tensor_value(
    shape: list[int],
    element_type: ir.Type,
    element_attr: ir.Attribute,
    element_threshold: int = LARGE_SPLAT_TENSOR_ELEMENT_THRESHOLD,
) -> ir.Value:
    """Create a splat tensor without materializing huge f32 literals."""
    tensor_type = ir.RankedTensorType.get(shape, element_type)
    element_count = _static_element_count(shape)
    if (
        element_count is not None
        and element_count >= element_threshold
        and isinstance(element_type, ir.F32Type)
    ):
        scalar = arith.ConstantOp(element_type, element_attr).result
        empty = tensor.EmptyOp(shape, element_type).result
        return linalg.fill(scalar, outs=[empty])

    attr = ir.DenseElementsAttr.get_splat(tensor_type, element_attr)
    return arith.ConstantOp(tensor_type, attr).result


def mlir_element_type_get(type_name):
    """
    Get the mlir element type base on TensorDType's enum type.
    Args:
        type_name: The TensorDType's enum type.
    """
    match type_name:
        case TensorDType.Float16:
            return ir.F16Type.get()
        case TensorDType.BFloat16:
            return ir.BF16Type.get()
        case TensorDType.Float32:
            return ir.F32Type.get()
        case TensorDType.Float64:
            return ir.F64Type.get()
        case TensorDType.Complex64:
            return ir.ComplexType.get(ir.F32Type.get())
        case TensorDType.Complex128:
            return ir.ComplexType.get(ir.F64Type.get())
        case TensorDType.Int8:
            return ir.IntegerType.get_signless(8)
        case TensorDType.Int32:
            return ir.IntegerType.get_signless(32)
        case TensorDType.UInt8:
            return ir.IntegerType.get_unsigned(8)
        case TensorDType.UInt64:
            return ir.IntegerType.get_unsigned(64)
        case TensorDType.Int64:
            return ir.IntegerType.get_signless(64)
        case TensorDType.Bool:
            return ir.IntegerType.get_signless(1)
        case _:
            raise NotImplementedError(f"Unsupported dtype {type_name}")


def mlir_element_attr_get(type_name, value):
    """
    Get the mlir element attribute base on TensorDType's enum type and value.
    Args:
        type_name: The TensorDType's enum type.
        value: The real value for mlir element attribute.
    """
    match type_name:
        case TensorDType.Float16:
            return ir.FloatAttr.get(ir.F16Type.get(), value)
        case TensorDType.BFloat16:
            return ir.FloatAttr.get(ir.BF16Type.get(), value)
        case TensorDType.Float32:
            return ir.FloatAttr.get(ir.F32Type.get(), value)
        case TensorDType.Float64:
            return ir.FloatAttr.get(ir.F64Type.get(), value)
        case TensorDType.Int8:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_signless(8), int(value)
            )
        case TensorDType.Int32:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_signless(32), int(value)
            )
        case TensorDType.UInt8:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_unsigned(8), int(value)
            )
        case TensorDType.UInt64:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_unsigned(64), int(value)
            )
        case TensorDType.Int64:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_signless(64), int(value)
            )
        case TensorDType.Bool:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_signless(1), int(value)
            )
        case _:
            raise NotImplementedError(
                f"Unsupported dtype for attribute {type_name}"
            )
