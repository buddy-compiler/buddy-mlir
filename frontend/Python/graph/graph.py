# ===- graph.py ----------------------------------------------------------------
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
# This is the graph level of the Buddy Compiler frontend.
#
# ===---------------------------------------------------------------------------

import contextlib
import ctypes
import functools
from collections.abc import Collection
from enum import Enum, auto
from pathlib import Path
from types import FunctionType
from typing import TYPE_CHECKING

import buddy_mlir.dialects.func as func
import buddy_mlir.ir as ir
import numpy as np
import torch
from buddy_mlir import runtime as rt
from buddy_mlir.passmanager import PassManager

from .operation import *
from .type import *

if TYPE_CHECKING:
    from .structure_analysis import GraphStructureAnalysisResult
    from .transformer_partition import GraphStructureIndex, TemplateIndex


def _replace_node_name(value, old_name, new_name, node_table):
    if isinstance(value, str):
        if value == old_name and value in node_table:
            return new_name
        return value
    if isinstance(value, list):
        return [
            _replace_node_name(item, old_name, new_name, node_table)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _replace_node_name(item, old_name, new_name, node_table)
            for item in value
        )
    if isinstance(value, dict):
        return {
            _replace_node_name(
                key, old_name, new_name, node_table
            ): _replace_node_name(item, old_name, new_name, node_table)
            for key, item in value.items()
        }
    return value


def make_output_memref_descriptor(ranks, dtypes):
    """
    Make an output memref descriptor for the given memref ranks and dtypes.

    Parameters:
    - ranks: list[int]
        A list of integers representing the ranks of each memref.
    - dtypes: list[str]
        A list of strings representing the data types of each memref.

    Returns:
    ctypes.Structure
        An output memref descriptor struct.

    Example:
    ranks = [2, 3, 1]
    dtypes = [np.float32, np.int64, np.bool]
    descriptor = make_output_memref_descriptor(ranks, dtypes)
    # Use the descriptor in your code
    """
    memref_descriptor = []
    for i, rank, dtype in zip(range(len(ranks)), ranks, dtypes):
        memref_descriptor.append(
            (str(i), rt.make_nd_memref_descriptor(rank, dtype))
        )

    class OutputDescriptor(ctypes.Structure):
        """Builds an output struct descriptor for the multi memref."""

        _fields_ = memref_descriptor

    return OutputDescriptor


def _walk_operations(root_op):
    stack = [root_op]
    while stack:
        op = stack.pop()
        yield op
        for region in op.regions:
            for block in region.blocks:
                for child in block.operations:
                    stack.append(child.operation)


def _walk_blocks(root_op):
    stack = [root_op]
    while stack:
        op = stack.pop()
        for region in op.regions:
            for block in region.blocks:
                yield block
                for child in block.operations:
                    stack.append(child.operation)


_VALID_INT_CONTRACTION_WIDTHS = (8, 16, 32, 64)


def _element_bitwidth(elem: ir.Type) -> int | None:
    if isinstance(elem, (ir.F16Type, ir.BF16Type)):
        return 16
    if isinstance(elem, ir.F32Type):
        return 32
    if isinstance(elem, ir.F64Type):
        return 64
    if (
        isinstance(elem, ir.IntegerType)
        and elem.width in _VALID_INT_CONTRACTION_WIDTHS
    ):
        return int(elem.width)
    return None


def _has_unit_minor_stride(memref_ty: ir.MemRefType) -> bool:
    if memref_ty.rank < 2:
        return False
    strides, _ = memref_ty.get_strides_and_offset()
    return bool(strides) and strides[-1] == 1


def _has_default_contraction_indexing_maps(op, *, batch: bool) -> bool:
    if "indexing_maps" not in op.attributes:
        return True
    maps_attr = ir.ArrayAttr(op.attributes["indexing_maps"])
    if len(maps_attr) != 3:
        return False
    ctx = op.context
    if batch:
        b = ir.AffineDimExpr.get(0, ctx)
        m = ir.AffineDimExpr.get(1, ctx)
        n = ir.AffineDimExpr.get(2, ctx)
        k = ir.AffineDimExpr.get(3, ctx)
        expected = [
            ir.AffineMap.get(4, 0, [b, m, k], ctx),
            ir.AffineMap.get(4, 0, [b, k, n], ctx),
            ir.AffineMap.get(4, 0, [b, m, n], ctx),
        ]
    else:
        m = ir.AffineDimExpr.get(0, ctx)
        n = ir.AffineDimExpr.get(1, ctx)
        k = ir.AffineDimExpr.get(2, ctx)
        expected = [
            ir.AffineMap.get(3, 0, [m, k], ctx),
            ir.AffineMap.get(3, 0, [k, n], ctx),
            ir.AffineMap.get(3, 0, [m, n], ctx),
        ]
    actual = [ir.AffineMapAttr(attr).value for attr in maps_attr]
    return actual == expected


def _max_contraction_element_bitwidth(module_op) -> int:
    max_bits = 32
    for op in _walk_operations(module_op):
        if op.name in ("linalg.matmul", "linalg.batch_matmul"):
            for operand in op.operands:
                ty = operand.type
                if isinstance(ty, ir.ShapedType):
                    bits = _element_bitwidth(ty.element_type)
                    if bits is not None and bits > max_bits:
                        max_bits = bits
    return max_bits


def _module_supports_rvv_scalable_contractions(
    module_op, rvv_exts: Collection[str]
) -> bool:
    ext_set = set(rvv_exts)
    if "v" not in ext_set:
        return False
    has_zvfh = "zvfh" in ext_set or "zvfhmin" in ext_set
    has_zvfbfmin = "zvfbfmin" in ext_set
    for op in _walk_operations(module_op):
        if op.name not in ("linalg.matmul", "linalg.batch_matmul"):
            continue
        for operand in op.operands:
            ty = operand.type
            if not isinstance(ty, ir.ShapedType):
                continue
            elem = ty.element_type
            if isinstance(elem, ir.F16Type) and not has_zvfh:
                return False
            if isinstance(elem, ir.BF16Type) and not has_zvfbfmin:
                return False
    return True


def _can_run_matmul_vectorization(module_op) -> bool:
    found = False
    for op in _walk_operations(module_op):
        if op.name != "linalg.matmul":
            continue
        found = True
        if len(op.operands) < 3 or not _has_default_contraction_indexing_maps(
            op, batch=False
        ):
            return False
        a_ty, b_ty, c_ty = (
            op.operands[0].type,
            op.operands[1].type,
            op.operands[2].type,
        )
        if not (
            isinstance(a_ty, ir.MemRefType)
            and isinstance(b_ty, ir.MemRefType)
            and isinstance(c_ty, ir.MemRefType)
            and a_ty.rank == 2
            and b_ty.rank == 2
            and c_ty.rank == 2
            and _has_unit_minor_stride(b_ty)
            and _has_unit_minor_stride(c_ty)
        ):
            return False
        a_el, b_el, c_el = (
            a_ty.element_type,
            b_ty.element_type,
            c_ty.element_type,
        )
        c_is_int = (
            isinstance(c_el, ir.IntegerType)
            and c_el.width in _VALID_INT_CONTRACTION_WIDTHS
        )
        c_is_float = isinstance(
            c_el, (ir.F16Type, ir.BF16Type, ir.F32Type, ir.F64Type)
        )
        if not (c_is_int or c_is_float):
            return False
        if c_is_int and not (
            isinstance(a_el, ir.IntegerType)
            and a_el.width in _VALID_INT_CONTRACTION_WIDTHS
            and isinstance(b_el, ir.IntegerType)
            and b_el.width in _VALID_INT_CONTRACTION_WIDTHS
        ):
            return False
        if c_is_float and not (
            isinstance(a_el, (ir.F16Type, ir.BF16Type, ir.F32Type, ir.F64Type))
            and isinstance(
                b_el, (ir.F16Type, ir.BF16Type, ir.F32Type, ir.F64Type)
            )
        ):
            return False
    return found


def _can_run_batchmatmul_optimize(module_op) -> bool:
    found = False
    for op in _walk_operations(module_op):
        if op.name != "linalg.batch_matmul":
            continue
        if len(op.operands) < 3 or not _has_default_contraction_indexing_maps(
            op, batch=True
        ):
            continue
        a_ty, b_ty, c_ty = (
            op.operands[0].type,
            op.operands[1].type,
            op.operands[2].type,
        )
        if not (
            isinstance(a_ty, ir.MemRefType)
            and isinstance(b_ty, ir.MemRefType)
            and isinstance(c_ty, ir.MemRefType)
            and a_ty.rank == 3
            and b_ty.rank == 3
            and c_ty.rank == 3
        ):
            continue
        elem = a_ty.element_type
        if b_ty.element_type != elem or c_ty.element_type != elem:
            continue
        if _element_bitwidth(elem) is None:
            return False
        if not (_has_unit_minor_stride(b_ty) and _has_unit_minor_stride(c_ty)):
            return False
        found = True
    return found


def _validate_partial_matmul_vector_config(
    matmul_vector_size: int | None,
    matmul_vector_type: str | None,
    matmul_vscale: int | None = None,
    matmul_rvv_extensions: Collection[str] | None = None,
) -> None:
    if matmul_vector_size is not None and (
        type(matmul_vector_size) is not int or matmul_vector_size <= 0
    ):
        raise ValueError("matmul_vector_size must be a positive integer")
    if matmul_vector_type is not None and matmul_vector_type not in (
        "fixed",
        "scalable",
    ):
        raise ValueError("matmul_vector_type must be fixed or scalable")
    if matmul_vscale is not None and (
        type(matmul_vscale) is not int or matmul_vscale <= 0
    ):
        raise ValueError("matmul_vscale must be a positive integer")
    if matmul_rvv_extensions is not None and (
        isinstance(matmul_rvv_extensions, (str, bytes))
        or not isinstance(matmul_rvv_extensions, Collection)
        or not all(isinstance(ext, str) for ext in matmul_rvv_extensions)
    ):
        raise ValueError(
            "matmul_rvv_extensions must be a collection of extension strings"
        )


def _resolve_matmul_vector_config(
    matmul_vector_size: int | None,
    matmul_vector_type: str | None,
    *,
    module_op=None,
    matmul_vscale: int | None = None,
    matmul_rvv_extensions: Collection[str] | None = None,
) -> tuple[int, str]:
    """Resolve optional matmul vector parameters with zero-spill defaults."""
    _validate_partial_matmul_vector_config(
        matmul_vector_size,
        matmul_vector_type,
        matmul_vscale,
        matmul_rvv_extensions,
    )
    max_bits = (
        _max_contraction_element_bitwidth(module_op)
        if module_op is not None
        else 32
    )
    # RVV vscale == VLEN / 64: 2 scalable f64/i64 lanes or 4 scalable
    # <=32-bit lanes keep LMUL <= 2 (<= 20/32 live registers at unroll=8).
    rvv_base_lanes = 2 if max_bits >= 64 else 4
    if (
        matmul_vector_size is None
        and matmul_vector_type is None
        and matmul_rvv_extensions is not None
        and "v" in matmul_rvv_extensions
    ):
        if module_op is None or _module_supports_rvv_scalable_contractions(
            module_op, matmul_rvv_extensions
        ):
            return rvv_base_lanes, "scalable"
        return rvv_base_lanes * (matmul_vscale or 2), "fixed"
    resolved_type = (
        "fixed" if matmul_vector_type is None else matmul_vector_type
    )
    if matmul_vector_size is not None:
        return matmul_vector_size, resolved_type
    if resolved_type == "scalable":
        return rvv_base_lanes, resolved_type
    return 32, resolved_type


_READONLY_MEMREF_QUERY_OPS = ("memref.extract_strided_metadata", "memref.dim")


def _op_touches_value(root_op, value: ir.Value) -> bool:
    for sub_op in _walk_operations(root_op):
        if sub_op.name in _READONLY_MEMREF_QUERY_OPS:
            continue
        if value in sub_op.operands:
            return True
    return False


def _has_safe_decode_block_init(block_ops: list, matmul_idx: int) -> bool:
    """Guard MatMulVectorizationDecode's zeroInitCopy erasure against races.

    The C++ decode pass folds any preceding `memref.copy %zero_global, %c` in
    the same block into zero vector initialization and erases that copy without
    checking intervening mutations or subsequent `linalg.matmul` accumulations
    sharing `%c` (which would otherwise double-erase the copy in
    DialectConversion or clobber intervening writes).
    """
    c_val = block_ops[matmul_idx].operands[2]
    copy_indices = [
        idx
        for idx in range(matmul_idx)
        if block_ops[idx].name == "memref.copy"
        and len(block_ops[idx].operands) >= 2
        and block_ops[idx].operands[1] == c_val
    ]
    if not copy_indices:
        return True
    if len(copy_indices) > 1:
        return False
    copy_idx = copy_indices[0]
    if block_ops[copy_idx].operands[0] == c_val:
        return False
    for idx in range(copy_idx):
        if _op_touches_value(block_ops[idx], c_val):
            return False
    for idx in range(copy_idx + 1, matmul_idx):
        if _op_touches_value(block_ops[idx], c_val):
            return False
    for idx in range(matmul_idx + 1, len(block_ops)):
        later_op = block_ops[idx]
        if (
            later_op.name == "linalg.matmul"
            and len(later_op.operands) >= 3
            and later_op.operands[2] == c_val
        ):
            return False
    return True


def _should_run_matmul_decode_pass(
    module_op, effective_vl: int, *, min_tiles: int = 1
) -> bool:
    """Return True when M=1 matmuls are present and safe for N-parallel decode.

    `matmul-vectorization-decode` emits unmasked unit-stride vector loads/stores
    of width `effective_vl` along N with `vector.fma` and has no N-tail loop,
    so every rank-2 M==1 `linalg.matmul` matched by the C++ pass must use
    static contiguous unit-minor-stride float buffers, an N dimension divisible
    by `effective_vl`, and an unmutated zero-init output buffer.
    """
    if effective_vl <= 0 or min_tiles <= 0:
        return False
    found_decode = False
    for block in _walk_blocks(module_op):
        block_ops = [child.operation for child in block.operations]
        for idx, op in enumerate(block_ops):
            if op.name != "linalg.matmul" or len(op.operands) < 3:
                continue
            if not _has_default_contraction_indexing_maps(op, batch=False):
                continue
            a_ty, b_ty, c_ty = (
                op.operands[0].type,
                op.operands[1].type,
                op.operands[2].type,
            )
            if not (
                isinstance(a_ty, ir.MemRefType)
                and isinstance(c_ty, ir.MemRefType)
                and a_ty.rank == 2
                and c_ty.rank == 2
                and a_ty.has_static_shape
                and a_ty.shape[0] == 1
                and c_ty.shape[0] == 1
            ):
                continue
            elem = c_ty.element_type
            if not (
                isinstance(b_ty, ir.MemRefType)
                and b_ty.rank == 2
                and b_ty.has_static_shape
                and c_ty.has_static_shape
                and isinstance(
                    elem, (ir.F16Type, ir.BF16Type, ir.F32Type, ir.F64Type)
                )
                and a_ty.element_type == elem
                and b_ty.element_type == elem
                and a_ty.shape[1] == b_ty.shape[0]
                and b_ty.shape[1] == c_ty.shape[1]
                and _has_unit_minor_stride(a_ty)
                and _has_unit_minor_stride(b_ty)
                and _has_unit_minor_stride(c_ty)
                and c_ty.shape[1] > 0
                and c_ty.shape[1] % effective_vl == 0
                and (c_ty.shape[1] // effective_vl) >= min_tiles
                and _has_safe_decode_block_init(block_ops, idx)
            ):
                return False
            found_decode = True
    return found_decode


def _select_matmul_decode_vector_size(
    module_op,
    base_vector_size: int,
    vector_type: str,
    matmul_vscale: int | None,
    *,
    allow_widen: bool,
) -> int | None:
    """Select a spill-free N-strip vector width for M=1 decode lowering."""
    if vector_type == "scalable":
        if matmul_vscale is None:
            return None
        # Decode unrolls M by 1 (<= 3 live vector groups), so widening an
        # auto-selected LMUL<=2 base width by 4x (LMUL<=8) or 2x (LMUL<=4)
        # stays spill-free while reading full cache lines when N has enough
        # parallel strips to keep worker threads balanced.
        candidates = ((4, 16), (2, 8), (1, 1)) if allow_widen else ((1, 1),)
        for mult, min_tiles in candidates:
            cand_size = base_vector_size * mult
            if _should_run_matmul_decode_pass(
                module_op, cand_size * matmul_vscale, min_tiles=min_tiles
            ):
                return cand_size
        return None
    if _should_run_matmul_decode_pass(module_op, base_vector_size):
        return base_vector_size
    return None


class NodeType(Enum):
    FakeNode = auto()
    InputNode = auto()
    OtherNode = auto()


class Graph:
    """
    Graph is a graph-level expression for the Buddy Compiler frontends.
    It acts as a model compute graph, which converts a Graph into an equivalent
    MLIR module.

    Attributes:
    - _body: list[Op]
        The sequence of operation nodes in the graph.
    - _inputs: list[TensorMeta]
        The model inputs represented as TensorMeta objects.
    - _fake_params: list[TensorMeta]
        The fake parameters represented as TensorMeta objects.
    - device: str
        The hardware for graph runtime.
    - _imported_module: Union[None, ImportedModuleType]
        The imported MLIR module after compilation, if set.
    - _ops_registry: dict
        The ops lower strategy for the graph.
    - _func_name: str
        The function name for the MLIR module.
    - _ctx: ir.Context
        The context of the MLIR module.
    - _output_memref: Union[None, ctypes.POINTER]
        The memref pointer in the MLIR function output, if set.
    - _output_descriptor: Union[None, OutputDescriptorType]
        The output descriptor for the MLIR function, if set.
    - ee_: Union[None, ExecutionEngineType]
        The execution engine for the graph, if set.
    """

    def __init__(
        self,
        ops_registry: dict,
        func_name: str,
        device: DeviceType = DeviceType.CPU,
        verbose=False,
        verbose_path: str | Path | None = None,
        enable_external_calls: bool = False,
    ) -> None:
        """
        Initializes the Graph.

        Args:
            inputs: list[TensorMeta]
                The model inputs represented as TensorMeta objects.
            fake_params: list[TensorMeta]
                The fake parameters represented as TensorMeta objects.
            ops_registry: dict
                The ops lower strategy for the graph.
            func_name: str
                The function name for the MLIR module.
            enable_external_calls: bool
                Enable external function call support (for oneDNN, etc.)
        """
        self._body = []
        self._outputs = None
        self._inputs = []
        self.node_table: dict[str, Op] = {}
        self._fake_params = []
        self.device = device
        self._imported_module = None
        self._ttir_module = None
        self._tt_ctx = None
        self._params_ref = None
        self._verbose = verbose
        self._verbose_path = (
            Path(verbose_path) if verbose_path is not None else None
        )
        self._ops_registry = ops_registry
        self._func_name = func_name
        self._ctx = ir.Context()
        self._output_memref = None
        self._output_descriptor = None
        self.execution_engine = None
        self.op_groups: dict[str, list[Op]] = {}
        self.group_map_device: dict[str, DeviceType] = {}
        self._enable_external_calls = enable_external_calls
        self._structure_index: GraphStructureIndex | None = None
        self._template_index: TemplateIndex | None = None

    @property
    def structure_index(self) -> "GraphStructureIndex | None":
        """The cached structural index, or ``None`` before explicit build."""
        return self._structure_index

    @property
    def template_index(self) -> "TemplateIndex | None":
        """The cached layer-template index, or ``None`` before recognition."""
        return self._template_index

    def analyze_structure(
        self, enable_template_recognition: bool = False
    ) -> "GraphStructureAnalysisResult":
        """Explicitly build and cache structural and optional template indexes."""
        from .structure_analysis import GraphStructureAnalysisResult
        from .transformer_partition import RegionBuilder

        if self._structure_index is None:
            recognizer = None
            if enable_template_recognition:
                from .transformer_partition import TemplateRecognizer

                recognizer = TemplateRecognizer()
            self._structure_index = RegionBuilder(self).build(recognizer)
            if recognizer is not None:
                self._template_index = recognizer.finish()
        elif enable_template_recognition and self._template_index is None:
            from .transformer_partition import build_template_index

            self._template_index = build_template_index(
                self, self._structure_index
            )

        return GraphStructureAnalysisResult(
            structure_index=self._structure_index,
            template_index=self._template_index,
        )

    def build_structure_index(self) -> "GraphStructureIndex":
        """Build and cache the graph's non-mutating structural description.

        Call this after all frontend graph transforms and before structural
        planning or lowering. Version one has no automatic invalidation, so the
        graph must not be mutated in place after this method is called.
        """
        return self.analyze_structure().structure_index

    @property
    def ttir_module(self):
        """TTIR ``ttmlir.ir.Module`` after ``lower_to_ttir()``; else ``None``."""
        return self._ttir_module

    @property
    def body(self):
        return self._body

    @body.setter
    def body(self, new_body):
        self._body = new_body

    def add_node(self, node: Op, node_type: NodeType = NodeType.OtherNode):
        """
        Adds an operation node to the graph's body.

        Parameters:
        - node: Op
            The operation node to be added to the graph.

        Returns:
        None

        Example:
        graph_instance = Graph(inputs, fake_params, ops_registry, func_name)
        op_node = Op()
        graph_instance.add_node(op_node)
        # The op_node is now part of the graph's body
        """
        node_idx = len(self._body)
        self._body.append(node)
        self.node_table[node.name] = node
        if node_type == NodeType.FakeNode:
            self._fake_params.append(node_idx)
        elif node_type == NodeType.InputNode:
            self._inputs.append(node_idx)

    def get_input(self, i):
        return self._body[self._inputs[i]]

    @property
    def inputs(self) -> list[Op]:
        return [self.get_input(i) for i in range(len(self._inputs))]

    @property
    def inputs_shapes(self) -> list[TensorMeta]:
        tm_list = []
        for input in self.inputs:
            input_tm_dict = input.tensor_meta
            # FIXME: for backwards compatibility reasons we have to
            # check the actual type of the tm stored in the node
            if isinstance(input_tm_dict, TensorMeta):
                tm_list.append(input_tm_dict)
                continue
            tm_list.append(
                TensorMeta(
                    shape=input_tm_dict["shape"],
                    dtype=input_tm_dict["dtype"],
                )
            )

        return tm_list

    def get_fake_params(self, i):
        return self._body[self._fake_params[i]]

    @property
    def params(self) -> list[Op]:
        return [self.get_fake_params(i) for i in range(len(self._fake_params))]

    @property
    def params_shapes(self) -> list[TensorMeta]:
        tm_list = []
        for param in self.params:
            param_tm_dict = param.tensor_meta
            # FIXME: for backwards compatibility reasons we have to
            # check the actual type of the tm stored in the node
            if isinstance(param_tm_dict, TensorMeta):
                tm_list.append(param_tm_dict)
                continue
            tm_list.append(
                TensorMeta(
                    shape=param_tm_dict["shape"],
                    dtype=param_tm_dict["dtype"],
                )
            )

        return tm_list

    def check_delete_node(self, node: Op) -> bool:
        """
        Determines if a node exists in the graph and has no child nodes.

        Args:
            node (Op): The operation node to check for deletion eligibility.

        Returns:
            bool: True if the node exists in the graph and has no children.
        """
        if node.name not in self.node_table:
            raise KeyError(f"node{node.name} not in graph")

        if len(node._children) == 0:
            return True
        return False

    def delete_node(self, node: Op, parents: list[Op]):
        """
        Removes a node from the graph and updates its parent nodes accordingly.

        Args:
            node (Op): The operation node to be deleted from the graph.
            parents (list[Op]): A list of parent operation nodes that reference the node to be deleted.

        Returns:
            None
        """

        node_idx = self._body.index(node)

        if node_idx in self._inputs:
            self._inputs.remove(node_idx)

        for i, ref_idx in enumerate(self._inputs):
            if ref_idx > node_idx:
                self._inputs[i] -= 1

        if node_idx in self._fake_params:
            self._fake_params.remove(node_idx)

        for i, ref_idx in enumerate(self._fake_params):
            if ref_idx > node_idx:
                self._fake_params[i] -= 1

        for i in parents:
            i._children.remove(node.name)
        node.args.clear()
        node.kwargs.clear()
        node._children.clear()
        self._body.remove(node)
        self.node_table.pop(node.name)

    def displace_node(self, node: Op, newnode: Op):
        """
        Replaces an existing node with a new node in the graph.

        Args:
            node (Op): The operation node to be replaced.
            newnode (Op): The new operation node that will replace the existing node.

        Returns:
            None
        """
        newnode._arguments = node.args
        newnode._keyword_arguments = node.kwargs
        newnode._tensor_meta = node.tensor_meta
        newnode._op_type = node._op_type
        newnode.trace_meta = node.trace_meta
        newnode._source_meta = node._source_meta

        for i in node._children:
            newnode.add_children(i)
        users = [self.node_table[i] for i in node._children]
        for user in users:
            user._arguments = _replace_node_name(
                user.args, node.name, newnode.name, self.node_table
            )
            user._keyword_arguments = _replace_node_name(
                user.kwargs, node.name, newnode.name, self.node_table
            )
            user._parents[:] = [
                newnode.name if parent == node.name else parent
                for parent in user._parents
            ]
        node._children.clear()
        # deal with parents+args
        for i in node._parents:
            newnode.add_parent(i)

        # A producer can record this node as a user even when the dependency is
        # carried in kwargs and is therefore absent from node._parents. Update
        # every actual reverse use so replacing a consumer cannot leave its old
        # name dangling in a producer's children list.
        for producer in self._body:
            producer._children[:] = [
                newnode.name if child == node.name else child
                for child in producer._children
            ]
        node._parents.clear()
        # update node table
        self._body[self._body.index(node)] = newnode
        self.node_table.pop(node.name)
        self.node_table[newnode.name] = newnode

    def displace_node_with_chain(self, node: Op, chain: list[Op]):
        """
        Replaces an existing node with a chain of new nodes.
        - The first node is taken to be the "head" of the chain, and all parents of the
            current node will have this node as their child instead of `node`
        - The last node is taken to be the "tail" of the chain, and all children of `node`
            will have this node as their parent instead.

        Args:
            node (Op): The operation to be replaced.
            chain (list[Op]): The a list of nodes to be inserted instead of Op
        """

        # chain[0] is to be head of the chain:
        chain[0]._arguments = node.args
        chain[0]._keyword_arguments = node.kwargs
        chain[0].trace_meta = node.trace_meta
        # we do not set the op type, because it might have changed.

        for i in node._parents:
            chain[0].add_parent(i)
        parents = [self.node_table[i] for i in node._parents]
        for parent in parents:
            parent._children[parent._children.index(node.name)] = chain[0].name
        node._parents.clear()

        # chain[-1] is to be the tail of the chain
        chain[-1].tensor_meta = node.tensor_meta

        for i in node._children:
            chain[-1].add_children(i)
        users = [self.node_table[i] for i in node._children]
        for user in users:
            if node.name in user._parents:
                user._parents[user._parents.index(node.name)] = chain[-1].name
            user.args[user.args.index(node.name)] = chain[-1].name
        node._children.clear()

        node_idx = self._body.index(node)
        self._body = self.body[:node_idx] + chain + self.body[node_idx + 1 :]

    def replace_as_child(
        self, parent_ops: list[Op] | Op, child_op: Op, new_op: Op
    ):
        """
        Replace `child_op`, a child of the `parent_ops` with `new_op`.

        Args:
            parent_ops (list[Op]): parents op `child_op` to replace `child_op` with `new_op` among the children
            child_op (Op): See above
            new_op (Op): See above
        """

        if not isinstance(parent_ops, list):
            parent_ops = [parent_ops]

        child_name = child_op._name
        new_child_name = new_op._name

        for parent_name in parent_ops:
            parent_op = self.node_table[parent_name]
            parent_op._children[parent_op._children.index(child_name)] = (
                new_child_name
            )

    def replace_as_parent(
        self, parent_op: Op, child_ops: list[Op] | Op, new_op: Op
    ):
        """
        Replace `parent_op` with `new_op` as the the parent node of the `child_ops` list.

        Args:
            parent_op (Op): Parent to replace
            child_ops (list[Op]): Child ops for which replace `parent_op` as their
            new_op (Op): op to replace `parent_op` with
        """

        if not isinstance(child_ops, list):
            child_ops = [child_ops]

        parent_name = parent_op._name
        new_parent_name = new_op._name

        for child_name in child_ops:
            child_op = self.node_table[child_name]

            if parent_name in child_op._parents:
                child_op._parents[child_op._parents.index(parent_name)] = (
                    new_parent_name
                )

            if parent_name in child_op._arguments:
                child_op._arguments[child_op._arguments.index(parent_name)] = (
                    new_parent_name
                )

    def init_op_group(self):
        """
        Initializes operation groups within the graph.

        Returns:
        - None
        """
        for i, op in enumerate(self._body):
            if isinstance(op, PlaceholderOp) or isinstance(op, OutputOp):
                continue
            group = [op]
            subgraph_name = f"subgraph{i}"
            self.group_map_device[subgraph_name] = DeviceType.CPU
            self.op_groups[subgraph_name] = group

    def infer_graph_inputs(self, op_group: list[Op]) -> list[Op]:
        """
        Infer the input operations of a subgraph.

        Args:
        - op_group (List[Op]): Operations forming a subgraph.

        Returns:
        - List[Op]: External input operations of the subgraph.
        """
        inputs: list[Op] = []
        op_group_set = set(op_group)

        for op in op_group:
            for parent_id in op._parents:
                parent_op = self.node_table[parent_id]
                if parent_op not in op_group_set and parent_op not in inputs:
                    inputs.append(parent_op)

        return inputs

    def infer_subgraph_outputs(
        self,
        op_group: list[Op],
        subgraphs_inputs: dict[int, list[Op]],
        output_nodes: list[Op],
        dependencies: set,
    ) -> list[Op]:
        """
        Identify the output operations of a subgraph and update its dependencies
        on other subgraphs.

        Args:
        - op_group (List[Op]): List of operations forming the subgraph.
        - subgraphs_inputs (Dict[int, List[Op]]): Mapping from subgraph ID to
        its input operations.
        - output_nodes (List[Op]): Operations explicitly marked as output nodes.
        - dependencies (set): A set to record IDs of subgraphs that consume this
        subgraph's outputs.

        Returns:
        - List[Op]: List of operations that are outputs of the subgraph.
        """
        outputs: list[Op] = []

        for op in op_group:
            for subgraph_id, subgraph_inputs in subgraphs_inputs.items():
                if op in subgraph_inputs:
                    if op not in outputs:
                        outputs.append(op)
                    dependencies.add(subgraph_id)

            if op in output_nodes and op not in outputs:
                outputs.append(op)

        return outputs

    def fuse_ops(self, pattern_list: list[FunctionType]):
        """
        Fuse operations in the graph based on provided fusion patterns.

        Args:
        - pattern_list (list[FunctionType]): A list of functions representing
        fusion patterns.

        Returns:
        - None
        """
        # TODO: discuss two fuse strategy
        # 1. fuse ops adapt for DSA(hardware dependent)
        # 2. common fuse strategy(hardware independent)

        # Apply fusion patterns
        for pattern_func in pattern_list:
            pattern_func(self)

    def perform(self, func_list: list[FunctionType]):
        """
        Perform a series of transformations on the graph using the provided list
        of functions.

        Args:
        - func_list (list[FunctionType]): A list of functions representing
        transformations to be applied to the graph.

        Returns:
        - None
        """
        for transform_func in func_list:
            transform_func(self)

    def lower_to_top_level_ir(self):
        """
        Lowers the graph to top-level MLIR dialects.

        Parameters:
        - do_params_pack: bool, optional (default=False)
            Flag indicating whether to perform parameters packing to one memref.

        Returns:
        None

        Example:
        graph_instance = Graph(inputs, fake_params, ops_registry, func_name)
        graph_instance.lower_to_top_level_ir(do_params_pack=True)
        # The graph is now lowered to top-level MLIR dialects
        """
        with ir.Location.unknown(self._ctx):
            fx_importer = GraphImporter(
                self._body,
                self.params_shapes,
                self.inputs_shapes,
                self._func_name,
                self._ops_registry,
                False,
                self.device,
                verbose=self._verbose,
                verbose_path=self._verbose_path,
                enable_external_calls=self._enable_external_calls,
            )
            self._imported_module = fx_importer.import_graph()
            outputs = fx_importer.get_output_nodes()
            self._outputs = outputs
        self._output_memref = []
        output_ranks = []
        output_dtypes = []
        for out_node in outputs:
            out_type = ir.RankedTensorType(out_node.type)
            shape = list(out_type.shape)
            dtype = out_type.element_type
            match str(dtype):
                case "i1":
                    np_type = np.dtype(np.bool_)
                case "i8":
                    np_type = np.dtype(np.int8)
                case "i32":
                    np_type = np.dtype(np.int32)
                case "i64":
                    np_type = np.dtype(np.int64)
                case "f16":
                    np_type = np.dtype(np.float16)
                case "bf16":
                    # BF16 is stored as uint16, similar to F16
                    np_type = np.dtype(np.uint16)
                case "f32":
                    np_type = np.dtype(np.float32)
                case "f64":
                    np_type = np.dtype(np.float64)
                case "complex<f32>":
                    np_type = np.dtype(np.complex64)
                case "complex<f64>":
                    np_type = np.dtype(np.complex128)
                case _:
                    raise NotImplementedError(f"Unsupported dtype {dtype}")
            self._output_memref.append(
                ctypes.pointer(
                    ctypes.pointer(
                        rt.make_nd_memref_descriptor(
                            len(shape), rt.as_ctype(np_type)
                        )()
                    )
                )
            )
            output_ranks.append(len(shape))
            output_dtypes.append(rt.as_ctype(np_type))
        self._output_descriptor = make_output_memref_descriptor(
            output_ranks, output_dtypes
        )

    def lower_to_ttir(
        self,
        ops_registry=None,
        *,
        element_dtype: str = "bf16",
    ):
        """
        Lower the graph to a TTIR MLIR module using the ``ttmlir`` Python bindings.

        Does not populate ``self._imported_module`` (Buddy/TOSA/etc.); the result
        is stored in ``self._ttir_module``. Requires ``ttmlir`` on ``PYTHONPATH``.

        Args:
            ops_registry: Like ``tosa.ops_registry``; defaults to
                ``buddy.compiler.ops.ttir.ops_registry``.
            element_dtype: ``"bf16"`` (default) or ``"f32"`` for tensor types.
        """
        from ..ops.ttir import ops_registry as default_ttir_registry
        from .ttir_import import build_ttir_module_for_graph

        reg = (
            ops_registry if ops_registry is not None else default_ttir_registry
        )
        self._ttir_module, self._tt_ctx = build_ttir_module_for_graph(
            self._body,
            self.params_shapes,
            self.inputs_shapes,
            self._func_name,
            reg,
            verbose=self._verbose,
            element_dtype=element_dtype,
        )

    def lower_to_llvm_ir(
        self,
        *,
        matmul_vector_size: int | None = None,
        matmul_vector_type: str | None = None,
        matmul_vscale: int | None = None,
        matmul_rvv_extensions: Collection[str] | None = None,
    ):
        """
        Lower graph to llvm ir.

        Scalable matmul vectors require support from the compilation target.
        """
        _validate_partial_matmul_vector_config(
            matmul_vector_size,
            matmul_vector_type,
            matmul_vscale,
            matmul_rvv_extensions,
        )
        explicit_vector_size = matmul_vector_size is not None
        if self._imported_module is None:
            self.lower_to_top_level_ir()

        with ir.Location.unknown(self._ctx):
            pm = PassManager("builtin.module")
            pm.add("func.func(tosa-to-linalg-named)")
            pm.add("func.func(tosa-to-linalg)")
            pm.add("func.func(tosa-to-tensor)")
            pm.add("func.func(tosa-to-arith)")
            pm.run(self._imported_module.operation)
            pm = PassManager("builtin.module")
            pm.add("eliminate-empty-tensors")
            pm.add("empty-tensor-to-alloc-tensor")
            pm.add("convert-elementwise-to-linalg")
            pm.add("one-shot-bufferize{bufferize-function-boundaries}")
            pm.add("expand-strided-metadata")
            pm.add("ownership-based-buffer-deallocation")
            pm.add("canonicalize")
            pm.add("buffer-deallocation-simplification")
            pm.add("bufferization-lower-deallocations")
            pm.add("cse")
            pm.add("canonicalize")
            pm.add("func.func(optimize-allocation-liveness)")
            pm.add("func.func(eliminate-memref-copy)")
            pm.add("func.func(assume-tight-memref-layout)")
            pm.add("func.func(staticize-memref-layout)")
            pm.run(self._imported_module.operation)
            module_op = self._imported_module.operation
            resolved_size, resolved_type = _resolve_matmul_vector_config(
                matmul_vector_size,
                matmul_vector_type,
                module_op=module_op,
                matmul_vscale=matmul_vscale,
                matmul_rvv_extensions=matmul_rvv_extensions,
            )
            # batchmatmul-optimize emits fixed vectors with a scalar N-tail
            # loop; when target vscale is unspecified, size for minimum RVV 1.0
            # VLEN=128 (vscale=2) so LMUL<=2 stays spill-free on any VLEN>=128.
            effective_vl = (
                resolved_size * (matmul_vscale or 2)
                if resolved_type == "scalable"
                else resolved_size
            )
            decode_size = _select_matmul_decode_vector_size(
                module_op,
                resolved_size,
                resolved_type,
                matmul_vscale,
                allow_widen=not explicit_vector_size,
            )
            if decode_size is not None:
                decode_pm = PassManager("builtin.module")
                decode_pm.add(
                    "matmul-vectorization-decode{"
                    f"vector-size={decode_size} "
                    f"vector-type={resolved_type}"
                    "}"
                )
                decode_pm.add("canonicalize")
                decode_pm.add("symbol-dce")
                decode_pm.run(module_op)
            pm = PassManager("builtin.module")
            if _can_run_matmul_vectorization(module_op):
                pm.add(
                    "matmul-vectorization{"
                    f"vector-size={resolved_size} "
                    f"vector-type={resolved_type}"
                    "}"
                )
            if _can_run_batchmatmul_optimize(module_op):
                pm.add(f"batchmatmul-optimize{{vector-size={effective_vl}}}")
            pm.add("convert-linalg-to-affine-loops")
            pm.add("convert-vector-to-scf")
            pm.add("lower-affine")
            pm.add("convert-scf-to-openmp")
            pm.add("cse")
            pm.add("memref-expand")
            pm.add("arith-expand")
            pm.add("convert-bufferization-to-memref")
            pm.add("convert-vector-to-llvm")
            pm.add("convert-complex-to-llvm")
            pm.add("convert-arith-to-llvm")
            pm.add("finalize-memref-to-llvm")
            pm.add("convert-scf-to-cf")
            pm.add("convert-cf-to-llvm")
            pm.add("func.func(llvm-request-c-wrappers)")
            pm.add("convert-openmp-to-llvm")
            pm.add("convert-arith-to-llvm")
            pm.add("convert-math-to-llvm")
            pm.add("convert-math-to-libm")
            pm.add("convert-func-to-llvm")
            pm.add("reconcile-unrealized-casts")
            pm.run(self._imported_module.operation)

    def compile(
        self,
        *,
        matmul_vector_size: int | None = None,
        matmul_vector_type: str | None = None,
        matmul_vscale: int | None = None,
        matmul_rvv_extensions: Collection[str] | None = None,
    ):
        """
        Compile graph from Buddy Graph to LLVM IR.
        """
        self.lower_to_top_level_ir()
        self.lower_to_llvm_ir(
            matmul_vector_size=matmul_vector_size,
            matmul_vector_type=matmul_vector_type,
            matmul_vscale=matmul_vscale,
            matmul_rvv_extensions=matmul_rvv_extensions,
        )


class GraphImporter:
    """
    Imports an buddy graph and generates an MLIR module in high-level dialects.

    Attributes:
        _symbol_table (dict): A dictionary to keep track of the symbols.
        _body (list[Op]): The FX graph module to be imported.
        _func_name (str): Name of the generated MLIR function.
        _inputs (list[TensorMeta]): Input tensor(s) of the FX graph.
        _num_input_visited (int): Number of input nodes that have been visited.
        _module (buddy_mlir.ir.Module): The generated MLIR module.
        _ops_registry (dict): Registry for the candidate operations.
    """

    def __init__(
        self,
        body: list[Op],
        params_shapes: list[TensorMeta],
        inputs_shapes: list[TensorMeta],
        func_name: str,
        ops_registry: dict,
        do_param_pack: bool = False,
        device: DeviceType = DeviceType.CPU,
        verbose=False,
        verbose_path: str | Path | None = None,
        enable_external_calls: bool = False,
    ):
        """
        Initializes the buddy Graph importer.

        Args:
            gm (Graph): The buddy graph that will be imported.
            inputs (list[TensorMeta]): Input tensor(s) of the buddy graph.
            func_name (str): Name of the generated MLIR function.
            ops_registry (dict): Registry for the candidate operations.
            enable_external_calls (bool): Enable external function call support (for oneDNN, etc.)
        """
        if ops_registry is None:
            ops_registry = {}
        self._symbol_table = {}
        self._symbol_table_output = {}
        self._body = body
        self._device = device
        self._func_name = func_name
        self._params_shapes = params_shapes
        self._inputs_shapes = inputs_shapes
        self._verbose = verbose
        self._verbose_path = (
            Path(verbose_path) if verbose_path is not None else None
        )
        self._do_param_pack = do_param_pack
        self._param_packs = []
        self._num_input_visited = 0
        self._module = ir.Module.create()
        self._module.context.allow_unregistered_dialects = True
        self._ops_registry = ops_registry
        self._current_param_pack_offset = None
        self._enable_external_calls = enable_external_calls
        # Name -> ir.FunctionType of the external functions declared in
        # self._module, so that each one is declared once.
        self._external_func_types = {}
        self._external_func_written = {}

    def _verbose_output(self):
        if self._verbose_path is None:
            return contextlib.nullcontext()
        self._verbose_path.parent.mkdir(parents=True, exist_ok=True)
        return self._verbose_path.open("a")

    def _print_verbose_node(self, node: Op, old_ops: list, new_ops: list):
        old_op_set = set(old_ops)
        with self._verbose_output() as stream:
            ctx = (
                contextlib.redirect_stdout(stream)
                if stream
                else contextlib.nullcontext()
            )
            with ctx:
                print("=" * 20 + "Graph Node" + "=" * 20)
                print("Node: " + node.name)
                print("Type: " + str(node._op_type))
                print("Arguments: " + str(node.args))
                print("Parents: " + str(node._parents))
                print("Children: " + str(node._children))
                print("-" * 20 + "MLIR OPS" + "-" * 20)
                for op in new_ops:
                    if op not in old_op_set:
                        print(op)
                print("")

    def _str_to_mlir_dtype(self, dtype: str) -> ir.Type:
        """
        Converts a str to the corresponding MLIR dtype.

        Args:
            dtype (str): The tensor type.

        Returns:
            buddy_mlir.ir.Type: The corresponding MLIR data type.

        Raises:
            NotImplementedError: If the given dtype is not supported.
        """
        match dtype:
            case TensorDType.Int8:
                return ir.IntegerType.get_signless(8)
            case TensorDType.Int32:
                return ir.IntegerType.get_signless(32)
            case TensorDType.Int64:
                return ir.IntegerType.get_signless(64)
            case TensorDType.Float16:
                return ir.F16Type.get()
            case TensorDType.BFloat16:
                return ir.BF16Type.get()
            case TensorDType.Float32:
                return ir.F32Type.get()
            case TensorDType.Float64:
                return ir.F64Type.get()
            case TensorDType.Bool:
                return ir.IntegerType.get_signless(1)
            case TensorDType.Complex64:
                return ir.ComplexType.get(ir.F32Type.get())
            case TensorDType.Complex128:
                return ir.ComplexType.get(ir.F64Type.get())
            case _:
                raise NotImplementedError(f"Unsupported dtype {dtype}")

    def _pack_params(self) -> None:
        """
        Packs parameters of the graph to one memref.

        Returns:
        None

        Example:
        graph_instance = Graph(inputs, fake_params, ops_registry, func_name)
        graph_instance._pack_params()
        # The parameters of the graph are now packed to one memref.
        """
        dtypes = list(set([param.dtype for param in self._params_shapes]))
        dtypes.sort(key=str)
        self._current_param_pack_offset = dict.fromkeys(dtypes, 0)
        for dtype in dtypes:
            params_of_dtype = [
                param for param in self._params_shapes if param.dtype == dtype
            ]
            param_total_size = 0
            for param in params_of_dtype:
                param_total_size += functools.reduce(
                    lambda x, y: x * y, list(param.shape), 1
                )
            mlir_dtype = self._str_to_mlir_dtype(dtype)
            self._param_packs.append(
                ir.MemRefType.get([param_total_size], mlir_dtype)
            )

    def import_graph(self) -> ir.Module:
        """
        Imports buddy graph and generates an MLIR module in high-level dialects.

        Returns:
            buddy_mlir.ir.Module: An MLIR module in high-level dialects.
        """
        assert self._do_param_pack == False
        with ir.InsertionPoint(self._module.body):
            arguments = []
            inputs = self._params_shapes + self._inputs_shapes
            for arg in inputs:
                shape_list = list(arg.shape)
                dtype = arg.dtype
                mlir_dtype = self._str_to_mlir_dtype(dtype)
                tensor_arg = ir.RankedTensorType.get(shape_list, mlir_dtype)
                arguments.append(tensor_arg)
            extern_func = []
            for node in self._body:
                if isinstance(node, FuncOp):
                    extern_func.append(node)
                    self._import_op(node)

            @func.FuncOp.from_py_func(*arguments, name=self._func_name)
            def generated_func(*args):
                args_list = list(args)
                func_op = self._module.body.operations[0]
                for node in self._body:
                    if node in extern_func:
                        continue
                    old_ops = [op for op in func_op.body.blocks[0].operations]
                    if isinstance(node, OutputOp):
                        output_node_args = node.args
                        returns = [
                            self._symbol_table.get((str(output_arg), 0))
                            for output_arg in output_node_args
                        ]
                        self._symbol_table[("output", 0)] = returns
                    elif isinstance(node, PlaceholderOp):
                        self._import_placeholder(node, args_list)
                    elif isinstance(node, GetItemOp):
                        value = self._symbol_table[
                            (str(node.args[0]), node.args[1])
                        ]
                        self._symbol_table[(str(node.name), 0)] = value
                    else:
                        self._import_op(node)
                    new_ops = [op for op in func_op.body.blocks[0].operations]
                    if self._verbose:
                        self._print_verbose_node(node, old_ops, new_ops)

                return self._symbol_table.get(("output", 0))

            # Generate external function declarations for CallExternalOp nodes (only if enabled)
            if self._enable_external_calls:
                from .operation import CallExternalOp

                for node in self._body:
                    if isinstance(node, CallExternalOp):
                        self._generate_external_func_decl(node)

        return self._module

    def import_main_graph(self) -> ir.Module:
        """
        Imports buddy main graph to organize all subgraphs and generates an MLIR
        module in high-level dialects with memref.

        Returns:
            buddy_mlir.ir.Module: An MLIR module in high-level dialects.
        """
        with ir.InsertionPoint(self._module.body):
            arguments = []
            if self._do_param_pack:
                self._pack_params()
                arguments.extend(self._param_packs)
                inputs = self._inputs_shapes
            else:
                inputs = self._params_shapes + self._inputs_shapes
            for arg in inputs:
                shape_list = list(arg.shape)
                dtype = arg.dtype
                mlir_dtype = self._str_to_mlir_dtype(dtype)
                tensor_arg = ir.MemRefType.get(shape_list, mlir_dtype)
                arguments.append(tensor_arg)
            extern_func = []
            for node in self._body:
                if isinstance(node, FuncOp):
                    extern_func.append(node)
                    self._import_op(node)

            @func.FuncOp.from_py_func(*arguments, name=self._func_name)
            def generated_func(*args):
                args_list = list(args)
                for node in self._body:
                    if node in extern_func:
                        continue
                    if isinstance(node, OutputOp):
                        output_node_args = node.args
                        returns = [
                            self._symbol_table.get((str(output_arg), 0))
                            for output_arg in output_node_args
                        ]
                        self._symbol_table[("output", 0)] = returns
                    elif isinstance(node, PlaceholderOp):
                        if node._newshape is not None:
                            node.tensor_meta["shape"] = torch.Size(
                                list(node._newshape)
                            )
                        self._import_placeholder(node, args_list)
                    elif isinstance(node, GetItemOp):
                        value = self._symbol_table[
                            (str(node.args[0]), node.args[1])
                        ]
                        self._symbol_table[(str(node.name), 0)] = value
                    else:
                        self._import_op(node)

                return self._symbol_table.get(("output", 0))

        return self._module

    def _import_placeholder(
        self, node: PlaceholderOp, args_list: list[ir.BlockArgument]
    ):
        """
        Imports a placeholder node from the Buddy graph.

        Parameters:
        - node (PlaceholderOp): The PlaceholderOp node representing the
        placeholder.
        - args_list (list[buddy_mlir.ir.BlockArgument]): list of input memrefs.

        Returns:
        None
        """
        if (
            self._num_input_visited < len(self._params_shapes)
            and self._do_param_pack
        ):
            dtype = node.tensor_meta["dtype"]
            pack_of_dtype = None
            for pack in args_list:
                if ir.MemRefType(
                    pack.type
                ).element_type == self._str_to_mlir_dtype(dtype):
                    pack_of_dtype = pack
                    break
            placeholder_name = self._ops_registry["param.extract"](
                node, self._current_param_pack_offset[dtype], pack_of_dtype
            ).result
            self._current_param_pack_offset[dtype] += functools.reduce(
                lambda x, y: x * y, list(node.tensor_meta["shape"]), 1
            )
        elif self._do_param_pack:
            if len(self._params_shapes) > 0:
                placeholder_name = args_list[
                    self._num_input_visited
                    - len(self._params_shapes)
                    + len(self._param_packs)
                ]
            else:
                placeholder_name = args_list[self._num_input_visited]
        else:
            placeholder_name = args_list[self._num_input_visited]

        self._symbol_table[(str(node.name), 0)] = placeholder_name
        self._num_input_visited += 1

    def _generate_external_func_decl(self, call_node):
        """
        Generate external function declaration for CallExternalOp.

        Several CallExternalOp nodes may call the same function (e.g. every
        matmul replaced by replace_matmul_with_onednn calls
        onednn_matmul_f32): the function is declared once, at the first call
        site. All call sites must have the same signature, since a symbol has
        one function type.

        Args:
            call_node: CallExternalOp node that calls an external function

        Raises:
            ValueError: if the function was already declared with a different
                signature.
        """
        from ..ops.utils import mlir_element_type_get
        from .operation import CallExternalOp

        if not isinstance(call_node, CallExternalOp):
            return

        # Get function name
        func_name = call_node.call_func_name

        # Build argument types from CallOp's arguments
        arg_types = []
        for _, arg in enumerate(call_node.args):
            # Get the node that produces this argument
            arg_node = None
            for node in self._body:
                if node.name == arg:
                    arg_node = node
                    break

            if arg_node and hasattr(arg_node, "tensor_meta"):
                # Handle both dict and TensorMeta object
                if isinstance(arg_node.tensor_meta, dict):
                    shape = arg_node.tensor_meta.get("shape", [])
                    dtype = arg_node.tensor_meta.get("dtype", "float32")
                else:
                    shape = arg_node.tensor_meta.shape
                    dtype = arg_node.tensor_meta.dtype
                mlir_dtype = mlir_element_type_get(dtype)
                arg_types.append(
                    ir.RankedTensorType.get(list(shape), mlir_dtype)
                )

        # Build result types from CallOp's tensor_meta
        result_types = []
        if (
            hasattr(call_node, "tensor_meta")
            and "shape" in call_node.tensor_meta
        ):
            shape = call_node.tensor_meta["shape"]
            dtype = call_node.tensor_meta["dtype"]

            if (
                isinstance(shape, (list, tuple))
                and len(shape) > 0
                and isinstance(shape[0], (list, tuple))
            ):
                # Multiple outputs
                for i, s in enumerate(shape):
                    mlir_dtype = mlir_element_type_get(dtype[i])
                    result_types.append(ir.RankedTensorType.get(s, mlir_dtype))
            else:
                # Single output
                mlir_dtype = mlir_element_type_get(dtype)
                result_types.append(
                    ir.RankedTensorType.get(list(shape), mlir_dtype)
                )

        # Create function type
        function_type = ir.FunctionType.get(
            inputs=arg_types, results=result_types
        )

        written = getattr(call_node, "written_args", None)
        declared_type = self._external_func_types.get(func_name)
        if declared_type is not None:
            if declared_type != function_type:
                raise ValueError(
                    f"external function '{func_name}' is called with type "
                    f"{function_type}, but it is already declared with type "
                    f"{declared_type}; call sites with different signatures "
                    "need different function names"
                )
            if self._external_func_written[func_name] != written:
                raise ValueError(
                    f"external function '{func_name}' is called with "
                    f"written_args {written}, but it is already declared "
                    f"with written_args {self._external_func_written[func_name]}"
                )
            return
        self._external_func_types[func_name] = function_type
        self._external_func_written[func_name] = written

        # Create private function declaration
        with ir.InsertionPoint(self._module.body):
            func_decl = func.FuncOp(
                name=func_name, type=function_type, visibility="private"
            )
            # Add llvm.emit_c_interface attribute for C ABI compatibility
            func_decl.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
            # What the function does with its arguments, when the call says
            # (CallExternalOp.written_args): one-shot bufferization reads it
            # instead of assuming that every argument is written.
            if written is not None:
                func_decl.attributes["arg_attrs"] = ir.ArrayAttr.get(
                    [
                        ir.DictAttr.get(
                            {
                                "bufferization.access": ir.StringAttr.get(
                                    "read-write" if i in written else "read"
                                )
                            }
                        )
                        for i in range(len(arg_types))
                    ]
                )

    def _import_op(self, node: Op):
        """
        Imports an operation node from the buddy graph.

        Args:
            node (Op): The buddy node representing the operation.

        """
        op_name = node.__class__.__name__
        op_ret: ir.Operation | ir.Value | tuple | list | ir.OpResult = (
            self._ops_registry[op_name](node, self._symbol_table)
        )

        if isinstance(op_ret, tuple | list | ir.OpResultList):
            for i, operation in enumerate(op_ret):
                if isinstance(operation, ir.Operation) or isinstance(
                    operation, ir.OpView
                ):
                    self._symbol_table[(str(node.name), i)] = operation.result
                    self._symbol_table_output[(str(node.name), i)] = (
                        operation.result
                    )
                elif isinstance(operation, ir.OpResult):
                    self._symbol_table[(str(node.name), i)] = operation
                    self._symbol_table_output[(str(node.name), i)] = operation
                else:
                    raise NotImplementedError
        elif isinstance(op_ret, ir.OpResult):
            self._symbol_table[(str(node.name), 0)] = op_ret
            self._symbol_table_output[(str(node.name), 0)] = op_ret
        elif isinstance(op_ret, ir.BlockArgument):
            self._symbol_table[(str(node.name), 0)] = op_ret
        else:
            for i, result in enumerate(op_ret.results):
                self._symbol_table[(str(node.name), i)] = result
                self._symbol_table_output[(str(node.name), i)] = result

    def get_output_nodes(self):
        """
        Get output nodes from the lowered mlir func.
        """
        return self._symbol_table.get(("output", 0))
