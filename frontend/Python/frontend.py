# ===- frontend.py -------------------------------------------------------------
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
# This is the entry of the Buddy Compiler frontend.
#
# TODO[Low]: When integrating more frameworks, `frontend.py` acts as a unified
# entry and driver, separating out compilers/importers for various platforms
# (e.g. DynamoCompiler).
#
# ===---------------------------------------------------------------------------

import contextlib
import ctypes
import ctypes.util
import operator
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch._dynamo as dynamo
from buddy_mlir import runtime as rt
from buddy_mlir.execution_engine import ExecutionEngine
from torch._decomp import get_decompositions
from torch._functorch.aot_autograd import aot_module_simplified
from torch.fx.experimental.proxy_tensor import make_fx

from .foreach_reductions import foreach_powsum, linalg_powsum
from .graph import DeviceType, Graph, NodeType, TensorDType
from .graph.operation import *
from .graph.source_meta import extract_source_meta
from .graph.transform import (
    RUNTIME_RNG_TRANSFORMS,
    maxpool2d_simplify,
    trace_insertion,
)
from .grouped_mm import grouped_mm
from .ops import _cpu_random
from .ops.func import ops_registry as func_ops_registry
from .ops.linalg import ops_registry as linalg_ops_registry
from .ops.math import ops_registry as math_ops_registry
from .ops.tosa import ops_registry as tosa_ops_registry
from .trace.config import TraceConfig as _TraceConfig

EXTERNAL_CALL_TRANSFORM_GROUPS = {
    "rng": tuple(RUNTIME_RNG_TRANSFORMS),
}

EXTERNAL_CALL_GROUP_LIBS = {
    "rng": "libbuddy_external_rng",
}


def _is_unsupported_get_attr(gm_node) -> bool:
    return gm_node.op == "get_attr" and "_tensor_constant" not in gm_node.name


def _foreach_clone(self, *, memory_format=None):
    if not self:
        raise RuntimeError("_foreach_clone expects a nonempty tensor list")
    return [torch.clone(tensor, memory_format=memory_format) for tensor in self]


def _foreach_mm(self, mat2):
    if not self or len(self) != len(mat2):
        raise RuntimeError(
            "_foreach_mm expects equally sized nonempty tensor lists"
        )
    return [torch.mm(left, right) for left, right in zip(self, mat2)]


class DynamoCompiler:
    """
    Dynamo Compiler is one of the frontends of Buddy Compiler.
    Dynamo Compiler acts as a custom compiler for the TorchDynamo framework,
    which converts an FX Graph into an equivalent Buddy Graph and MLIR module.

    Attributes:
        imported_graphs: The imported graphs.
        imported_params: The imported parameters from the model.
    """

    def __init__(
        self,
        func_name: str = "forward",
        primary_registry: dict | None = None,
        aot_autograd_decomposition: dict | None = None,
        verbose=False,
        verbose_path: str | os.PathLike | None = None,
        enable_external_calls: bool = False,
        capture_scalar_outputs: bool = False,
        trace: _TraceConfig | None = None,
    ) -> None:
        """
        Initializes the Dynamo Compiler.

        Args:
            func_name: The function name to be used.
            primary_registry (dict, optional): The primary operations registry.
            aot_autograd_decomposition (Optional[dict], optional):
            The ahead-of-time autograd decomposition dictionary.
            verbose (bool): Controls whether to print additional information for
                debugging purposes. The default value is False, indicating that
                no extra debug information will be printed.
            verbose_path (str | os.PathLike, optional): Redirect verbose output
                to this file instead of stdout.
            enable_external_calls (bool): Enable external function call support (for oneDNN, etc.)
            capture_scalar_outputs (bool): Enable scalar output capture in
                TorchDynamo to avoid graph breaks from scalar escapes.
            trace (TraceConfig, optional): Trace node metadata and output paths.
        Attributes:
            _func_name: The function name to be used.
            _aot_autograd_decomposition (Optional[dict], optional):
            The ahead-of-time autograd decomposition dictionary.
            _verbose: The option for the verbosity option of output.
            _imported_graphs: The buddy graphs from dynamo importer.
            _ops_registry (dict, optional): The buddy operations' lower func
            registry.
            _imported_params: The model params extract from torch.
            _ops_map: The torch aten ops map with buddy ops.

        """
        # Make custom dynamo compiler take effect.
        dynamo.reset()
        dynamo.config.capture_scalar_outputs = capture_scalar_outputs
        # Initialize the attributes.
        if primary_registry is None:
            primary_registry = {}
        self._func_name = func_name
        self._aot_autograd_decomposition = dict(
            aot_autograd_decomposition or {}
        )
        masked_put = getattr(
            torch.ops.aten, "_unsafe_masked_index_put_accumulate", None
        )
        if masked_put is not None:
            for op, decomposition in get_decompositions(
                [masked_put.default]
            ).items():
                self._aot_autograd_decomposition.setdefault(op, decomposition)
        foreach_clone = getattr(torch.ops.aten, "_foreach_clone", None)
        if foreach_clone is not None:
            self._aot_autograd_decomposition.setdefault(
                foreach_clone.default, _foreach_clone
            )
        powsum = getattr(torch.ops.aten, "linalg__powsum", None)
        if powsum is not None:
            self._aot_autograd_decomposition.setdefault(
                powsum.default, linalg_powsum
            )
        powsum = getattr(torch.ops.aten, "_foreach_powsum", None)
        if powsum is not None:
            self._aot_autograd_decomposition.setdefault(
                powsum.Scalar, foreach_powsum
            )
        grouped = getattr(torch.ops.aten, "_grouped_mm", None)
        if grouped is not None:
            self._aot_autograd_decomposition.setdefault(
                grouped.default, grouped_mm
            )
        foreach_mm = getattr(torch.ops.aten, "_foreach_mm", None)
        if foreach_mm is not None:
            self._aot_autograd_decomposition.setdefault(
                foreach_mm.default, _foreach_mm
            )
        self._verbose = verbose
        self._verbose_path = (
            Path(verbose_path) if verbose_path is not None else None
        )
        self._enable_external_calls = enable_external_calls
        self._imported_graphs = []
        self._ops_registry = {}
        self._imported_params = {}
        self._trace = trace
        self._model_config = type("Config", (), {"decode_with_cache": False})
        self._ops_registry.update(math_ops_registry)
        self._ops_registry.update(linalg_ops_registry)
        self._ops_registry.update(tosa_ops_registry)
        self._ops_registry.update(func_ops_registry)
        self._ops_registry.update(primary_registry)
        self._ops_map = {
            "output": OutputOp,
            "placeholder": PlaceholderOp,
            "arange.start": ArangeOp,
            "arange.default": ArangeOp,
            "unsqueeze.default": UnsqueezeOp,
            "view.default": ViewOp,
            "_unsafe_view.default": ViewOp,
            "view.dtype": ViewDtypeOp,
            "ones.default": OnesOp,
            "new_ones.default": OnesOp,
            "full.default": FullOp,
            "new_full.default": FullOp,
            "embedding.default": EmbeddingOp,
            "masked_fill.Scalar": MaskedFillOp,
            "slice.Tensor": SliceOp,
            "expand.default": ExpandOp,
            "_to_copy.default": ToCopyOp,
            "rsub.Scalar": RsubOp,
            "pow.Tensor_Scalar": PowOp,
            "mean.dim": MeanOp,
            "rsqrt.default": RsqrtOp,
            "mul.Tensor": MulOp,
            "mul.Scalar": MulOp,
            "t.default": TOp,
            "mm.default": MatmulOp,
            "transpose.int": TransposeOp,
            "index.Tensor": IndexOp,
            "_philox_key_fold_in.default": PhiloxKeyFoldOp,
            "_philox_key_fold_in.Tensor": PhiloxKeyFoldTensorOp,
            "_philox_uniform.Tensor": PhiloxUniformOp,
            "_philox_uniform.default": PhiloxUniformOp,
            "_philox_normal.default": PhiloxNormalOp,
            "_philox_randint.default": PhiloxRandintOp,
            "linalg_polar.default": LinalgPolarOp,
            "linalg_matrix_sqrth.default": MatrixSqrthOp,
            "_upsample_inter_area2d.default": InterArea2dOp,
            "_philox_key_split.default": PhiloxKeySplitOp,
            "neg.default": NegOp,
            "cat.default": CatOp,
            "bmm.default": BatchMatmulOp,
            "triangular_solve.default": TriangularSolveOp,
            "linalg_solve_triangular.default": LinalgSolveTriangularOp,
            "linalg_cholesky_ex.default": LinalgCholeskyExOp,
            "cholesky_solve.default": CholeskySolveOp,
            "cholesky_inverse.default": CholeskyInverseOp,
            "linalg_inv_ex.default": LinalgInvExOp,
            "linalg_lu.default": LinalgLuOp,
            "linalg_lu_factor_ex.default": LinalgLuFactorExOp,
            "linalg_lu_solve.default": LinalgLuSolveOp,
            "lu_unpack.default": LuUnpackOp,
            "div.default": DivOp,
            "div.Tensor": DivOp,
            "div.Tensor_mode": DivTensorModeOp,
            "_softmax.default": SoftmaxOp,
            "_log_softmax.default": LogSoftmaxOp,
            "clone.default": CloneOp,
            "silu.default": SiluOp,
            "add.Tensor": AddOp,
            "addcmul.default": AddCMulOp,
            "addmm.default": AddMMOp,
            "addbmm.default": AddbmmOp,
            "addbmm_.default": AddbmmOp,
            "permute.default": PermuteOp,
            "convert_element_type.default": ConvertElementTypeOp,
            "sum.dim_IntList": SumDimOp,
            "tanh.default": TanhOp,
            "sub.Tensor": SubOp,
            "var_mean.correction": VarMeanOp,
            "amax.default": AmaxOp,
            "select.int": SelectOp,
            "exp.default": ExpOp,
            "erf.default": ErfOp,
            "getitem": GetItemOp,
            "convolution.default": Conv2dOp,
            "max_pool2d_with_indices.default": MaxPool2dWithIndicesOp,
            "_low_memory_max_pool_with_offsets.default": LowMemoryMaxPoolWithOffsetsOp,
            "_low_memory_max_pool_offsets_to_indices.default": LowMemoryMaxPoolOffsetsToIndicesOp,
            "max_pool1d.default": MaxPool1dOp,
            "max_pool1d_with_indices.default": MaxPool1dOp,
            "max_pool3d.default": MaxPool3dOp,
            "max_pool3d_with_indices.default": MaxPool3dOp,
            "fractional_max_pool2d.default": FractionalMaxPool2dOp,
            "fractional_max_pool2d.output": FractionalMaxPool2dOp,
            "avg_pool1d.default": AvgPool1dOp,
            "avg_pool3d.default": AvgPool3dOp,
            "adaptive_max_pool1d.default": AdaptiveMaxPool1dOp,
            "adaptive_max_pool2d.default": AdaptiveMaxPool2dOp,
            "adaptive_max_pool3d.default": MaxPool3dOp,
            "adaptive_avg_pool1d.default": AdaptiveAvgPool1dOp,
            "_adaptive_avg_pool2d.default": AdaptiveAvgPool2dOp,
            "_adaptive_avg_pool3d.default": AdaptiveAvgPool3dOp,
            "_low_memory_max_pool2d_with_offsets.default": MaxPool2dWithIndicesOp,
            "relu.default": ReluOp,
            "iota.default": IotaOp,
            "sigmoid.default": SigmoidOp,
            "glu.default": GluOp,
            "glu.out": GluOp,
            "gru.input": GruOp,
            "scalar_tensor.default": ScalarTensorOp,
            "where.self": WhereOp,
            "sqrt.default": SqrtOp,
            "abs.default": AbsOp,
            "log.default": LogOp,
            "ceil.default": CeilOp,
            "floor.default": FloorOp,
            "maximum.default": MaximumOp,
            "minimum.default": MinimumOp,
            "bitwise_not.default": BitwiseNotOp,
            "logical_not.default": LogicalNotOp,
            "clamp.default": ClampOp,
            "logical_and.default": LogicalAndOp,
            "logical_or.default": LogicalOrOp,
            "bitwise_or.Tensor": BitwiseOrOp,
            "bitwise_xor.Tensor": BitwiseXorOp,
            "bitwise_or.Scalar_Tensor": BitwiseOrOp,
            "bitwise_xor.Scalar_Tensor": BitwiseXorOp,
            "bitwise_left_shift.Tensor": BitwiseLeftShiftOp,
            "bitwise_left_shift.Tensor_Scalar": BitwiseLeftShiftOp,
            "bitwise_left_shift.Scalar_Tensor": BitwiseLeftShiftOp,
            "bitwise_right_shift.Tensor": BitwiseRightShiftOp,
            "bitwise_right_shift.Tensor_Scalar": BitwiseRightShiftOp,
            "bitwise_right_shift.Scalar_Tensor": BitwiseRightShiftOp,
            "amin.default": AminOp,
            "min.default": AminOp,
            "min.unary_out": AminOp,
            "avg_pool2d.default": AvgPool2dOp,
            "logical_xor.default": LogicalXorOp,
            "prod.default": ProdOp,
            "prod.dim_int": ProdOp,
            "eq.Tensor": EqTensorOp,
            "ne.Tensor": NeTensorOp,
            "gt.Tensor": GtTensorOp,
            "ge.Tensor": GeTensorOp,
            "lt.Tensor": LtTensorOp,
            "le.Tensor": LeTensorOp,
            "log10.default": Log10Op,
            "log2.default": Log2Op,
            "log1p.default": Log1pOp,
            "expm1.default": Expm1Op,
            "exponential.default": ExponentialOp,
            "exponential.out": ExponentialOp,
            "exponential_.default": ExponentialOp,
            "constant_pad_nd.default": ConstantPadNdOp,
            "reciprocal.default": ReciprocalOp,
            "clamp_min.default": ClampMinOp,
            "clamp_max.default": ClampMaxOp,
            "randint.low": RandIntLowOp,
            "cos.default": CosOp,
            "sin.default": SinOp,
            "argmax.default": ArgMaxOp,
            "split.Tensor": SplitOp,
            "max.default": MaxOp,
            "gt.Scalar": GtOp,
            "_scaled_dot_product_flash_attention_for_cpu.default": ScaledDotProductFlashAttentionForCpuOp,
            "ge.Scalar": GeOp,
            "gcd.default": GcdOp,
            "gcd.out": GcdOp,
            "gcd_.default": GcdOp,
            "kthvalue.default": KthValueOp,
            "kthvalue.values": KthValueOp,
            "_unsafe_index.Tensor": UnsafeIndexOp,
            "eq.Scalar": EqualOp,
            "copy.default": CopyOp,
            "slice_scatter.default": SliceScatterOp,
            "bitwise_and.Tensor": BitwiseAndTensorOp,
            "bitwise_and.Scalar_Tensor": BitwiseAndTensorOp,
            "bitwise_or.Scalar_Tensor_out": BitwiseOrOp,
            "bitwise_xor.Scalar_Tensor_out": BitwiseXorOp,
            "bitwise_left_shift.Tensor_out": BitwiseLeftShiftOp,
            "bitwise_left_shift.Tensor_Scalar_out": BitwiseLeftShiftOp,
            "bitwise_left_shift.Scalar_Tensor_out": BitwiseLeftShiftOp,
            "bitwise_right_shift.Tensor_out": BitwiseRightShiftOp,
            "bitwise_right_shift.Tensor_Scalar_out": BitwiseRightShiftOp,
            "bitwise_right_shift.Scalar_Tensor_out": BitwiseRightShiftOp,
            "index_put.default": IndexPutOp,
            "fill_cache.default": FillCacheOp,
            "update_cache.default": UpdateCacheOp,
            "ne.Scalar": NeScalarOp,
            "cumsum.default": CumsumOp,
            "cumprod.default": CumProdOp,
            "sort.default": SortOp,
            "sort.stable": SortOp,
            "sort.values_stable": SortOp,
            "searchsorted.Tensor": SearchSortedOp,
            "searchsorted.Tensor_out": SearchSortedOp,
            "searchsorted.Scalar": SearchSortedOp,
            "searchsorted.Scalar_out": SearchSortedOp,
            "bucketize.Tensor": BucketizeOp,
            "_tensor_constant": TensorConstantOp,
            "lift_fresh_copy.default": LiftFreshCopyOp,
            "repeat.default": RepeatOp,
            "repeat_interleave.Tensor": RepeatInterleaveOp,
            "repeat_interleave.Tensor_out": RepeatInterleaveOp,
            "repeat_interleave.self_Tensor": RepeatInterleaveOp,
            "repeat_interleave.self_int": RepeatInterleaveOp,
            "as_strided.default": AsStridedOp,
            "as_strided_copy.default": AsStridedOp,
            "as_strided_copy.out": AsStridedOp,
            "as_strided_scatter.default": AsStridedScatterOp,
            "as_strided_scatter.out": AsStridedScatterOp,
            "scatter.src": ScatterSrcOp,
            "scatter.value": ScatterValueOp,
            "scatter.reduce": ScatterReduceOp,
            "scatter.value_reduce": ScatterReduceOp,
            "scatter.reduce_out": ScatterReduceOp,
            "scatter.value_reduce_out": ScatterReduceOp,
            "scatter_.reduce": ScatterReduceOp,
            "scatter_.value_reduce": ScatterReduceOp,
            "scatter_reduce.two": ScatterReduceOp,
            "index_reduce.default": ScatterReduceOp,
            "index_reduce.out": ScatterReduceOp,
            "index_reduce_.default": ScatterReduceOp,
            "gather.default": GatherOp,
            "native_layer_norm.default": NativeLayerNormOp,
            "native_group_norm.default": NativeGroupNormOp,
            "native_batch_norm.default": NativeBatchNormLegitOp,
            "_native_batch_norm_legit.default": NativeBatchNormLegitOp,
            "_native_batch_norm_legit.no_stats": NativeBatchNormLegitNoStatsOp,
            "_native_batch_norm_legit_no_training.default": NativeBatchNormLegitNoTrainingOp,
            "native_dropout.default": NativeDropoutOp,
            "_upsample_lanczos2d_aa_backward.default": UpsampleLanczos2dBackwardOp,
            "_upsample_lanczos2d_aa.default": UpsampleLanczos2dOp,
            "upsample_bilinear2d.vec": UpsampleBilinear2dVecOp,
            "upsample_nearest2d.vec": UpsampleNearest2dVecOp,
            "upsample_trilinear3d.default": UpsampleTrilinear3dOp,
            "grid_sampler_2d.default": GridSampler2dOp,
            "grid_sampler_3d.default": GridSampler3dOp,
            "grid_sampler_3d.out": GridSampler3dOp,
            "col2im.default": Col2imOp,
            "sym_size.int": SymSizeOp,
            "sym_stride.int": SymStrideOp,
            "sym_numel.default": SymNumelOp,
            "sym_storage_offset.default": SymStorageOffsetOp,
            "gelu.default": GeluOp,
            "flip.default": FlipOp,
            "leaky_relu.default": LeakyReluOp,
            "hardtanh.default": HardtanhOp,
            "elu.default": EluOp,
            "sign.default": SignOp,
            "signbit.default": SignbitOp,
            "signbit.out": SignbitOp,
            "round.default": RoundOp,
            "trunc.default": TruncOp,
            "sinh.default": SinhOp,
            "cosh.default": CoshOp,
            "tan.default": TanOp,
            "exp2.default": Exp2Op,
            "zeros.default": ZerosOp,
            "new_zeros.default": ZerosOp,
            "zeros_like.default": ZerosLikeOp,
            "ones_like.default": OnesLikeOp,
            "full_like.default": FullLikeOp,
            "all.default": AllOp,
            "all.dim": AllOp,
            "any.default": AnyOp,
            "any.dim": AnyOp,
            "isinf.default": IsInfOp,
            "isnan.default": IsNanOp,
            "floor_divide.default": FloorDivideOp,
            "fmod.Tensor": FmodOp,
            "fmod.Scalar": FmodOp,
            "remainder.Tensor": RemainderOp,
            "remainder.Scalar": RemainderOp,
            "remainder.Scalar_Tensor": RemainderOp,
            "remainder.Scalar_Tensor_out": RemainderOp,
            "pow.Tensor_Tensor": PowTensorTensorOp,
            "softplus.default": SoftplusOp,
            "hardswish.default": HardswishOp,
            "tile.default": TileOp,
            "stack.default": StackOp,
            "lerp.Tensor": LerpOp,
            "lerp.Scalar": LerpOp,
            "clamp.Tensor": ClampTensorOp,
            "le.Scalar": LeScalarOp,
            "lt.Scalar": LtScalarOp,
            "index_select.default": IndexSelectOp,
            "scatter_add.default": ScatterAddOp,
            "arange.start_step": ArangeStartStepOp,
            "min.dim": MinDimOp,
            "min.dim_min": MinDimOp,
            "argmin.default": ArgMinOp,
            "squeeze.default": SqueezeOp,
            "squeeze.dim": SqueezeDimOp,
            "squeeze.dims": SqueezeDimsOp,
            "unfold.default": UnfoldOp,
            "uniform.default": UniformOp,
            "uniform.out": UniformOp,
            "uniform_.default": UniformOp,
            "cauchy.default": CauchyOp,
            "cauchy.out": CauchyOp,
            "cauchy_.default": CauchyOp,
            "bernoulli.Tensor": BernoulliOp,
            "bernoulli.default": BernoulliOp,
            "bernoulli.p": BernoulliOp,
            "topk.default": TopkOp,
            "moe_experts.default": MoEExpertsOp,
            "unbind.int": UnbindOp,
            # Batched matrix operations
            "baddbmm.default": BaddbmmOp,
            # Special math functions
            "lgamma.default": LgammaOp,
            "digamma.default": DigammaOp,
            "logcumsumexp.default": LogCumsumExpOp,
            "logcumsumexp.out": LogCumsumExpOp,
            "frexp.Tensor": FrexpOp,
            "frexp.Tensor_out": FrexpOp,
            "histc.default": HistcOp,
            "histc.out": HistcOp,
            "igamma.default": IgammaOp,
            "igamma.out": IgammaOp,
            "igamma_.default": IgammaOp,
            "igammac.default": IgammacOp,
            "igammac.out": IgammacOp,
            "igammac_.default": IgammacOp,
            "median.default": MedianOp,
            "median.dim": MedianOp,
            "median.dim_values": MedianOp,
            "median.out": MedianOp,
            "nanmedian.default": NanMedianOp,
            "nanmedian.dim": NanMedianOp,
            "nanmedian.dim_values": NanMedianOp,
            "nanmedian.out": NanMedianOp,
            "mode.default": ModeOp,
            "mode.values": ModeOp,
            "new_empty_strided.default": NewEmptyStridedOp,
            "nonzero_static.default": NonzeroStaticOp,
            "min.other": MinimumOp,
            "min.out": MinimumOp,
            "i0.default": I0Op,
            "erfc.default": ErfcOp,
            "erfinv.default": ErfinvOp,
            "special_entr.default": SpecialEntrOp,
            "special_entr.out": SpecialEntrOp,
            "special_i0e.default": SpecialI0eOp,
            "special_i0e.out": SpecialI0eOp,
            "special_i1.default": SpecialI1Op,
            "special_i1.out": SpecialI1Op,
            "special_i1e.default": SpecialI1eOp,
            "special_i1e.out": SpecialI1eOp,
            "special_modified_bessel_i0.default": I0Op,
            "special_modified_bessel_i0.out": I0Op,
            "special_modified_bessel_i1.default": SpecialI1Op,
            "special_modified_bessel_i1.out": SpecialI1Op,
            "special_erfcx.default": SpecialErfcxOp,
            "special_erfcx.out": SpecialErfcxOp,
            "special_ndtr.default": SpecialNdtrOp,
            "special_ndtr.out": SpecialNdtrOp,
            "special_log_ndtr.default": SpecialLogNdtrOp,
            "special_log_ndtr.out": SpecialLogNdtrOp,
            "special_ndtri.default": SpecialNdtriOp,
            "special_ndtri.out": SpecialNdtriOp,
            "special_spherical_bessel_j0.default": SpecialSphericalBesselJ0Op,
            "special_spherical_bessel_j0.out": SpecialSphericalBesselJ0Op,
            "special_shifted_chebyshev_polynomial_t.default": SpecialShiftedChebyshevPolynomialTOp,
            "special_shifted_chebyshev_polynomial_t.out": SpecialShiftedChebyshevPolynomialTOp,
            "special_shifted_chebyshev_polynomial_u.default": SpecialShiftedChebyshevPolynomialUOp,
            "special_shifted_chebyshev_polynomial_u.out": SpecialShiftedChebyshevPolynomialUOp,
            "special_shifted_chebyshev_polynomial_v.default": SpecialShiftedChebyshevPolynomialVOp,
            "special_shifted_chebyshev_polynomial_v.out": SpecialShiftedChebyshevPolynomialVOp,
            "special_shifted_chebyshev_polynomial_w.default": SpecialShiftedChebyshevPolynomialWOp,
            "special_shifted_chebyshev_polynomial_w.out": SpecialShiftedChebyshevPolynomialWOp,
            "special_modified_bessel_k0.default": SpecialModifiedBesselK0Op,
            "special_modified_bessel_k0.out": SpecialModifiedBesselK0Op,
            "special_modified_bessel_k1.default": SpecialModifiedBesselK1Op,
            "special_modified_bessel_k1.out": SpecialModifiedBesselK1Op,
            "special_scaled_modified_bessel_k0.default": SpecialScaledModifiedBesselK0Op,
            "special_scaled_modified_bessel_k0.out": SpecialScaledModifiedBesselK0Op,
            "special_scaled_modified_bessel_k1.default": SpecialScaledModifiedBesselK1Op,
            "special_scaled_modified_bessel_k1.out": SpecialScaledModifiedBesselK1Op,
            "special_zeta.default": SpecialZetaOp,
            "special_zeta.out": SpecialZetaOp,
            "special_legendre_polynomial_p.default": SpecialLegendrePolynomialPOp,
            "special_legendre_polynomial_p.out": SpecialLegendrePolynomialPOp,
            "special_chebyshev_polynomial_t.default": SpecialChebyshevPolynomialTOp,
            "special_chebyshev_polynomial_t.out": SpecialChebyshevPolynomialTOp,
            "special_chebyshev_polynomial_u.default": SpecialChebyshevPolynomialUOp,
            "special_chebyshev_polynomial_u.out": SpecialChebyshevPolynomialUOp,
            "special_chebyshev_polynomial_v.default": SpecialChebyshevPolynomialVOp,
            "special_chebyshev_polynomial_v.out": SpecialChebyshevPolynomialVOp,
            "special_chebyshev_polynomial_w.default": SpecialChebyshevPolynomialWOp,
            "special_chebyshev_polynomial_w.out": SpecialChebyshevPolynomialWOp,
            "special_hermite_polynomial_h.default": SpecialHermitePolynomialHOp,
            "special_hermite_polynomial_h.out": SpecialHermitePolynomialHOp,
            "special_hermite_polynomial_he.default": SpecialHermitePolynomialHeOp,
            "special_hermite_polynomial_he.out": SpecialHermitePolynomialHeOp,
            "special_laguerre_polynomial_l.default": SpecialLaguerrePolynomialLOp,
            "special_laguerre_polynomial_l.out": SpecialLaguerrePolynomialLOp,
            "special_airy_ai.default": SpecialAiryAiOp,
            "special_airy_ai.out": SpecialAiryAiOp,
            "special_bessel_j0.default": SpecialBesselJ0Op,
            "special_bessel_j0.out": SpecialBesselJ0Op,
            "special_bessel_j1.default": SpecialBesselJ1Op,
            "special_bessel_j1.out": SpecialBesselJ1Op,
            "special_bessel_y0.default": SpecialBesselY0Op,
            "special_bessel_y0.out": SpecialBesselY0Op,
            "special_bessel_y1.default": SpecialBesselY1Op,
            "special_bessel_y1.out": SpecialBesselY1Op,
            # Cumulative operations
            "cummax.default": CummaxOp,
            "cummin.default": CumminOp,
            # Tensor clamp operations
            "clamp_min.Tensor": ClampMinTensorOp,
            "clamp_max.Tensor": ClampMaxTensorOp,
            # Additional elementwise operations
            "hypot.default": HypotOp,
            "copysign.Tensor": CopysignOp,
            "copysign.Scalar": CopysignOp,
            "copysign.Scalar_out": CopysignOp,
            "copysign_.Scalar": CopysignOp,
            "nextafter.default": NextafterOp,
            "masked_scatter.default": MaskedScatterOp,
            "rev.default": RevOp,
            # Scalar arithmetic operations
            "add.Scalar": AddScalarOp,
            "sub.Scalar": SubScalarOp,
            "div.Scalar": DivScalarOp,
            "div.Scalar_mode": DivScalarModeOp,
            "pow.Scalar": PowScalarOp,
            # Reduction operations
            "mean.default": MeanDefaultOp,
            "var.correction": VarCorrectionOp,
            "var.dim": VarDimOp,
            "any.dims": AnyDimsOp,
            # Trigonometric functions
            "acos.default": AcosOp,
            "asin.default": AsinOp,
            "atan.default": AtanOp,
            "atan2.default": Atan2Op,
            "acosh.default": AcoshOp,
            "asinh.default": AsinhOp,
            "atanh.default": AtanhOp,
            # Other operations
            "fill.Scalar": FillScalarOp,
            "diagonal.default": DiagonalOp,
            "diagonal_scatter.default": DiagonalScatterOp,
            "diagonal_scatter.out": DiagonalScatterOp,
            "alias.default": AliasOp,
            "empty.memory_format": EmptyOp,
            "rand.default": RandOp,
            "rand_like.default": RandLikeOp,
            "randint_like.default": RandintLikeOp,
            "randint_like.out": RandintLikeOp,
            "randint_like.Tensor": RandintLikeOp,
            "randint_like.Tensor_out": RandintLikeOp,
            "randint_like.low_dtype": RandintLikeOp,
            "randint_like.low_dtype_out": RandintLikeOp,
            "randn.default": RandnOp,
            "randn_like.default": RandnLikeOp,
            "normal.Tensor_float": NormalOp,
            "normal.Tensor_float_out": NormalOp,
            "normal.float_Tensor": NormalOp,
            "normal.float_Tensor_out": NormalOp,
            "normal.Tensor_Tensor": NormalOp,
            "normal.Tensor_Tensor_out": NormalOp,
            "normal.float_float": NormalOp,
            "normal.float_float_out": NormalOp,
            "normal.out": NormalOp,
            "normal_.default": NormalOp,
            "normal_functional.default": NormalOp,
            "poisson.default": PoissonOp,
            "poisson.out": PoissonOp,
            "multinomial.default": MultinomialOp,
            "multinomial.out": MultinomialOp,
            "log_normal.default": LogNormalOp,
            "log_normal.out": LogNormalOp,
            "log_normal_.default": LogNormalOp,
            "rrelu_with_noise.default": RreluWithNoiseOp,
            "rrelu_with_noise.out": RreluWithNoiseOp,
            "rrelu_with_noise_.default": RreluWithNoiseOp,
            "rrelu_with_noise_functional.default": RreluWithNoiseOp,
            "geometric.default": GeometricOp,
            "geometric.out": GeometricOp,
            "geometric_.default": GeometricOp,
            "select_scatter.default": SelectScatterOp,
            "select_scatter.out": SelectScatterOp,
            "split_with_sizes.default": SplitWithSizesOp,
            "max.dim": MaxDimOp,
            "nonzero.default": NonzeroOp,
            "masked_select.default": MaskedSelectOp,
            "masked_select.out": MaskedSelectOp,
            # Standard deviation operations
            "std.default": StdDefaultOp,
            "std.dim": StdDimOp,
            "std.correction": StdCorrectionOp,
            # Additional reduction operations
            "sum.default": SumDefaultOp,
            "all.dims": AllDimsOp,
            "var.default": VarDefaultOp,
            # Norm operations
            "norm.Scalar": NormScalarOp,
            "norm.ScalarOpt_dim": NormScalarOptDimOp,
            # Backward operations (Gradient Computation)
            "_adaptive_avg_pool2d_backward.default": AdaptiveAvgPool2dBackwardOp,
            "avg_pool2d_backward.default": AvgPool2dBackwardOp,
            "convolution_backward.default": ConvolutionBackwardOp,
            "embedding_dense_backward.default": EmbeddingDenseBackwardOp,
            "max_pool2d_with_indices_backward.default": MaxPool2dWithIndicesBackwardOp,
            "native_group_norm_backward.default": NativeGroupNormBackwardOp,
            "native_layer_norm_backward.default": NativeLayerNormBackwardOp,
            # Bitwise scalar operations
            "bitwise_and.Scalar": BitwiseAndScalarOp,
            "bitwise_or.Scalar": BitwiseOrScalarOp,
            "bitwise_xor.Scalar": BitwiseXorScalarOp,
            "bitwise_and.Scalar_Tensor_out": BitwiseAndTensorOp,
            "bitwise_and_.Tensor": BitwiseAndTensorOp,
            "bitwise_and_.Scalar": BitwiseAndScalarOp,
            "bitwise_or_.Tensor": BitwiseOrOp,
            "bitwise_or_.Scalar": BitwiseOrScalarOp,
            "bitwise_xor_.Tensor": BitwiseXorOp,
            "bitwise_xor_.Scalar": BitwiseXorScalarOp,
            "bitwise_left_shift_.Tensor": BitwiseLeftShiftOp,
            "bitwise_left_shift_.Tensor_Scalar": BitwiseLeftShiftOp,
            "bitwise_right_shift_.Tensor": BitwiseRightShiftOp,
            "bitwise_right_shift_.Tensor_Scalar": BitwiseRightShiftOp,
            # Padding operations
            "reflection_pad1d.default": ReflectionPad1dOp,
            "reflection_pad2d.default": ReflectionPad2dOp,
            "reflection_pad3d.default": ReflectionPad3dOp,
            "replication_pad2d.default": ReplicationPad2dOp,
            "replication_pad3d.default": ReplicationPad3dOp,
            # Other missing core aten operations
            "empty_strided.default": EmptyStridedOp,
            "randperm.default": RandpermOp,
            # Core Aten remaining operations
            "_embedding_bag.default": EmbeddingBagOp,
            "_embedding_bag_forward_only.default": EmbeddingBagOp,
            "_cdist_forward.default": CdistForwardOp,
            "_pdist_forward.default": PdistForwardOp,
            "_fft_r2c.default": FftR2cOp,
            "_fft_r2c.out": FftR2cOp,
            "_fft_c2c.default": FftC2cOp,
            "_fft_c2c.out": FftC2cOp,
            "_fft_c2r.default": FftC2rOp,
            "_fft_c2r.out": FftC2rOp,
            "_local_scalar_dense.default": LocalScalarDenseOp,
            "resize_.default": ResizeOp,
            "resize.default": ResizeOp,
            "complex.default": ComplexOp,
            "complex.out": ComplexOp,
            "view_as_complex.default": ViewAsComplexOp,
            "view_as_real.default": ViewAsRealOp,
            "imag.default": ImagOp,
            "_conj.default": ConjOp,
            "_conj_physical.default": ConjOp,
            "polar.default": PolarOp,
            "polar.out": PolarOp,
        }

        # Named dimensions and cholesky were removed after PyTorch 2.10.
        # Keep the corresponding import paths while their schemas exist.
        for packet, overloads, op_class in (
            ("cholesky", ("default",), CholeskyOp),
            ("kthvalue", ("dimname", "dimname_out"), KthValueOp),
            ("logcumsumexp", ("dimname", "dimname_out"), LogCumsumExpOp),
            ("median", ("names_dim", "names_dim_values"), MedianOp),
            ("nanmedian", ("names_dim", "names_dim_values"), NanMedianOp),
            ("mode", ("dimname", "dimname_out"), ModeOp),
        ):
            op = getattr(torch.ops.aten, packet, None)
            for overload in overloads:
                if hasattr(op, overload):
                    self._ops_map[f"{packet}.{overload}"] = op_class

    @property
    def imported_graphs(self):
        """Returns the imported buddy graphs after compilation."""
        return self._imported_graphs

    @property
    def imported_params(self):
        """Returns the imported model params after compilation."""
        return self._imported_params

    def _torch_dtype_translate(self, dtype):
        match dtype:
            case "torch.uint8":
                return TensorDType.UInt8
            case "torch.uint64":
                return TensorDType.UInt64
            case "torch.int64":
                return TensorDType.Int64
            case "torch.int32":
                return TensorDType.Int32
            case "torch.int8":
                return TensorDType.Int8
            case "torch.float16":
                return TensorDType.Float16
            case "torch.bfloat16":
                return TensorDType.BFloat16
            case "torch.float32":
                return TensorDType.Float32
            case "torch.float64":
                return TensorDType.Float64
            case "torch.complex64":
                return TensorDType.Complex64
            case "torch.complex128":
                return TensorDType.Complex128
            case "torch.bool":
                return TensorDType.Bool
            case _:
                raise NotImplementedError(f"Unsupported dtype: {dtype}")

    def _infer_meta_from_schema(self, schema):
        """Infer scalar metadata from op schema when runtime value is unavailable."""
        if schema is None or len(getattr(schema, "returns", ())) != 1:
            return None

        return_type = str(schema.returns[0].type)
        if "SymInt" in return_type or return_type == "int":
            return [], TensorDType.Int64
        if "SymBool" in return_type or return_type == "bool":
            return [], TensorDType.Bool
        return None

    def _infer_meta_from_call_function_target(self, gm_node):
        target_name = getattr(gm_node.target, "__name__", "")
        if target_name in {"ge", "gt", "le", "lt", "eq", "ne"}:
            return [], TensorDType.Bool
        return None

    def _infer_meta_from_value(self, value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            node_dtype = self._torch_dtype_translate(str(value.dtype))
            return value.shape, node_dtype
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (torch.SymInt, int)):
            return [], TensorDType.Int64
        if isinstance(value, (torch.SymFloat, float)):
            return [], TensorDType.Float32
        if isinstance(value, (torch.SymBool, bool)):
            return [], TensorDType.Bool
        return None

    def _resolve_call_function_node_name(self, target):
        """Map Python call_function targets to Buddy op names."""
        node_name = str(target.__name__)
        scalar_candidate = f"{node_name}.Scalar"
        if scalar_candidate in self._ops_map:
            return scalar_candidate
        return node_name

    def _infer_unbind_output_meta(self, gm_node):
        input_node = gm_node.args[0]
        dim = gm_node.args[1] if len(gm_node.args) > 1 else 0
        input_meta = input_node.meta.get("tensor_meta")
        input_val = input_node.meta.get("val")
        if input_meta is None:
            if not isinstance(input_val, torch.Tensor):
                raise RuntimeError("Missing input meta for aten.unbind.int")
            input_shape = list(input_val.shape)
            input_dtype = input_val.dtype
        else:
            input_shape = list(input_meta.shape)
            input_dtype = input_meta.dtype
        if dim < 0:
            dim += len(input_shape)
        length = input_shape[dim]
        if length < 0:
            raise RuntimeError("Dynamic unbind dimension not supported")
        out_shape = tuple(input_shape[:dim] + input_shape[dim + 1 :])
        node_shape = tuple([out_shape] * length)
        node_dtype = tuple(
            [self._torch_dtype_translate(str(input_dtype))] * length
        )
        return node_shape, node_dtype

    def _resolve_single_output_meta(self, gm_node, tensor_meta, schema):
        if tensor_meta is not None:
            node_dtype = self._torch_dtype_translate(str(tensor_meta.dtype))
            return tensor_meta.shape, node_dtype
        if str(gm_node.target) == "aten.unbind.int":
            return self._infer_unbind_output_meta(gm_node)
        inferred = self._infer_meta_from_value(gm_node.meta.get("val"))
        if inferred is None:
            inferred = self._infer_meta_from_value(
                gm_node.meta.get("example_value")
            )
        if inferred is None:
            inferred = self._infer_meta_from_schema(schema)
        if inferred is None and gm_node.op == "call_function":
            inferred = self._infer_meta_from_call_function_target(gm_node)
        if inferred is None:
            raise RuntimeError(f"Missing tensor_meta for {gm_node.target}")
        return inferred

    def _extract_tensor_out_kwarg_names(self, target) -> list[str]:
        out_kwarg_names: list[str] = []
        schema = getattr(target, "_schema", None)
        if schema is None:
            return out_kwarg_names
        for arg in getattr(schema, "arguments", ()):
            if getattr(arg, "is_out", False):
                arg_type = str(getattr(arg, "type", "")).lower()
                if "tensor" in arg_type:
                    out_kwarg_names.append(arg.name)
        return out_kwarg_names

    def _create_node(
        self,
        gm_node_name: str,
        node_name: str,
        node_input: tuple,
        node_users: list[str],
        node_output_shape: list | None = None,
        node_output_dtype: TensorDType = None,
        node_kwargs: dict | None = None,
    ):
        """
        Create buddy op node from torch aten op.

        Args:
            gm_node_name: The op node class map to buddy op by _ops_map.
            node_name: The op node name to be used.
            node_input: The args input to op node.
            node_output_shape: The list of the op node's output shape.
            node_output_dtype: The TensorDType enum type of the op node's output
            data type.
            node_kwargs: The restful attributes for op node.
        """
        if node_output_shape is None:
            node_output_shape = []
        op_class = self._ops_map[gm_node_name]
        buddy_node = op_class()
        buddy_node._name = node_name
        if gm_node_name == "output":
            for input_arg in node_input[0]:
                if input_arg is None:
                    continue
                buddy_node.add_argument(str(input_arg))
            return buddy_node
        if (
            gm_node_name in ("new_ones.default", "new_zeros.default")
            and len(node_input) >= 2
        ):
            node_input = [node_input[1]]
        elif gm_node_name == "new_full.default" and len(node_input) >= 3:
            node_input = [node_input[1], node_input[2]]

        def _convert_operand(value, collect_parents):
            if isinstance(value, torch.fx.Node):
                name = str(value)
                if collect_parents:
                    buddy_node.add_parent(name)
                return name
            if isinstance(value, torch.dtype):
                return self._torch_dtype_translate(str(value))
            if isinstance(value, list):
                return [
                    _convert_operand(item, collect_parents) for item in value
                ]
            if isinstance(value, tuple):
                return tuple(
                    _convert_operand(item, collect_parents) for item in value
                )
            if isinstance(value, dict):
                return {
                    _convert_operand(key, collect_parents): _convert_operand(
                        item, collect_parents
                    )
                    for key, item in value.items()
                }
            return value

        for input_arg in node_input:
            buddy_node.add_argument(_convert_operand(input_arg, True))
        for user in node_users:
            buddy_node.add_children(user)
        if node_kwargs is None:
            node_kwargs = {}
        buddy_node._keyword_arguments.update(
            _convert_operand(node_kwargs, False)
        )
        buddy_node._tensor_meta["shape"] = node_output_shape
        buddy_node._tensor_meta["dtype"] = node_output_dtype
        return buddy_node

    def _compile_fx(
        self,
        gm: torch.fx.GraphModule,
        inputs: list[torch.Tensor],
        return_type: str = "eager",
    ) -> Any:
        """
        Compiles the provided FX Graph to Buddy Graph.

        Args:
            gm (torch.fx.GraphModule): The GraphModule to be compiled.
            inputs (list[torch.Tensor]): The input tensors.
            return_type (str): Controls the compiled callable that AOTAutograd
                receives from the Buddy compiler.
                - "eager": return the FX graph forward (legacy behavior).
                - "buddy": return a Buddy MLIR execution callable.

        Returns:
            dynamo_run: The function of the ahead-of-time compiled module,
            return for torchdynamo's call.
        """

        # params = {
        #     # **dict(gm.named_parameters(remove_duplicate=False)),
        #     **dict(gm.named_buffers(remove_duplicate=False)),
        # }
        # print(len(params))
        # params_flat, _ = pytree.tree_flatten(params)
        # ===--------------------------------------------------
        # 1. First traverse the graph
        # distinguish input, param, and buffer nodes, and assign
        # index to each node.
        # ===--------------------------------------------------
        inputs_pos = []
        params_pos = []
        buffers_pos = []
        for i, node in enumerate(gm.graph.nodes):
            if i >= len(inputs):
                break
            if not str(node).startswith("l_self"):
                inputs_pos.append(i)
            elif "buffer" in str(node):
                buffers_pos.append(i)
            else:
                params_pos.append(i)

        params_flat = [inputs[i] for i in params_pos + buffers_pos]

        if self._verbose:
            if self._verbose_path is None:
                print("Graph in tabular form:")
                gm.graph.print_tabular()
            else:
                self._verbose_path.parent.mkdir(parents=True, exist_ok=True)
                with (
                    self._verbose_path.open("w") as verbose_file,
                    contextlib.redirect_stdout(verbose_file),
                ):
                    print("Graph in tabular form:")
                    gm.graph.print_tabular()

        def _compiler(_gm: torch.fx.GraphModule, _inputs: list[torch.Tensor]):
            """Compile a FX graph in Aten/Prims IR to MLIR."""
            # The native memref ABI accepts tensors. Specialize backed symbolic
            # scalar inputs and let Dynamo invalidate the graph on a new value.
            from torch.fx.experimental.symbolic_shapes import (
                free_unbacked_symbols,
                guard_int,
            )

            placeholders = [n for n in _gm.graph.nodes if n.op == "placeholder"]
            scalar_positions = set()
            specialized = {}
            for i, (node, value) in enumerate(zip(placeholders, _inputs)):
                if isinstance(value, torch.SymInt):
                    scalar_positions.add(i)
                    if node.users:
                        specialized[node] = guard_int(value)
            for node in _gm.graph.nodes:
                value = node.meta.get("val")
                if (
                    node.op == "call_function"
                    and isinstance(value, torch.SymInt)
                    and not free_unbacked_symbols(value)
                ):
                    specialized[node] = guard_int(value)

            # Keep the AOT graph intact. Its forward may still be executed
            # when the caller only imports the graph.
            def substitute_scalar(arg):
                return specialized.get(arg, arg)

            output = next(
                node for node in _gm.graph.nodes if node.op == "output"
            )
            tensor_outputs = []
            non_tensor_outputs = {}
            for i, value in enumerate(output.args[0]):
                if not isinstance(value, torch.fx.Node):
                    non_tensor_outputs[i] = value
                elif value in specialized:
                    non_tensor_outputs[i] = specialized[value]
                else:
                    tensor_outputs.append(value)
            graph = Graph(
                self._ops_registry,
                self._func_name,
                DeviceType.CPU,
                self._verbose,
                self._verbose_path,
                self._enable_external_calls,
            )
            graph._params_ref = params_flat
            graph._runtime_inputs_ref = [
                inputs[i] for i in inputs_pos if i not in scalar_positions
            ]
            param_nodes = []
            buffers_nodes = []
            input_nodes = []
            other_nodes = []
            all_nodes = list(_gm.graph.nodes)
            # ===--------------------------------------------------
            # 2. Second traverse the graph
            # collect each type of nodes into the corresponding list.
            # ===--------------------------------------------------
            for i, node in enumerate(all_nodes):
                if node in specialized or i in scalar_positions:
                    continue
                if i in params_pos:
                    param_nodes.append(node)
                elif i in buffers_pos:
                    buffers_nodes.append(node)
                elif i in inputs_pos:
                    input_nodes.append(node)
                else:
                    other_nodes.append(node)
            gm_nodes = [
                (NodeType.FakeNode, param_nodes),
                (NodeType.FakeNode, buffers_nodes),
                (NodeType.InputNode, input_nodes),
                (NodeType.OtherNode, other_nodes),
            ]
            # ===--------------------------------------------------
            # 3. Third traverse the graph
            # turn FX graph into Buddy graph.
            # turn gm_nodes into buddy_nodes.
            # ===--------------------------------------------------
            for node_type, gm_nodes_sublist in gm_nodes:
                for gm_node in gm_nodes_sublist:
                    if _is_unsupported_get_attr(gm_node):
                        continue
                    source_meta = extract_source_meta(gm_node)
                    node_users = [
                        str(user)
                        for user in gm_node.users
                        if user not in specialized
                    ]

                    if gm_node.op == "call_function":
                        schema = getattr(gm_node.target, "_schema", None)
                        if (
                            schema is not None
                            and len(getattr(schema, "returns", ())) == 0
                        ):
                            continue
                    if gm_node.op == "placeholder":
                        node_dtype = self._torch_dtype_translate(
                            str(gm_node.meta["tensor_meta"].dtype)
                        )
                        buddy_node = self._create_node(
                            gm_node.op,
                            gm_node.name,
                            gm_node.args,
                            node_users,
                            gm_node.meta["tensor_meta"].shape,
                            node_dtype,
                        )

                    elif gm_node.op == "output":
                        buddy_node = self._create_node(
                            gm_node.op,
                            gm_node.name,
                            (tensor_outputs,),
                            node_users,
                        )

                    elif gm_node.target is operator.getitem:
                        node_dtype = self._torch_dtype_translate(
                            str(gm_node.meta["tensor_meta"].dtype)
                        )
                        buddy_node = self._create_node(
                            str(gm_node.target.__name__),
                            gm_node.name,
                            gm_node.args,
                            node_users,
                            gm_node.meta["tensor_meta"].shape,
                            node_dtype,
                        )
                    elif gm_node.op == "get_attr":
                        if "_tensor_constant" in gm_node.name:
                            import re

                            stack_trace = gm_node.meta.get("stack_trace") or ""
                            match = re.search(
                                r"torch\.tensor\(([-+]?\d+(\.\d+)?), dtype=[a-zA-Z]+\)",
                                stack_trace,
                            )
                            value = None
                            if match:
                                value = float(match.group(1))
                            val = gm_node.meta.get("val")
                            if value is None:
                                if isinstance(val, torch.Tensor):
                                    if val.numel() == 1:
                                        value = val.item()
                                    else:
                                        # Dense folded tensor constants appear
                                        # in LLM masks/positions. Preserve the
                                        # payload so TTIR lowering can emit a
                                        # real tensor constant instead of a
                                        # scalar-only placeholder.
                                        t = val.detach().cpu().contiguous()
                                        try:
                                            if t.dtype == torch.bfloat16:
                                                value = t.float().numpy()
                                            else:
                                                value = t.numpy()
                                        except (TypeError, RuntimeError):
                                            if t.dtype == torch.bfloat16:
                                                value = np.asarray(
                                                    t.tolist(), dtype=np.float32
                                                )
                                            else:
                                                value = np.asarray(t.tolist())
                                elif isinstance(val, (int, float)):
                                    value = val
                            if value is None:
                                raise NotImplementedError(
                                    "Unsupported _tensor_constant format"
                                )

                            gm_node.insert_arg(len(gm_node.args), value)
                            val = gm_node.meta.get("val")
                            node_shape = list(val.shape)
                            node_dtype = self._torch_dtype_translate(
                                str(val.dtype)
                            )
                            buddy_node = self._create_node(
                                "_tensor_constant",
                                gm_node.name,
                                gm_node.args,
                                node_users,
                                node_shape,
                                node_dtype,
                                node_kwargs=gm_node.kwargs,
                            )
                    else:
                        tensor_meta = gm_node.meta.get("tensor_meta")
                        val = gm_node.meta.get("val")
                        # num_returns = len(gm_node.target._schema.returns)
                        schema = getattr(gm_node.target, "_schema", None)
                        num_returns = (
                            len(val)
                            if isinstance(val, (list, tuple))
                            else (
                                len(getattr(schema, "returns", ()))
                                if schema is not None
                                else 1
                            )
                        )
                        if num_returns == 1:
                            node_shape, node_dtype = (
                                self._resolve_single_output_meta(
                                    gm_node, tensor_meta, schema
                                )
                            )
                        elif num_returns > 1:
                            node_dtype = tuple(
                                [
                                    self._torch_dtype_translate(
                                        str(val_item.dtype)
                                    )
                                    for val_item in val
                                ]
                            )
                            node_shape = tuple(
                                [val_item.shape for val_item in val]
                            )
                        else:
                            raise RuntimeError("Zero returns is not supported.")

                        gm_node_name = self._resolve_call_function_node_name(
                            gm_node.target
                        )
                        buddy_node = self._create_node(
                            gm_node_name,
                            gm_node.name,
                            torch.fx.map_arg(gm_node.args, substitute_scalar),
                            node_users,
                            node_shape,
                            node_dtype,
                            node_kwargs=torch.fx.map_arg(
                                gm_node.kwargs, substitute_scalar
                            ),
                        )
                        if isinstance(
                            buddy_node, (RandOp, RandnOp, RandpermOp)
                        ):
                            buddy_node._native_cpu_rng = return_type == "buddy"
                        buddy_node._torch_op = str(gm_node.target.__name__)
                        buddy_node._torch_out_kwarg_names = (
                            self._extract_tensor_out_kwarg_names(gm_node.target)
                        )
                    buddy_node._source_meta = source_meta
                    graph.add_node(node=buddy_node, node_type=node_type)
            # ===--------------------------------------------------
            # 5. Fifth traverse the graph
            # perform the graph transformation. This step is performed
            # by each frontend pass itself.
            # ===--------------------------------------------------
            transform_list = [
                maxpool2d_simplify,
            ]
            enabled_external_groups = []
            if self._enable_external_calls:
                for (
                    group_name,
                    group_transforms,
                ) in EXTERNAL_CALL_TRANSFORM_GROUPS.items():
                    transform_list.extend(group_transforms)
                    enabled_external_groups.append(group_name)
            if self._trace is not None:
                transform_list.append(trace_insertion(self._trace))
            graph._enabled_external_groups = enabled_external_groups
            graph.perform(transform_list)
            self._imported_graphs.append(graph)
            self._imported_params[graph] = params_flat
            if return_type == "eager":
                return _gm.forward
            if return_type == "buddy":
                exec_list = (
                    self._dynamo_run_for_graph(graph)
                    if tensor_outputs
                    else None
                )

                # These ATen ops promise a particular output layout. The
                # memref lowering can materialize a contiguous buffer, e.g.
                # for a transposed clone or a channels-last resize.
                output_strides = {}
                uninitialized = set()
                for index, node in enumerate(tensor_outputs):
                    schema = getattr(node.target, "_schema", None)
                    if schema is not None and schema.name in (
                        "aten::clone",
                        "aten::empty_strided",
                        "aten::_upsample_inter_area2d",
                        "aten::_upsample_lanczos2d_aa",
                    ):
                        if schema.name == "aten::empty_strided":
                            uninitialized.add(index)
                        output_strides[index] = tuple(
                            int(stride)
                            for stride in node.meta["tensor_meta"].stride
                        )

                def _exec(*args):
                    outs = (
                        exec_list(
                            *(
                                arg
                                for i, arg in enumerate(args)
                                if i not in scalar_positions
                            )
                        )
                        if exec_list is not None
                        else []
                    )
                    for index, stride in output_strides.items():
                        out = outs[index]
                        if out.stride() != stride:
                            outs[index] = torch.empty_strided(
                                out.shape,
                                stride,
                                dtype=out.dtype,
                                device=out.device,
                            )
                            if index not in uninitialized:
                                outs[index].copy_(out)
                    for i, value in non_tensor_outputs.items():
                        outs.insert(i, value)
                    if len(outs) == 1:
                        return outs[0]
                    return tuple(outs)

                return _exec
            raise ValueError(
                f"Unsupported return_type={return_type!r}; expected 'eager' or 'buddy'."
            )

        return aot_module_simplified(
            gm,
            inputs,
            fw_compiler=_compiler,
            decompositions=self._aot_autograd_decomposition,
        )

    def __call__(
        self, gm: torch.fx.GraphModule, inputs: list[torch.Tensor]
    ) -> Any:
        """
        A callable method that wraps around the `_compile_fx` method.

        Args:
            gm (torch.fx.GraphModule): The GraphModule to be compiled.
            inputs (list[torch.Tensor]): The input tensors.

        Returns:
            dynamo_run: The function of the ahead-of-time compiled module,
            return for torchdynamo's call.
        """
        return self._compile_fx(gm, inputs)

    def importer(self, model, *args, **kwargs) -> list[Graph]:
        """
        Imports the provided model as MLIR module and flat parameters.

        Args:
            model: The model to be imported.
            args: Arguments for the model.
            kwargs: Keyword arguments for the model.

        Returns:
            imported_graphs: The imported buddy graphs.
        """
        if hasattr(model, "config") and model.config is not None:
            self._model_config = model.config.__class__.from_dict(
                model.config.to_dict()
            )
        if (
            "use_cache" in kwargs
            and kwargs["use_cache"]
            and "past_key_values" in kwargs
        ):
            self._model_config.decode_with_cache = True
        else:
            self._model_config.decode_with_cache = False
        try:
            model_opt = dynamo.optimize(self._compile_fx)(model)
            model_opt(*args, **kwargs)
            return self._imported_graphs
        except Exception as e:
            msg = str(e)
            if "list index out of range" not in msg:
                raise

            self._imported_graphs = []
            self._imported_params = {}

            tensor_positions = [
                i for i, arg in enumerate(args) if isinstance(arg, torch.Tensor)
            ]
            tensor_args = [args[i] for i in tensor_positions]
            if not tensor_args:
                raise

            def _fallback_model(*tensor_only_args):
                full_args = list(args)
                for idx, pos in enumerate(tensor_positions):
                    tensor_arg = tensor_only_args[idx]
                    full_args[pos] = (
                        tensor_arg.clone()
                        if isinstance(tensor_arg, torch.Tensor)
                        else tensor_arg
                    )
                out = model(*tuple(full_args), **kwargs)
                if isinstance(out, tuple):
                    return out
                return (out,)

            fx_gm = make_fx(
                _fallback_model,
                decomposition_table=self._aot_autograd_decomposition,
            )(*tensor_args)
            self._compile_fx(fx_gm, tensor_args)
            return self._imported_graphs

    def importer_by_export(
        self, module: torch.nn.Module, *args, **kwargs
    ) -> list[Graph]:
        """
        Imports the provided model as MLIR module and flat parameters by `torch.export.export`.
        The previous `importer` method use the dynamo API, which may cause the imported FX graph
        have input arguments in a different order from the original PyTorch model. See also:

        -  [PyTorch Export API](https://docs.pytorch.org/docs/stable/export.html)
        -  [PyTorch Issue #128334](https://github.com/pytorch/pytorch/issues/128334)

        Args:
            module: `torch.nn.Module` The model to be imported.
            args: Arguments for the model.
            kwargs: Keyword arguments for the model.

        Returns:
            imported_graphs: The imported buddy graphs.
        """
        exported_program = torch.export.export(module, args, kwargs)
        self._compile_fx(exported_program.graph_module, list(args))
        return self._imported_graphs

    def _dynamo_run_for_graph(self, graph):
        """
        Build an execution callable for a specific Buddy graph.
        """

        def get_lib_extension():
            if platform.system() == "Linux":
                return ".so"
            elif platform.system() == "Darwin":
                return ".dylib"
            else:
                raise RuntimeError("Unsupported platform")

        def get_openmp_runtime_path(lib_base_path, lib_extension):
            # Reuse an already loaded OpenMP runtime to avoid double-loading
            # a second libomp when PyTorch has initialized one in-process.
            if platform.system() == "Linux":
                try:
                    with open("/proc/self/maps", encoding="utf-8") as maps:
                        for line in maps:
                            path = line.strip().split()[-1]
                            if os.path.isabs(path) and os.path.basename(
                                path
                            ).startswith("libomp."):
                                return os.path.realpath(path)
                except OSError:
                    pass

            resolved = ctypes.util.find_library("omp")
            # On Linux, find_library often returns only a soname.
            # MLIR's JIT must load by path; a bare soname is resolved relative
            # to cwd and breaks under llvm-lit.
            # (e.g. examples/BuddyJIT/libomp.so.5 missing)
            if (
                resolved
                and os.path.isabs(resolved)
                and os.path.isfile(resolved)
            ):
                return resolved

            llvm_build_dir = os.path.abspath(
                os.path.join(lib_base_path, os.pardir)
            )
            candidate_dirs = [
                lib_base_path,
                # LLVM runtimes mode builds libomp here before install.
                os.path.join(
                    llvm_build_dir,
                    "runtimes",
                    "runtimes-bins",
                    "openmp",
                    "runtime",
                    "src",
                ),
            ]
            for candidate_dir in candidate_dirs:
                candidate = os.path.join(
                    candidate_dir, "libomp" + lib_extension
                )
                if os.path.isfile(candidate):
                    return candidate

            return os.path.join(lib_base_path, "libomp" + lib_extension)

        graph.compile()

        # Collect dependency libraries.
        lib_extension = get_lib_extension()
        lib_names = ["libmlir_runner_utils", "libmlir_c_runner_utils"]
        path_prefix = os.path.dirname(os.path.abspath(__file__))

        LLVM_LIBS_DIR = os.getenv("LLVM_LIBS_DIR")
        if LLVM_LIBS_DIR:
            # Out-of-Tree LLVM
            lib_base_path = LLVM_LIBS_DIR
        else:
            # Local LLVM
            lib_base_path = os.path.join(
                path_prefix, "../../../../llvm/build/lib/"
            )
            lib_base_path = os.path.abspath(lib_base_path)

        shared_libs = [
            os.path.join(lib_base_path, lib_name + lib_extension)
            for lib_name in lib_names
        ]
        shared_libs.append(
            get_openmp_runtime_path(lib_base_path, lib_extension)
        )

        def external_library(name):
            # CMake places runtime libraries alongside python_packages; the
            # wheel stages the same files under the sibling buddy_tools package.
            root = Path(path_prefix).parents[1]
            filename = name + lib_extension
            build_library = root.parent / "lib" / filename
            wheel_library = root / "buddy_tools" / "lib" / filename
            return str(
                wheel_library if wheel_library.is_file() else build_library
            )

        read_lapack_status = None
        if any(
            isinstance(n, (MatrixSqrthOp, LinalgPolarOp)) for n in graph.body
        ):
            library = external_library("libbuddy_external_lapack")
            if not os.path.isfile(library):
                raise RuntimeError(
                    "Build buddy_external_lapack with LP64 LAPACK for matrix_sqrth and linalg_polar"
                )
            shared_libs.append(library)
            read_lapack_status = ctypes.CDLL(library).buddy_take_lapack_info
            read_lapack_status.restype = ctypes.c_int
            read_lapack_status.argtypes = []
        enabled_external_groups = getattr(graph, "_enabled_external_groups", [])
        if self._enable_external_calls:
            for group_name in enabled_external_groups:
                lib_name = EXTERNAL_CALL_GROUP_LIBS[group_name]
                shared_libs.append(external_library(lib_name))

        if any(
            isinstance(node, RandnOp)
            and getattr(node, "_native_cpu_rng", False)
            and node.tensor_meta["dtype"]
            in (TensorDType.Float32, TensorDType.Float64)
            for node in graph.body
        ):
            library = external_library("libbuddy_torch_normal")
            if not os.path.isfile(library):
                raise RuntimeError(
                    "Configure Buddy with the active PyTorch installation and build buddy_torch_normal"
                )
            shared_libs.append(library)

        # Define execution engine.
        ee = ExecutionEngine(
            graph._imported_module,
            opt_level=3,
            shared_libs=shared_libs,
            enable_pic=platform.machine().startswith("riscv"),
        )

        uses_cpu_rng = any(
            getattr(node, "_native_cpu_rng", False) for node in graph.body
        )
        if uses_cpu_rng:
            _cpu_random.register(ee)

        def exec_buddy_graph(*args):
            """
            Execute a graph using TorchDynamo with the provided input tensors.

            Args:
                *args: list[torch.Tensor]
                Input tensors to be passed to the graph's function.

            Returns:
            list[torch.Tensor]
                The result of executing the graph, represented as a list of
                output tensors.
            """

            def _tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
                if tensor.device.type != "cpu":
                    tensor = tensor.cpu()
                tensor = tensor.contiguous()
                if tensor.dtype == torch.bfloat16:
                    # NumPy transports BF16 memrefs as raw 16-bit words.
                    tensor = tensor.view(torch.uint16)
                return tensor.numpy()

            input_arrays = []
            input_descs = []
            input_slots = []
            for tensor in args:
                npy = _tensor_to_numpy(tensor)
                npy = np.array(npy, copy=True)
                input_arrays.append(npy)
                desc = rt.get_ranked_memref_descriptor(npy)
                input_descs.append(desc)
                input_slots.append(ctypes.pointer(ctypes.pointer(desc)))

            output_struct = graph._output_descriptor()
            output_ptr = ctypes.pointer(output_struct)
            output_slot = ctypes.pointer(output_ptr)

            ee.invoke(graph._func_name, output_slot, *input_slots)
            if uses_cpu_rng:
                _cpu_random.check_errors()
            if read_lapack_status is not None:
                info = read_lapack_status()
                if info == -10000:
                    raise RuntimeError(
                        "LAPACK workspace exceeds the LP64 size limit"
                    )
                if info == -10001:
                    raise MemoryError("could not allocate LAPACK workspace")
                if info:
                    raise RuntimeError(
                        f"LAPACK factorization failed with info={info}"
                    )

            output_tensors = []
            for i in range(len(graph._output_memref)):
                out_desc = getattr(output_struct, str(i))
                out = rt.ranked_memref_to_numpy(ctypes.pointer(out_desc))
                tensor = (
                    torch.from_numpy(out)
                    if isinstance(out, np.ndarray)
                    else torch.tensor(out)
                )
                if graph._output_element_types[i] == "bf16":
                    tensor = tensor.view(torch.bfloat16)
                output_tensors.append(tensor)
            return output_tensors

        return exec_buddy_graph

    def dynamo_run(self):
        """
        A callable method that wraps around the `exec_buddy_graph` method.

        Returns:
            exec_buddy_graph: The function of the ahead-of-time compiled module,
            return for torchdynamo's call.
        """
        # Dynamo's graph break may import more than one graph.
        graph = self._imported_graphs[-1]
        return self._dynamo_run_for_graph(graph)


class TorchCompileBackend:
    """
    TorchDynamo backend wrapper for `torch.compile(backend=...)`.

    The backend callable signature is:
        backend(gm, example_inputs) -> callable
    """

    def __init__(self, compiler: DynamoCompiler) -> None:
        self._compiler = compiler

    def __call__(
        self, gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]
    ):
        # Keep per-compile state bounded; torch.compile caches the returned
        # callable per-graph, so this is safe for common use.
        self._compiler._imported_graphs = []
        self._compiler._imported_params = {}
        return self._compiler._compile_fx(
            gm, list(example_inputs), return_type="buddy"
        )


def make_default_torch_backend() -> TorchCompileBackend:
    with contextlib.suppress(Exception):
        # Some builds do not eagerly expose `torch._inductor.lowering` as an
        # attribute. Inductor decompositions may access it via
        # `torch._inductor.lowering`, so import the submodule explicitly to
        # avoid runtime AttributeError.
        import torch._inductor.lowering  # noqa: F401

    from torch._inductor.decomposition import decompositions as inductor_decomp

    compiler = DynamoCompiler(
        primary_registry=tosa_ops_registry,
        aot_autograd_decomposition=inductor_decomp,
    )
    return TorchCompileBackend(compiler)


# Public default backend instance for `torch.compile(backend=...)`.
dynamo_compiler = make_default_torch_backend()
