"""ATen CPU power sums, without the final norm root.

See native/ForeachOpsKernels.cpp and native/SharedReduceOps.h NormOps.
In particular, zero/infinite orders use ordinary power sums, not the
special zero/infinite-order rules of vector_norm.
"""

from __future__ import annotations

import torch

_REAL_DTYPES = {
    torch.complex64: torch.float32,
    torch.complex128: torch.float64,
}
if hasattr(torch, "complex32"):
    _REAL_DTYPES[torch.complex32] = torch.float16


def linalg_powsum(self, ord=2, dim=None, keepdim=False, *, dtype=None):
    if isinstance(ord, complex):
        if ord.imag != 0:
            raise RuntimeError(
                "value cannot be converted to type double without overflow"
            )
        ord = ord.real
    elif isinstance(ord, bool):
        ord = float(ord)
    rank = self.dim()
    dims = (
        tuple(range(rank))
        if dim is None or dim == [] or dim == ()
        else (dim,)
        if isinstance(dim, int)
        else tuple(dim)
    )
    normalized = tuple(
        axis + max(rank, 1) if axis < 0 else axis for axis in dims
    )
    if any(axis < 0 or axis >= max(rank, 1) for axis in normalized):
        raise IndexError("Dimension out of range")
    if len(set(normalized)) != len(normalized):
        raise RuntimeError("dim appears multiple times in the list of dims")
    compute_dtype = dtype
    if compute_dtype is None:
        compute_dtype = (
            self.dtype
            if self.is_floating_point() or self.is_complex()
            else torch.int64
        )
    result_dtype = _REAL_DTYPES.get(compute_dtype, compute_dtype)
    shape = (
        tuple(
            1 if axis in normalized else size
            for axis, size in enumerate(self.shape)
        )
        if keepdim
        else tuple(
            size
            for axis, size in enumerate(self.shape)
            if axis not in normalized
        )
    )
    if 0 in shape:
        # Native returns immediately for an empty *output*, even for an
        # otherwise unsupported integer computation dtype. No data is read.
        return torch.empty(shape, dtype=result_dtype, device=self.device)
    if rank and any(self.shape[axis] == 0 for axis in normalized):
        # Kernel checks the order, then handles an empty reduction before
        # dtype dispatch. Even integral inputs therefore produce typed zeros.
        return torch.zeros(shape, dtype=result_dtype, device=self.device)
    if result_dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise NotImplementedError(
            "powsum_cpu requires a floating or complex computation dtype"
        )
    singleton = (
        all(self.shape[axis] == 1 for axis in normalized) if rank else True
    )
    value = self
    if singleton and dtype is not None:
        # LinearAlgebra.cpp explicitly casts before make_reduction in this
        # branch. In particular, complex -> real intentionally drops imag.
        value = value.to(dtype if self.is_complex() else result_dtype)
    if value.is_complex():
        complex_dtype = {
            torch.float16: torch.complex32,
            torch.float32: torch.complex64,
            torch.float64: torch.complex128,
        }.get(result_dtype)
        if complex_dtype is None:
            raise RuntimeError("unsupported real dtype for complex input")
        value = value.to(complex_dtype)
        if complex_dtype == torch.complex32:
            value = value.to(torch.complex64)
    else:
        # CPU make_reduction chooses a real input dtype for a real input,
        # including a requested complex dtype whose output is real.
        value = value.to(result_dtype)
        if result_dtype in (torch.float16, torch.bfloat16):
            value = value.to(torch.float32)
    powered = torch.pow(value.abs(), ord)
    if rank == 0:
        return powered.to(result_dtype)
    return torch.sum(powered, dim=dim, keepdim=keepdim).to(result_dtype)


def foreach_powsum(self, ord=2, dtype=None):
    if not isinstance(self, (list, tuple)) or not all(
        isinstance(t, torch.Tensor) for t in self
    ):
        raise TypeError("Expected a tensor list")
    if not self:
        raise RuntimeError("Tensor list must have at least one tensor.")
    return [linalg_powsum(t, ord, dtype=dtype) for t in self]
