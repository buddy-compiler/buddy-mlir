"""Decomposition of grouped GEMM with runtime partition offsets."""

import torch


def _grouped_mm(left, right, offs, bias, out_dtype):
    if bias is not None or out_dtype not in (None, left.dtype):
        raise NotImplementedError(
            "Grouped GEMM requires matching output dtype and no bias"
        )
    if left.ndim == right.ndim == 3:
        if offs is not None:
            raise ValueError("Batched grouped GEMM takes no offsets")
        return torch.bmm(left, right)
    if offs is None:
        raise ValueError("Grouped GEMM with a matrix operand needs offsets")
    split_k = left.ndim == right.ndim == 2
    by_row = left.ndim == 2 and not split_k
    extent = (
        left.shape[1]
        if split_k
        else left.shape[0]
        if by_row
        else right.shape[1]
    )
    positions = torch.arange(extent, device=left.device, dtype=offs.dtype)
    if split_k:
        groups = []
    else:
        rows = left.shape[-2]
        cols = right.shape[-1]
        result = left.new_empty((rows, cols))
    start = 0
    for group in range(offs.shape[0]):
        end = offs[group]
        mask = (positions >= start) & (positions < end)
        if split_k:
            a = torch.where(mask.unsqueeze(0), left, 0)
            b = torch.where(mask.unsqueeze(1), right, 0)
            groups.append(torch.mm(a, b))
        elif by_row:
            result = torch.where(
                mask.unsqueeze(1), torch.mm(left, right[group]), result
            )
        else:
            result = torch.where(
                mask.unsqueeze(0), torch.mm(left[group], right), result
            )
        start = end
    if split_k:
        return (
            torch.stack(groups)
            if groups
            else left.new_empty((0, left.shape[0], right.shape[1]))
        )
    return result


def grouped_mm(left, right, offs=None, bias=None, out_dtype=None):
    result = _grouped_mm(left, right, offs, bias, out_dtype)
    # ATen's CPU kernel aligns each output row to a 16-byte boundary.
    if torch.version.hip is None:
        cols = result.shape[-1]
        padding = -cols % (16 // result.element_size())
        if padding:
            return torch.nn.functional.pad(result, (0, padding))[..., :cols]
    return result
