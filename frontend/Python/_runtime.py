# ===- _runtime.py -------------------------------------------------------------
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
# Reusable call frames and input/output buffer handling for Torch JIT execution.
#
# ===---------------------------------------------------------------------------

import ctypes
import math
import threading

import numpy as np
import torch
from buddy_mlir import runtime as rt

_NP_TO_TORCH_DTYPE = {
    np.dtype(np.bool_): torch.bool,
    np.dtype(np.uint8): torch.uint8,
    np.dtype(np.int8): torch.int8,
    np.dtype(np.int16): torch.int16,
    np.dtype(np.uint16): getattr(torch, "uint16", torch.int16),
    np.dtype(np.int32): torch.int32,
    np.dtype(np.int64): torch.int64,
    np.dtype(np.float16): torch.float16,
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float64): torch.float64,
    np.dtype(np.complex64): torch.complex64,
    np.dtype(np.complex128): torch.complex128,
}

_PTR_MASK = (1 << (ctypes.sizeof(ctypes.c_void_p) * 8)) - 1


def _raw_addr(value) -> int:
    """Normalize a raw or signed c_longlong address to unsigned uintptr_t."""
    return (value & _PTR_MASK) if value else 0


def _ptr_addr(ptr) -> int:
    """Return the integer address of a ctypes pointer, normalizing NULL to 0."""
    return _raw_addr(ctypes.cast(ptr, ctypes.c_void_p).value)


def _numpy_to_torch(array: np.ndarray) -> torch.Tensor:
    if array.dtype == np.uint16 and not hasattr(torch, "uint16"):
        return torch.from_numpy(array.view(np.int16))
    return torch.from_numpy(array)


def _descriptor_to_numpy(descriptor, pointer):
    """Convert a ranked memref descriptor to NumPy, handling NULL empty views."""
    if _ptr_addr(descriptor.aligned) == 0:
        shape_attr = (
            descriptor.shape
            if hasattr(descriptor, "shape")
            else getattr(descriptor, "sizes", None)
        )
        if shape_attr is not None:
            shape = tuple(int(dim) for dim in shape_attr)
            if 0 in shape:
                c_elem = type(descriptor.aligned)._type_
                dummy = (c_elem * 1)()
                base_arr = rt.to_numpy(np.ctypeslib.as_array(dummy))
                byte_strides = tuple(
                    int(s) * base_arr.itemsize for s in descriptor.strides
                )
                return np.lib.stride_tricks.as_strided(
                    base_arr[:0], shape=shape, strides=byte_strides
                )
    return rt.ranked_memref_to_numpy(pointer)


class _OwnedArray(np.ndarray):
    """Retain an allocation owner through NumPy views and Torch storage."""

    def __array_finalize__(self, parent):
        self.owner = getattr(parent, "owner", None)


class _InputBackedArray(np.ndarray):
    """Keep copied inputs alive when a result aliases their storage."""

    inputs: tuple[np.ndarray, ...]

    def __array_finalize__(self, parent):
        self.inputs = getattr(parent, "inputs", ())


class _CallFrame:
    def __init__(self, graph, arrays, signature, torch_signature=None):
        self.signature = signature
        self.torch_signature = torch_signature
        self.arity = len(arrays)
        self.all_borrowed = (True,) * self.arity
        self.active = False
        self.descriptors = []
        self.aligned_slots = []
        for array in arrays:
            template = rt.get_ranked_memref_descriptor(array)
            # Copy metadata without retaining the first invocation's arrays.
            descriptor = type(template).from_buffer_copy(template)
            self.descriptors.append(descriptor)
            self.aligned_slots.append(
                ctypes.c_void_p.from_buffer(
                    descriptor, type(descriptor).aligned.offset
                )
            )
        self.input_slots = [
            ctypes.pointer(ctypes.pointer(d)) for d in self.descriptors
        ]
        self.output = graph._output_descriptor()
        self.output_slot = ctypes.pointer(ctypes.pointer(self.output))
        self.output_descriptors = [
            getattr(self.output, str(i))
            for i in range(len(graph._output_memref))
        ]
        self.output_pointers = [
            ctypes.pointer(descriptor) for descriptor in self.output_descriptors
        ]
        slots = [self.output_slot, *self.input_slots]
        self.packed = (ctypes.c_void_p * len(slots))(
            *(ctypes.cast(slot, ctypes.c_void_p).value for slot in slots)
        )


def _fast_torch_signature(args):
    sig = []
    for tensor in args:
        if (
            type(tensor) is not torch.Tensor
            or tensor.device.type != "cpu"
            or not tensor.is_contiguous()
            or tensor.is_conj()
            or tensor.is_neg()
        ):
            return None
        sig.append((tensor.dtype, tensor.shape, tensor.stride()))
    return tuple(sig)


def _prepare_tensor_input(tensor, *, readonly=False):
    """Prepare a contiguous CPU ABI buffer without changing BF16 bits."""
    if tensor.requires_grad:
        tensor = tensor.detach()
    copied = False
    if tensor.device.type != "cpu":
        tensor = tensor.cpu()
        copied = True
    if tensor.is_conj() or tensor.is_neg():
        orig_ptr = tensor.data_ptr()
        tensor = tensor.resolve_conj().resolve_neg()
        copied = copied or (tensor.data_ptr() != orig_ptr)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
        copied = True
    if tensor.dtype == torch.bfloat16:
        array = tensor.view(torch.int16).numpy().view(np.uint16)
        if readonly or copied:
            return array, not copied
        return array.copy(), False
    array = tensor.numpy()
    if readonly or copied:
        return array, not copied
    return np.array(array, copy=True), False


def _array_bounds(array) -> tuple[int, int]:
    """Return the [min_byte, end_byte) span of a strided NumPy array."""
    data = _raw_addr(array.ctypes.data)
    if not array.size:
        return data, data
    neg_span = sum(
        (size - 1) * stride
        for size, stride in zip(array.shape, array.strides)
        if stride < 0
    )
    pos_span = sum(
        (size - 1) * stride
        for size, stride in zip(array.shape, array.strides)
        if stride > 0
    )
    return data + neg_span, data + pos_span + array.itemsize


def _output_tensors(arrays, copy_storage, start):
    """Build Tensor views sharing one storage for a native allocation."""
    if len(arrays) == 1:
        array = arrays[0]
        if copy_storage or any(stride < 0 for stride in array.strides):
            array = np.array(array, copy=True)
        return [_numpy_to_torch(array)]

    bounds = [_array_bounds(array) for array in arrays]
    start = min(start, *(lo for lo, _ in bounds))
    end = max(start, *(hi for _, hi in bounds))
    byte_len = end - start
    if copy_storage:
        # Borrowed inputs and JIT globals must be isolated in writable storage.
        # Pad only inside the copied buffer so bytes before `start` are unread.
        alignment = math.lcm(*(array.itemsize for array in arrays))
        pad = start % alignment
        extra = alignment if byte_len == 0 else 0
        base = torch.empty(pad + byte_len + extra, dtype=torch.uint8)
        if byte_len:
            buffer = (ctypes.c_byte * byte_len).from_address(start)
            src = np.frombuffer(buffer, dtype=np.uint8)
            base[pad : pad + byte_len].copy_(torch.from_numpy(src))
        base_start = start - pad
    elif byte_len == 0:
        base = torch.empty(0, dtype=torch.uint8)
        base_start = start
    else:
        buffer = (ctypes.c_byte * byte_len).from_address(start)
        storage = np.frombuffer(buffer, dtype=np.uint8).view(_OwnedArray)
        storage.owner = tuple(arrays)
        base = torch.from_numpy(storage)
        base_start = start

    total_bytes = int(base.numel())
    results = []
    for array, (_, hi) in zip(arrays, bounds):
        itemsize = array.itemsize
        byte_offset = _raw_addr(array.ctypes.data) - base_start
        if (
            byte_offset < 0
            or byte_offset % itemsize != 0
            or any(
                stride < 0 or stride % itemsize != 0 for stride in array.strides
            )
        ):
            results.append(_numpy_to_torch(np.array(array, copy=True)))
            continue
        usable_bytes = (total_bytes // itemsize) * itemsize
        needed_end = hi - base_start
        if needed_end > usable_bytes:
            results.append(_numpy_to_torch(np.array(array, copy=True)))
            continue
        typed = base[:usable_bytes].view(_NP_TO_TORCH_DTYPE[array.dtype])
        elem_offset = byte_offset // itemsize
        if elem_offset > int(typed.numel()):
            results.append(_numpy_to_torch(np.array(array, copy=True)))
            continue
        results.append(
            typed.as_strided(
                array.shape,
                tuple(stride // itemsize for stride in array.strides),
                elem_offset,
            )
        )
    return results


class _TorchExecution:
    """Execute a Buddy graph with one reusable call frame per Python thread."""

    def __init__(self, engine, graph):
        self.engine = engine
        self.graph = graph
        self.readonly_inputs = getattr(graph, "_readonly_inputs", None)
        self._all_readonly = bool(
            self.readonly_inputs is not None and all(self.readonly_inputs)
        )
        self._readonly_arity = (
            len(self.readonly_inputs) if self._all_readonly else -1
        )
        self.function = engine.lookup(graph._func_name)
        self.local = threading.local()

    def __call__(self, *args):
        frame = getattr(self.local, "frame", None)
        if (
            self._all_readonly
            and frame is not None
            and not frame.active
            and frame.torch_signature is not None
            and len(args) == self._readonly_arity
        ):
            addresses = []
            matched = True
            for tensor, expected in zip(args, frame.torch_signature):
                if (
                    type(tensor) is not torch.Tensor
                    or tensor.device.type != "cpu"
                    or (tensor.dtype, tensor.shape, tensor.stride()) != expected
                    or tensor.is_conj()
                    or tensor.is_neg()
                ):
                    matched = False
                    break
                addresses.append(_raw_addr(tensor.data_ptr()))
            if matched:
                frame.active = True
                try:
                    for descriptor, aligned, address in zip(
                        frame.descriptors, frame.aligned_slots, addresses
                    ):
                        descriptor.allocated = address
                        aligned.value = address
                    self.function(frame.packed)
                    return self._convert_outputs(
                        frame, None, addresses, frame.all_borrowed
                    )
                finally:
                    frame.active = False

        readonly = self.readonly_inputs
        if readonly is not None and len(readonly) == len(args):
            prepared = [
                _prepare_tensor_input(tensor, readonly=is_readonly)
                for tensor, is_readonly in zip(args, readonly)
            ]
        else:
            prepared = [_prepare_tensor_input(tensor) for tensor in args]
        arrays = [item[0] for item in prepared]
        borrowed = [item[1] for item in prepared]

        signature = tuple(
            (array.dtype, array.shape, array.strides) for array in arrays
        )
        if frame is None or frame.active or frame.signature != signature:
            previous = frame
            torch_sig = (
                _fast_torch_signature(args)
                if self._all_readonly and len(args) == self._readonly_arity
                else None
            )
            frame = _CallFrame(
                self.graph, arrays, signature, torch_signature=torch_sig
            )
            # A nested invocation must not replace the outer thread's frame.
            if previous is None or not previous.active:
                self.local.frame = frame
        elif (
            frame.torch_signature is None
            and self._all_readonly
            and len(args) == self._readonly_arity
        ):
            frame.torch_signature = _fast_torch_signature(args)
        frame.active = True
        try:
            addresses = [_raw_addr(array.ctypes.data) for array in arrays]
            for descriptor, aligned, address in zip(
                frame.descriptors, frame.aligned_slots, addresses
            ):
                descriptor.allocated = address
                aligned.value = address
            self.function(frame.packed)
            return self._convert_outputs(frame, arrays, addresses, borrowed)
        finally:
            frame.active = False

    def _convert_outputs(self, frame, arrays, addresses, borrowed):
        outputs = []
        owned_inputs = (
            []
            if arrays is None
            else [
                (array, address)
                for array, address, is_borrowed in zip(
                    arrays, addresses, borrowed
                )
                if not is_borrowed
            ]
        )
        owned_addresses = {address for _, address in owned_inputs}
        for descriptor, pointer in zip(
            frame.output_descriptors, frame.output_pointers
        ):
            out = _descriptor_to_numpy(descriptor, pointer)
            if isinstance(out, np.ndarray):
                alloc_addr = _raw_addr(descriptor.allocated)
                owners = tuple(
                    array
                    for array, address in owned_inputs
                    if alloc_addr and alloc_addr == address
                )
                if owners:
                    out = out.view(_InputBackedArray)
                    out.inputs = owners
                else:
                    # Borrowed globals must keep their JIT engine alive too.
                    out = out.view(_OwnedArray)
                    out.owner = self.engine
            outputs.append(out)
        # Repeated from_numpy calls create distinct StorageImpl objects even
        # for the same allocation. Build one storage for shared native
        # outputs so Torch can observe aliasing, not just matching pointers.
        groups = {}
        for index, (out, descriptor) in enumerate(
            zip(outputs, frame.output_descriptors)
        ):
            if isinstance(out, np.ndarray):
                alloc_addr = _raw_addr(descriptor.allocated)
                if alloc_addr and alloc_addr in owned_addresses:
                    group_key = ("owned", alloc_addr)
                else:
                    base_addr = alloc_addr or _ptr_addr(descriptor.aligned)
                    group_key = (
                        ("null", index)
                        if base_addr == 0
                        else ("borrowed", base_addr)
                    )
                groups.setdefault(group_key, []).append(index)
            else:
                outputs[index] = torch.tensor(out)
        for indices in groups.values():
            arrays_out = [outputs[i] for i in indices]
            alloc_addr = _raw_addr(
                frame.output_descriptors[indices[0]].allocated
            )
            borrowed_source = (
                not alloc_addr or alloc_addr not in owned_addresses
            )
            start = (
                min(_array_bounds(array)[0] for array in arrays_out)
                if borrowed_source
                else alloc_addr
            )
            tensors = _output_tensors(arrays_out, borrowed_source, start)
            for index, array, result in zip(indices, arrays_out, tensors):
                outputs[index] = (
                    result.view(torch.bfloat16)
                    if array.dtype == np.uint16
                    else result
                )
        return outputs
