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
# Reusable call frames, input borrowing, and output ownership for Torch JIT.
#
# ===---------------------------------------------------------------------------

import contextlib
import ctypes
import math
import os
import threading

import numpy as np
import torch
from buddy_mlir import runtime as rt

_CTYPE_TO_ARRAY_META = {
    ctypes.c_float: (np.float32, False),
    ctypes.c_double: (np.float64, False),
    ctypes.c_int64: (np.int64, False),
    ctypes.c_int32: (np.int32, False),
    ctypes.c_int16: (np.int16, False),
    ctypes.c_int8: (np.int8, False),
    ctypes.c_uint8: (np.uint8, False),
    ctypes.c_uint16: (np.uint16, True),
    ctypes.c_bool: (np.bool_, False),
}
for _rt_attr, _np_dt in (
    ("F16", np.float16),
    ("C64", np.complex64),
    ("C128", np.complex128),
):
    _c_struct = getattr(rt, _rt_attr, None)
    if _c_struct is not None:
        _CTYPE_TO_ARRAY_META[_c_struct] = (_np_dt, False)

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


def _load_c_runtime():
    """Return the C runtime library exposing malloc, aligned_alloc, and free."""
    if os.name == "nt":
        for name in ("ucrtbase", "msvcrt"):
            with contextlib.suppress(OSError):
                return getattr(ctypes.cdll, name)
    return ctypes.CDLL(None)


def _can_use_direct_native_alloc(module_op, graph) -> bool:
    """Return True when every non-input output pointer must come from libc."""
    from buddy_mlir import ir

    if getattr(graph, "_enable_external_calls", False) or getattr(
        graph, "_enabled_external_groups", ()
    ):
        return False

    non_global_outputs = getattr(graph, "_non_global_outputs", None) is True
    safe = True

    def visit(op):
        nonlocal safe
        if not safe:
            return
        if op.name == "llvm.mlir.global" and not non_global_outputs:
            safe = False
            return
        if (
            op.name in ("llvm.call", "llvm.invoke")
            and "callee" not in op.attributes
        ):
            safe = False
            return
        if op.name == "llvm.func":
            is_external = not op.regions or not len(op.regions[0].blocks)
            if is_external:
                if (
                    "sym_name" not in op.attributes
                    or "function_type" not in op.attributes
                ):
                    safe = False
                    return
                name = ir.StringAttr(op.attributes["sym_name"]).value
                fn_attr = op.attributes["function_type"]
                fn_ty = (
                    str(ir.TypeAttr(fn_attr).value)
                    if isinstance(fn_attr, ir.TypeAttr)
                    else str(fn_attr)
                )
                if name in (
                    "malloc",
                    "aligned_alloc",
                    "free",
                    "memrefCopy",
                ) or name.startswith(("__kmpc_", "omp_")):
                    return
                if name.startswith("llvm.intr."):
                    if (
                        fn_ty.startswith("!llvm.func<void")
                        or "ptr" not in fn_ty
                        or (
                            non_global_outputs and name == "llvm.intr.stacksave"
                        )
                    ):
                        return
                    safe = False
                    return
                if "ptr" in fn_ty:
                    safe = False
                    return
        for region in op.regions:
            for block in region.blocks:
                for child in block.operations:
                    visit(child.operation)
                    if not safe:
                        return

    visit(module_op)
    return safe


def prepare_runtime_allocators(graph):
    """Configure native or callback-tracked allocators for JIT execution.

    When every MemRef output of the compiled entry function originates from
    standard heap allocations or input buffers and the lowered module has no
    unknown pointer-bearing external calls, leave `malloc`, `aligned_alloc`,
    and `free` as direct native C runtime calls. Otherwise, redirect standard
    allocator calls and symbol references to tracked runtime callbacks.
    """
    from buddy_mlir import ir

    with graph._ctx:
        module_op = graph._imported_module.operation
        if _can_use_direct_native_alloc(module_op, graph):
            graph._runtime_allocators = set()
            graph._direct_native_alloc = True
            return

    names = {
        name: "_mlir_ciface_buddy_" + name
        for name in ("malloc", "aligned_alloc", "free")
    }
    reverse_names = {target: source for source, target in names.items()}
    used = set()

    def visit(operation):
        if operation.name == "llvm.func" and "sym_name" in operation.attributes:
            name = ir.StringAttr(operation.attributes["sym_name"]).value
            if name in names:
                operation.attributes["sym_name"] = ir.StringAttr.get(
                    names[name]
                )
                used.add(name)
            elif name in reverse_names:
                used.add(reverse_names[name])
        elif (
            operation.name in ("llvm.call", "llvm.invoke")
            and "callee" in operation.attributes
        ):
            name = ir.FlatSymbolRefAttr(operation.attributes["callee"]).value
            if name in names:
                operation.attributes["callee"] = ir.FlatSymbolRefAttr.get(
                    names[name]
                )
                used.add(name)
            elif name in reverse_names:
                used.add(reverse_names[name])
        elif (
            operation.name == "llvm.mlir.addressof"
            and "global_name" in operation.attributes
        ):
            attr = operation.attributes["global_name"]
            name = (
                ir.FlatSymbolRefAttr(attr).value
                if isinstance(attr, ir.FlatSymbolRefAttr)
                else ir.StringAttr(attr).value
            )
            if name in names:
                operation.attributes["global_name"] = ir.FlatSymbolRefAttr.get(
                    names[name]
                )
                used.add(name)
            elif name in reverse_names:
                used.add(reverse_names[name])
        for region in operation.regions:
            for block in region.blocks:
                for child in block.operations:
                    visit(child.operation)

    with graph._ctx:
        visit(graph._imported_module.operation)
    graph._runtime_allocators = used
    graph._direct_native_alloc = False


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


class _NativeAllocation:
    def __init__(self, address, free, engine):
        self.address, self.free, self.engine = address, free, engine

    def __del__(self):
        if self.address:
            self.free(self.address)
            self.address = None


class _OwnedArray(np.ndarray):
    """Retain an allocation owner through NumPy views and Torch storage."""

    def __array_finalize__(self, parent):
        self.owner = getattr(parent, "owner", None)


class _RuntimeAllocators:
    def __init__(self, engine, names):
        self.live = set()
        self.lock = threading.Lock()
        self.libc = _load_c_runtime()
        self.libc.malloc.argtypes = [ctypes.c_size_t]
        self.libc.malloc.restype = ctypes.c_void_p
        self.libc.free.argtypes = [ctypes.c_void_p]
        self.libc.free.restype = None
        self.callbacks = []

        def allocate(size):
            address = _raw_addr(self.libc.malloc(size))
            if address:
                with self.lock:
                    self.live.add(address)
            return address

        def aligned_allocate(alignment, size):
            address = _raw_addr(self.libc.aligned_alloc(alignment, size))
            if address:
                with self.lock:
                    self.live.add(address)
            return address

        def release(address):
            norm = _raw_addr(address)
            with self.lock:
                self.live.discard(norm)
            self.libc.free(norm)

        functions = {
            "malloc": (
                ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_size_t),
                allocate,
            ),
            "free": (ctypes.CFUNCTYPE(None, ctypes.c_void_p), release),
        }
        if "aligned_alloc" in names:
            self.libc.aligned_alloc.argtypes = [
                ctypes.c_size_t,
                ctypes.c_size_t,
            ]
            self.libc.aligned_alloc.restype = ctypes.c_void_p
            functions["aligned_alloc"] = (
                ctypes.CFUNCTYPE(
                    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t
                ),
                aligned_allocate,
            )
        for name in names:
            prototype, function = functions[name]
            callback = prototype(function)
            self.callbacks.append(callback)
            engine.register_runtime("buddy_" + name, callback)

    def adopt(self, address, engine):
        norm = _raw_addr(address)
        with self.lock:
            if norm not in self.live:
                return None
            self.live.remove(norm)
        return _NativeAllocation(norm, self.libc.free, engine)


class _InputBackedArray(np.ndarray):
    """Keep copied inputs alive when a result aliases their storage."""

    inputs: tuple[np.ndarray, ...]

    def __array_finalize__(self, parent):
        self.inputs = getattr(parent, "inputs", ())


def _inspect_single_output_meta(output_descriptors):
    if len(output_descriptors) != 1:
        return None, None
    out_desc = output_descriptors[0]
    desc_cls = type(out_desc)
    fields = dict(getattr(desc_cls, "_fields_", ()))
    if "aligned" not in fields or "offset" not in fields:
        return None, None
    aligned_type = fields["aligned"]
    c_elem = getattr(aligned_type, "_type_", None)
    if c_elem not in _CTYPE_TO_ARRAY_META:
        return None, None
    size_field = (
        "shape"
        if "shape" in fields
        else ("sizes" if "sizes" in fields else None)
    )
    if size_field is None:
        if "strides" in fields:
            return None, None
        rank = 0
    else:
        if "strides" not in fields:
            return None, None
        rank = getattr(fields[size_field], "_length_", -1)
        if rank < 0:
            return None, None
    np_dtype, is_bf16 = _CTYPE_TO_ARRAY_META[c_elem]
    aligned_slot = ctypes.c_void_p.from_buffer(
        out_desc, desc_cls.aligned.offset
    )
    meta = (
        rank,
        size_field,
        c_elem,
        ctypes.sizeof(c_elem),
        np_dtype,
        is_bf16,
    )
    return meta, aligned_slot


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
        self.single_out_meta, self.out0_aligned = _inspect_single_output_meta(
            self.output_descriptors
        )
        self.out0_desc = (
            self.output_descriptors[0] if self.output_descriptors else None
        )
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
        names = getattr(graph, "_runtime_allocators", ())
        self.allocators = _RuntimeAllocators(engine, names) if names else None
        self.direct_native_alloc = bool(
            self.allocators is None
            and getattr(graph, "_direct_native_alloc", False)
        )
        if self.direct_native_alloc:
            self._libc = _load_c_runtime()
            self._libc.free.argtypes = [ctypes.c_void_p]
            self._libc.free.restype = None
        else:
            self._libc = None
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
                    if (
                        self.direct_native_alloc
                        and frame.single_out_meta is not None
                    ):
                        return self._convert_fast_single_output(
                            frame, None, addresses, frame.all_borrowed
                        )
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
            if self.direct_native_alloc and frame.single_out_meta is not None:
                return self._convert_fast_single_output(
                    frame, arrays, addresses, borrowed
                )
            return self._convert_outputs(frame, arrays, addresses, borrowed)
        finally:
            frame.active = False

    def _convert_fast_single_output(self, frame, arrays, addresses, borrowed):
        out_desc = frame.out0_desc
        alloc_addr = _raw_addr(out_desc.allocated)
        aligned_addr = _raw_addr(frame.out0_aligned.value)
        if not alloc_addr or not aligned_addr or alloc_addr in addresses:
            return self._convert_outputs(frame, arrays, addresses, borrowed)
        owner = _NativeAllocation(alloc_addr, self._libc.free, self.engine)
        rank, size_field, c_elem, elem_size, np_dtype, is_bf16 = (
            frame.single_out_meta
        )
        if rank == 0:
            shape = ()
            numel = 1
        else:
            sizes = getattr(out_desc, size_field)
            strides = out_desc.strides
            shape = tuple(sizes[i] for i in range(rank))
            stride_tup = tuple(strides[i] for i in range(rank))
            numel = 1
            expected_s = [1] * rank
            for idx in range(rank - 1, -1, -1):
                dim = shape[idx]
                if dim <= 0:
                    numel = 0
                    break
                expected_s[idx] = numel
                numel *= dim
            if numel == 0 or stride_tup != tuple(expected_s):
                owner.address = None
                return self._convert_outputs(frame, arrays, addresses, borrowed)
        data_addr = (aligned_addr + out_desc.offset * elem_size) & _PTR_MASK
        if not data_addr:
            owner.address = None
            return self._convert_outputs(frame, arrays, addresses, borrowed)
        buf = (c_elem * numel).from_address(data_addr)
        arr = (
            np.frombuffer(buf, dtype=np_dtype).reshape(shape).view(_OwnedArray)
        )
        arr.owner = owner
        tensor = _numpy_to_torch(arr)
        if is_bf16:
            tensor = tensor.view(torch.bfloat16)
        return [tensor]

    def _convert_outputs(self, frame, arrays, addresses, borrowed):
        outputs = []
        owners_by_address = {}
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
        if self.allocators is not None:
            # Adopt all returned allocations before any conversion can fail.
            for descriptor in frame.output_descriptors:
                address = _raw_addr(descriptor.allocated)
                if (
                    address
                    and address not in addresses
                    and address not in owners_by_address
                ):
                    owners_by_address[address] = self.allocators.adopt(
                        address, self.engine
                    )
        elif self.direct_native_alloc:
            for descriptor in frame.output_descriptors:
                address = _raw_addr(descriptor.allocated)
                if (
                    address
                    and address not in addresses
                    and address not in owners_by_address
                ):
                    owners_by_address[address] = _NativeAllocation(
                        address, self._libc.free, self.engine
                    )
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
                elif (
                    alloc_addr and owners_by_address.get(alloc_addr) is not None
                ):
                    out = out.view(_OwnedArray)
                    out.owner = owners_by_address[alloc_addr]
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
                if alloc_addr and (
                    alloc_addr in owned_addresses
                    or owners_by_address.get(alloc_addr) is not None
                ):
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
            borrowed_source = not alloc_addr or (
                alloc_addr not in owned_addresses
                and owners_by_address.get(alloc_addr) is None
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
