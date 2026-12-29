# SPDX-License-Identifier: Apache-2.0

import ctypes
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


def _can_use_direct_native_alloc(module_op, graph) -> bool:
    """Return True when every non-input output pointer must come from libc."""
    from buddy_mlir import ir

    if getattr(graph, "_enabled_external_groups", ()):
        return False

    safe = True

    def visit(op):
        nonlocal safe
        if not safe:
            return
        if op.name == "llvm.mlir.global":
            safe = False
            return
        if op.name == "llvm.func" and "sym_name" in op.attributes:
            is_external = not op.regions or not len(op.regions[0].blocks)
            if is_external:
                name = ir.StringAttr(op.attributes["sym_name"]).value
                if name in (
                    "malloc",
                    "aligned_alloc",
                    "free",
                    "memrefCopy",
                ) or name.startswith(("__kmpc_", "omp_", "llvm.")):
                    return
                fn_ty = (
                    str(op.attributes["function_type"])
                    if "function_type" in op.attributes
                    else ""
                )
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

    When a lowered module contains no global tensor constants and no unknown
    pointer-bearing external calls, every non-input output buffer originates
    from libc `malloc` / `aligned_alloc`, allowing intermediate and output
    allocations to execute natively in C without `ctypes.CFUNCTYPE` callbacks.
    Otherwise, standard allocator calls are redirected to tracked callbacks.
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
    used = set()

    def visit(operation):
        if operation.name == "llvm.func" and "sym_name" in operation.attributes:
            name = ir.StringAttr(operation.attributes["sym_name"]).value
            if name in names:
                operation.attributes["sym_name"] = ir.StringAttr.get(
                    names[name]
                )
                used.add(name)
        if operation.name == "llvm.call" and "callee" in operation.attributes:
            name = ir.FlatSymbolRefAttr(operation.attributes["callee"]).value
            if name in names:
                operation.attributes["callee"] = ir.FlatSymbolRefAttr.get(
                    names[name]
                )
        for region in operation.regions:
            for block in region.blocks:
                for child in block.operations:
                    visit(child.operation)

    with graph._ctx:
        visit(graph._imported_module.operation)
    graph._runtime_allocators = used
    graph._direct_native_alloc = False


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
        self.libc = ctypes.CDLL(None)
        self.libc.malloc.argtypes = [ctypes.c_size_t]
        self.libc.malloc.restype = ctypes.c_void_p
        self.libc.free.argtypes = [ctypes.c_void_p]
        self.libc.free.restype = None
        self.callbacks = []

        def allocate(size):
            address = self.libc.malloc(size)
            if address:
                with self.lock:
                    self.live.add(address)
            return address

        def aligned_allocate(alignment, size):
            address = self.libc.aligned_alloc(alignment, size)
            if address:
                with self.lock:
                    self.live.add(address)
            return address

        def release(address):
            with self.lock:
                self.live.discard(address)
            self.libc.free(address)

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
        with self.lock:
            if address not in self.live:
                return None
            self.live.remove(address)
        return _NativeAllocation(address, self.libc.free, engine)


class _InputBackedArray(np.ndarray):
    """Keep copied inputs alive when a result aliases their storage."""

    inputs: tuple[np.ndarray, ...]


def _inspect_single_output_meta(output_descriptors):
    if len(output_descriptors) != 1:
        return None, None
    out_desc = output_descriptors[0]
    desc_cls = type(out_desc)
    fields = dict(getattr(desc_cls, "_fields_", ()))
    if (
        "aligned" not in fields
        or "offset" not in fields
        or "sizes" not in fields
        or "strides" not in fields
    ):
        return None, None
    aligned_type = fields["aligned"]
    c_elem = getattr(aligned_type, "_type_", None)
    if c_elem not in _CTYPE_TO_ARRAY_META:
        return None, None
    rank = getattr(fields["sizes"], "_length_", 0)
    if rank < 1:
        return None, None
    np_dtype, is_bf16 = _CTYPE_TO_ARRAY_META[c_elem]
    aligned_slot = ctypes.c_void_p.from_buffer(
        out_desc, desc_cls.aligned.offset
    )
    meta = (rank, c_elem, ctypes.sizeof(c_elem), np_dtype, is_bf16)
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
        tensor = tensor.resolve_conj().resolve_neg()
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


def _array_end(array):
    """Return the byte address just past a nonnegative-stride array."""
    if not array.size:
        return array.ctypes.data
    span = sum(
        (size - 1) * stride for size, stride in zip(array.shape, array.strides)
    )
    return array.ctypes.data + span + array.itemsize


def _output_tensors(arrays, copy_storage, start):
    """Build Tensor views sharing one storage for a native allocation."""
    if len(arrays) == 1:
        array = arrays[0].copy() if copy_storage else arrays[0]
        return [torch.from_numpy(array)]

    start = min(start, *(array.ctypes.data for array in arrays))
    end = max(_array_end(array) for array in arrays)
    buffer = (ctypes.c_byte * (end - start)).from_address(start)
    storage = np.frombuffer(buffer, dtype=np.uint8).view(_OwnedArray)
    storage.owner = tuple(arrays)
    base = torch.from_numpy(storage)
    if copy_storage:
        # JIT globals may be read-only and must not be mutated by callers.
        base = base.clone()
    return [
        base[: (end - start) // array.itemsize * array.itemsize]
        .view(torch.from_numpy(np.empty(0, dtype=array.dtype)).dtype)
        .as_strided(
            array.shape,
            tuple(stride // array.itemsize for stride in array.strides),
            (array.ctypes.data - start) // array.itemsize,
        )
        for array in arrays
    ]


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
            self._libc = ctypes.CDLL(None)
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
                addresses.append(tensor.data_ptr())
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
                            frame, addresses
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
        frame.active = True
        try:
            addresses = [array.ctypes.data for array in arrays]
            for descriptor, aligned, address in zip(
                frame.descriptors, frame.aligned_slots, addresses
            ):
                descriptor.allocated = address
                aligned.value = address
            self.function(frame.packed)
            if (
                self.direct_native_alloc
                and frame.single_out_meta is not None
                and all(borrowed)
            ):
                return self._convert_fast_single_output(frame, addresses)
            return self._convert_outputs(frame, arrays, addresses, borrowed)
        finally:
            frame.active = False

    def _convert_fast_single_output(self, frame, addresses):
        out_desc = frame.out0_desc
        alloc_addr = out_desc.allocated
        if not alloc_addr or alloc_addr in addresses:
            return self._convert_outputs(
                frame, None, addresses, frame.all_borrowed
            )
        rank, c_elem, elem_size, np_dtype, is_bf16 = frame.single_out_meta
        sizes = out_desc.sizes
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
            return self._convert_outputs(
                frame, None, addresses, frame.all_borrowed
            )
        owner = _NativeAllocation(alloc_addr, self._libc.free, self.engine)
        data_addr = frame.out0_aligned.value + out_desc.offset * elem_size
        buf = (c_elem * numel).from_address(data_addr)
        arr = (
            np.frombuffer(buf, dtype=np_dtype).reshape(shape).view(_OwnedArray)
        )
        arr.owner = owner
        tensor = torch.from_numpy(arr)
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
                address = descriptor.allocated
                if (
                    address not in addresses
                    and address not in owners_by_address
                ):
                    owners_by_address[address] = self.allocators.adopt(
                        address, self.engine
                    )
        elif self.direct_native_alloc:
            for descriptor in frame.output_descriptors:
                address = descriptor.allocated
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
            out = rt.ranked_memref_to_numpy(pointer)
            if isinstance(out, np.ndarray):
                owners = tuple(
                    array
                    for array, address in owned_inputs
                    if descriptor.allocated == address
                )
                if owners:
                    out = out.view(_InputBackedArray)
                    out.inputs = owners
                elif owners_by_address.get(descriptor.allocated) is not None:
                    out = out.view(_OwnedArray)
                    out.owner = owners_by_address[descriptor.allocated]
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
                address = descriptor.allocated
                if (
                    address not in owned_addresses
                    and owners_by_address.get(address) is None
                ):
                    address = ctypes.cast(
                        descriptor.aligned, ctypes.c_void_p
                    ).value
                groups.setdefault(address, []).append(index)
            else:
                outputs[index] = torch.tensor(out)
        for indices in groups.values():
            arrays_out = [outputs[i] for i in indices]
            address = frame.output_descriptors[indices[0]].allocated
            borrowed_source = (
                address not in owned_addresses
                and owners_by_address.get(address) is None
            )
            start = min(
                ctypes.cast(
                    frame.output_descriptors[i].aligned, ctypes.c_void_p
                ).value
                for i in indices
            )
            tensors = _output_tensors(arrays_out, borrowed_source, start)
            for index, array, result in zip(indices, arrays_out, tensors):
                outputs[index] = (
                    result.view(torch.bfloat16)
                    if array.dtype == np.uint16
                    else result
                )
        return outputs
