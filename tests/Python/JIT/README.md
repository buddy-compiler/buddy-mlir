# Torch JIT runtime tests

Run these scripts with the same Python environment and Buddy/LLVM runtime
libraries used by the Python lit suite:

```sh
python tests/Python/JIT/test_execution.py
python tests/Python/JIT/runtime_ownership.py
python tests/Python/JIT/strided_semantics.py
python tests/Python/JIT/tensor_contract.py
python tests/Python/JIT/fusion.py
python tests/Python/JIT/matmul_configuration.py
```

The runtime tests cover reusable thread-local call frames, zero-copy borrowing
for read-only contiguous CPU inputs, isolated copies for mutated or aliased
inputs, BF16 bit preservation, lazy conjugate/negative input flags, shared
output storage across dtypes and allocation lifetime. Ownership checks include
conversion failures, NumPy/DLPack consumers and exclusion of borrowed input
allocations. The integration tests exercise strided indexing, mutation
propagation, output layouts, writable constants, gradients, boxed AOTAutograd
dispatch and concrete shape specialization through `torch.compile`. They also
check absolute storage offsets, expanded output strides, default split
dimensions, dtype-view mutation propagation, empty sums, complex addition with
broadcasting and complex alpha, contraction-preserving elementwise fusion, and
2D/batched 3D matmul lowering (including target-aware RVV scalable defaults,
transposed-RHS contraction fusion, L1-packed 2D-parallel microkernels, and
`make_default_torch_backend`).

Symbolic inputs use an LRU cache of at most 32 concrete Buddy compilations,
omitting unaliased input storage offsets when the graph does not use
`as_strided`. Output allocation tracking uses direct native `libc` allocations
when a module has no global tensor constants or pointer-bearing external calls,
falling back to callback-tracked standard allocators otherwise; external/custom
allocator ownership is not inferred.

Strided gathers require a dense represented input storage; reaching outside a
sliced input's represented storage remains unsupported. Dtype-view lowering
supports equal-width integer/float reinterpretation and complex/component views.
Other width-changing reinterpretations and general complex operator coverage
remain outside these tests. AOT output alias metadata restores shared storage
rebased to the group's aligned minimum byte offset when value-only tensor
lowering creates separate output allocations.
