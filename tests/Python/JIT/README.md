# Torch JIT runtime tests

Run these scripts with the same Python environment and Buddy/LLVM runtime
libraries used by the Python lit suite:

```sh
python tests/Python/JIT/test_execution.py
python tests/Python/JIT/runtime_ownership.py
```

The runtime tests cover reusable thread-local call frames, zero-copy borrowing
for read-only contiguous CPU inputs, isolated copies for mutated or aliased
inputs, BF16 bit preservation, lazy conjugate/negative input flags, empty
`NULL`-aligned multi-output descriptors, shared output storage across dtypes
(including unaligned byte offsets), and allocation lifetime. Ownership checks
include conversion failures, NumPy/DLPack consumers, exclusion of borrowed
input allocations, and direct native `libc` allocation bypass when returned
MemRef buffers are proven to originate from heap allocations or entry inputs
with no unknown pointer-bearing external calls.
