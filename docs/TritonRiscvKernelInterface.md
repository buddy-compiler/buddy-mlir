# Triton-RISCV Kernel Interface RFC

Status: Draft  
Tracker: [buddy-mlir #918](https://github.com/buddy-compiler/buddy-mlir/issues/918)  
Scope: interface design and one proof-of-concept; not broad kernel integration.

## 1. Summary

This RFC defines a small, reusable interface that lets Buddy-MLIR selectively
dispatch operations to precompiled Triton-RISCV kernels while preserving a
Buddy-generated fallback path.

A representative use case is the attention Softmax subgraph shared by Whisper
speech encoders and Qwen3-VL vision encoders on SpacemiT K3. The two models use
different input shapes and layouts, so the interface must answer three
questions before execution:

1. Does a compatible Triton-RISCV kernel exist?
2. Can Buddy pass tensors to it without violating layout, dtype or shape
   constraints?
3. If not, how does execution fall back to Buddy code with a clear reason?

This RFC intentionally reuses the existing Kernel Contract and RAX packaging
mechanisms. It does not introduce a new IR contract or a new build system.

## 2. Goals

- Define the integration boundary between Buddy-MLIR, Buddy Runtime, RAX
  packaging, Triton-RISCV and compiled kernel artifacts.
- Define a minimal kernel ABI for tensors, shape, stride, dtype, layout, scalar
  parameters, workspace and error status.
- Define kernel metadata sufficient for lookup and dispatch.
- Define runtime dispatch and fallback behaviour.
- Describe a proof-of-concept that invokes at least one Triton-RISCV kernel
  from a Buddy/RAX execution path.

## 3. Non-goals

- Redefining [Kernel Contract v1](KernelContract.md).
- Adding model-specific coupling between Buddy-MLIR and a Whisper or Qwen
  model.
- Compiling Triton kernels inside Buddy-MLIR.
- Supporting all operators, precisions and layouts in the first version.
- Changing the BOSCAME planning and emission pipeline.
- Committing to JIT execution in the first version.

## 4. Relationship to existing contracts

| Existing layer | Role in this RFC |
| --- | --- |
| [Kernel Contract v1](KernelContract.md) | Normative IR-level contract between triton-riscv and Buddy-MLIR. Unchanged. |
| [RAX Packaging and Loading](RAXPackagingAndLoadingAnalysis.md) | Carries kernel artifacts and metadata into the runtime. |
| [Runtime](Runtime.md) | Provides `InferenceRunner`, plugin loading and model execution context. |
| BOSCAME pipeline | Remains a separate target-specific lowering path for supported backends. |

Kernel Contract v1 describes what a kernel reads and writes. This RFC describes
how the compiled kernel artifact is discovered, loaded and invoked at runtime.

## 5. Integration boundary

| Component | Responsibility |
| --- | --- |
| Triton-RISCV compiler | Produces a standard bufferized kernel IR that conforms to Kernel Contract v1, then compiles it into a kernel artifact and emits metadata. |
| Buddy-MLIR compiler | Consumes verified kernel IR/contract facts, identifies dispatch candidates, emits a Buddy fallback path, and records a dispatch key in the RAX manifest. |
| RAX package | Stores the kernel artifact and its metadata as code objects/resources. Payload URIs may be embedded and extracted by the existing RAX loader. |
| Buddy Runtime | Resolves the dispatch key, loads the artifact, checks metadata against the actual tensor views, invokes the kernel, and falls back when needed. |
| Triton-RISCV kernel artifact | Exposes the C ABI defined in section 6. It owns no model state and performs no hidden allocation. |

The initial flow uses **AOT-compiled** kernels. JIT compilation may be added
later behind the same metadata and dispatch interface.

## 6. Kernel ABI v0

### 6.1 Tensor view

```c
#define BUDDY_TRITON_TENSOR_RANK_MAX 4

typedef enum {
  BUDDY_TRITON_DTYPE_F32 = 0,
  BUDDY_TRITON_DTYPE_F16 = 1,
  BUDDY_TRITON_DTYPE_BF16 = 2,
  BUDDY_TRITON_DTYPE_I32 = 3
} BuddyTritonDType;

typedef enum {
  BUDDY_TRITON_LAYOUT_ROW_MAJOR_CONTIGUOUS = 0,
  BUDDY_TRITON_LAYOUT_STRIDED = 1
} BuddyTritonLayout;

typedef struct {
  void *data;
  int32_t rank;
  int32_t dtype;
  int32_t layout;
  int64_t shape[BUDDY_TRITON_TENSOR_RANK_MAX];
  int64_t strides[BUDDY_TRITON_TENSOR_RANK_MAX];
} BuddyTritonTensorView;
```

### 6.2 Invocation record

```c
typedef struct {
  uint32_t abi_version;
  uint32_t num_inputs;
  uint32_t num_outputs;

  const BuddyTritonTensorView *inputs;
  BuddyTritonTensorView *outputs;

  const void *params;
  uint64_t params_size;

  void *workspace;
  uint64_t workspace_size;
} BuddyTritonInvocation;
```

### 6.3 Entry point

```c
extern "C" int32_t buddy_triton_invoke(const BuddyTritonInvocation *inv);
```

Return values:

| Code | Meaning |
| ---: | --- |
| `0` | Success. |
| `1` | Unsupported shape, rank, dtype or layout. |
| `2` | Workspace missing or insufficient. |
| `3` | Backend/runtime error. |
| `4` | Internal kernel error. |
| `< 0` | Reserved for future ABI extensions. |

ABI rules:

- The kernel must not throw C++ exceptions across the ABI boundary.
- The kernel must not create threads or call `dlopen` internally.
- The kernel must not take ownership of tensors or workspace.
- All persistent memory is owned by Buddy Runtime.
- The kernel must be reentrant; no mutable global state is allowed.
- `params` is an opaque byte buffer described by kernel metadata.

For v0, the driver passes only FP32 tensors with rank up to 4. Non-contiguous
views are either normalised by an explicit runtime policy or rejected with
return code `1`.

## 7. Kernel metadata

Metadata is stored beside the kernel artifact as a small JSON file. A sidecar
is preferred for v0 because it avoids an immediate RAX schema change.

```json
{
  "schema": "buddy.kernel_metadata.v0",
  "name": "softmax_f32_k3",
  "op": "softmax",
  "abi": "buddy_triton_v0",
  "entry": "buddy_triton_invoke",
  "artifact_uri": "file:softmax_f32_k3.so",
  "contract_version": 1,
  "dtype": ["f32"],
  "rank": [2, 4],
  "layout": ["row-major-contiguous"],
  "shape_constraints": {
    "last_dim_multiple_of": 16
  },
  "isa": ["riscv64"],
  "workspace_bytes": 0,
  "params": {
    "axis": "last"
  },
  "fallback": {
    "preferred": true
  }
}
```

Required fields: `schema`, `name`, `op`, `abi`, `entry`, `artifact_uri`,
`contract_version`, `dtype`, `rank`, `layout`.

Optional fields describe shape constraints, ISA requirements, workspace size,
scalar parameters and fallback preference. Unknown fields are ignored and
logged. Removing or redefining an existing field requires a new schema version.

## 8. Packaging

A kernel artifact is represented as an RAX code object. The v0 proposal uses
generic attributes and a metadata sidecar:

```mlir
rhal.codeobj @softmax_kernel {
  id = 1 : i32,
  kind = "triton_kernel",
  backend = "riscv64",
  uri = "file:softmax_f32_k3.so",
  metadata_uri = "file:softmax_f32_k3.json",
  entry = "buddy_triton_invoke"
}
```

A dispatch program can refer to the code object:

```mlir
rhal.func @attention_subgraph {
  inputs = ["q", "k", "v"],
  outputs = ["out"],
  dispatch = "softmax_kernel",
  args = ["scores", "out"]
}
```

If the RAX is built with `--embed-payload`, both the shared library and JSON
metadata are embedded and extracted by the existing loader.

## 9. Runtime dispatch

### 9.1 Lookup key

The runtime resolves a dispatch key from:

1. operation type (`softmax`, `matmul`, `rmsnorm`, ...);
2. tensor dtype and rank;
3. layout;
4. shape constraints;
5. target ISA feature set.

Metadata that does not match is not an error; it is a fallback reason.

### 9.2 Dispatch sequence

```text
Buddy/RAX execution
  -> dispatch key
  -> kernel registry lookup
  -> load artifact and symbol
  -> validate metadata against runtime tensor views
  -> prepare invocation record
  -> buddy_triton_invoke(...)
  -> success: continue
  -> unsupported/error: fallback to Buddy-generated code if policy allows
```

### 9.3 Fallback policy

Fallback is enabled by default for correctness-sensitive paths. A dispatch
failure must not corrupt user-visible output. The runtime records a fallback
reason with fields:

- `dispatch_key`
- `kernel_name`
- `reason` (`metadata_mismatch`, `symbol_missing`, `unsupported_shape`,
  `workspace_error`, `backend_error`)
- `fallback_target` (`buddy_generated`)
- `input_shape` and `dtype`

Strict mode may disable fallback after the kernel is loaded; it is intended for
debugging and benchmarking, not default execution.

## 10. Proof of concept

The first PoC should use **Softmax** because it is common to Whisper and
Qwen3-VL attention blocks and is small enough to validate quickly.

PoC scope:

1. Select one fixed-shape FP32 Softmax subgraph from a Buddy/RAX path.
2. Provide one AOT Triton-RISCV kernel artifact that implements it.
3. Emit metadata with rank, shape constraints and fallback enabled.
4. Dispatch to the kernel when constraints are satisfied.
5. Fall back to Buddy-generated code when constraints are not satisfied.
6. Compare kernel output with the Buddy fallback output.

Acceptance for the PoC:

- The kernel is invoked at least once from a Buddy/RAX path.
- Output is numerically acceptable under an explicitly stated tolerance.
- A negative test triggers fallback and still produces correct output.
- Dispatch reason is logged for both kernel and fallback paths.
- Documentation includes the reproduction command and expected log lines.

## 11. Evaluation

The PoC reports:

- dispatch overhead;
- layout conversion overhead, if any;
- operator latency for kernel and fallback paths;
- correctness result;
- number of successful dispatches and fallbacks.

No performance claim is accepted without a recorded baseline and an explicit
environment description.

## 12. Testing plan

The RFC PR itself is documentation-only.

Follow-up implementation PRs should add:

- metadata schema validation tests;
- runtime lookup tests for matching and non-matching metadata;
- a negative fallback test;
- a PoC correctness test;
- a structured log/result test.

## 13. Rollout

1. Merge this RFC after maintainer review.
2. Land metadata parser and registry support behind an opt-in flag.
3. Land the Softmax PoC.
4. Evaluate dispatch overhead and fallback behaviour.
5. Only then discuss broader operators or JIT support.

## 14. Open questions

- Should kernel metadata remain a JSON sidecar, or become a first-class RAX
  field?
- Which shape constraints are allowed in v0 beyond fixed shape and
  `last_dim_multiple_of`?
- Should the default fallback policy differ between correctness tests and
  performance benchmarks?
- Should the runtime maintain a persistent kernel cache across model sessions?

## 15. References

- [Kernel Contract v1](KernelContract.md)
- [RAX Packaging and Loading](RAXPackagingAndLoadingAnalysis.md)
- [Runtime](Runtime.md)
- [Issue #918](https://github.com/buddy-compiler/buddy-mlir/issues/918)
