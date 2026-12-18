# Runtime

Buddy Runtime is the inference runtime layer of buddy-mlir. It wraps MLIR compilation outputs into dynamically loadable models and runs them through the generic `buddy-cli` tool.

## End-to-end pipeline

```
tools/buddy-codegen/import_model.py  (+ models/deepseek_r1/specs/<variant>.json)
        │
        ▼  Stage 1: Python → MLIR + weights (optional; skip with DEEPSEEKR1_MLIR_DIR)
forward_prefill*.mlir  subgraph0_prefill*.mlir
forward_decode*.mlir   subgraph0_decode*.mlir   arg0*.data
        │
        ▼  Stage 2: MLIR → .o (compile_pipeline.py: buddy-opt / mlir-opt / llc)
forward_prefill.o  subgraph_prefill.o
forward_decode.o   subgraph_decode.o
        │
        ▼  Stage 3: Link → .so
deepseek_r1_model.so
        │
        ▼  Stage 4: gen_manifest → rax-pack → .rax + auto-copy vocab.txt
deepseek_r1.rax ──────► buddy-cli --model deepseek_r1.rax --prompt "..."
deepseek_r1_runner.so    (runtime: dlopen runner plugin + model kernels)
vocab.txt
```

CMake drives this via `models/deepseek_r1/CMakeLists.txt` → `buddy_add_model` (`tools/buddy-codegen/cmake/buddy_model.cmake`).
After `ninja deepseek_r1_rax`, `build/models/deepseek_r1/` contains artifacts for inference except large weight files (not shipped in the source tree).

One-command configure + build from repo root:

```bash
python3 tools/buddy-codegen/build_model.py --spec models/deepseek_r1/specs/f32.json
```

---

## Architecture

### Layered design

```
┌───────────────────────────────────────────────────────────┐
│  buddy-cli  (tools/buddy-cli/)                            │  ← Generic host: loads runner_library from .rax
├───────────────────────────────────────────────────────────┤
│  InferenceRunner  (runtime/include/buddy/runtime/core/)   │  ← Abstract interface exported by runner plugins
├───────────────────────────────────────────────────────────┤
│  deepseek_r1_runner.so                                    │  ← dlopen; exports buddy_create_inference_runner_v1
│  DeepSeekR1Runner (models/deepseek_r1/)                   │  ← Full loop: tokenize → prefill → decode
│  ModelSession     (generated under build/.../generated/)  │  ← dlopen + KV cache (56 layers) + prefill/decode
├───────────────────────────────────────────────────────────┤
│  deepseek_r1_model.so                                     │  ← dlopen at runtime; buddy-cli has zero compile-time link to model
│  (_mlir_ciface_forward_prefill/decode)                    │
└───────────────────────────────────────────────────────────┘
```

**C++ namespaces**: Shared runtime APIs (`InferenceRunner`, `ModelManifest`, `BufferPool`, `ModelSession`, etc.) live in the nested namespace **`buddy::runtime`**, alongside the compiler frontend `buddy::` and the RHAL dialect `buddy::rhal`. Build targets: core runtime **`buddy_runtime_core`**; DeepSeek model library **`buddy_models_deepseek_r1`** and runner plugin **`deepseek_r1_runner.so`** when **`-DBUDDY_BUILD_DEEPSEEK_R1_MODEL=ON`** (from `buddy_add_model(NAME deepseek_r1 …)` — CMake identifiers only).

`buddy-cli` reads the `runner_library` field from `.rax`, `dlopen`s that plugin, and creates the model runner through the stable C ABI:

```cpp
extern "C" buddy::runtime::InferenceRunner *
buddy_create_inference_runner_v1();

extern "C" void
buddy_destroy_inference_runner_v1(buddy::runtime::InferenceRunner *);
```

To add a model, implement an `InferenceRunner` subclass under
`models/<new_model>/`, build a runner plugin that exports this ABI, and emit
`runner_library = "file:<new_model>_runner.so"` in the RHAL manifest.

### Dynamic loading path

```
buddy-cli --model deepseek_r1.rax
  │
  ├─ ModelManifest::loadFromRax()       Read FlatBuffer → runner / model plugin / weights
  ├─ dlopen(deepseek_r1_runner.so)
  ├─ dlsym("buddy_create_inference_runner_v1")
  └─ runner->run(cfg)
       ├─ ModelSession::createFromRax()
       │    ├─ allocateKVCache()        56 × KV tensors (owned by session)
       │    └─ dlopen(soPath)
       │         ├─ dlsym("_mlir_ciface_forward_prefill")
       │         └─ dlsym("_mlir_ciface_forward_decode")
       ├─ loadWeights(...)
       ├─ tokenize(prompt)
       ├─ session->prefill(...)   → first token
       └─ session->decode(...) × N   → following tokens (loop)
```

The `buddy-cli` binary carries no model symbols (`nm buddy-cli | grep ciface` is empty).

### KV cache shape

Each KV buffer has shape `tensor<1 × 2 × 1024 × 128 × f32>` (typical fp32 variant):

| Dimension | Value | Meaning | Generated C++ macro |
|-----------|-------|---------|---------------------|
| batch | 1 | Single-sequence inference | — |
| num_kv_heads | 2 | GQA KV head count | `BUDDY_DSR1_HEAD_NUM` |
| max_seq_len | 1024 | Context window | `BUDDY_DSR1_MAX_TOKEN_LEN` |
| head_dim | 128 | Per-head dimension | `BUDDY_DSR1_HIDDEN_SIZE` |

56 buffers = 28 Transformer decoder layers × 2 (K and V stored separately).
Total KV cache memory: `56 × 2 × 1024 × 128 × 4 bytes = 56 MB`.

### Five buffer roles

| Role | Resource | Lifetime | Ownership |
|------|----------|----------|-----------|
| `Constant` | Model weights `arg0.data` (or multiple blobs) | Module | Loaded on host; borrowed by session |
| `Input` | Prompt tokens / decode token | Call | Host |
| `Output` | Logits | Call | Inside session |
| `State` | kv0..kv55 (56-layer KV cache) | Session | **Runtime (session owns)** |
| `Workspace` | Temp buffers from compiler | Runtime-internal | Runtime |

---

## RAX tools

For the complete format and loading reference, including embedded payload
layout, URI rewriting, extraction caching, and the `buddy-cli` and
`buddy-server` loading paths, see
[RAX Packaging and Runtime Loading](RAXPackagingAndLoadingAnalysis.md).

### rax-pack

Packs RHAL MLIR dialect (`.mlir`) into a binary `.rax`:

The DeepSeek R1 RHAL manifest is **generated** (not checked in): CMake runs
`tools/buddy-codegen/gen_manifest.py` from the generated `config.json` (from your
variant spec under `models/deepseek_r1/specs/`). The MLIR file is written under
`build/models/deepseek_r1/generated/deepseek_r1.mlir` before `rax-pack`.

```bash
build/bin/rax-pack build/models/deepseek_r1/generated/deepseek_r1.mlir -o deepseek_r1.rax
```

The `.mlir` uses standard MLIR syntax with `rhal` dialect ops (shape example for fp32):

```mlir
rhal.module @deepseek_r1 attributes {
    version = "0.1.0",
    model_name = "deepseek_r1_f32",
    vocab_uri = "file:vocab.txt"} {
  rhal.constant @params {id = 1 : i32, storage = "external",
                           type = tensor<1777088064xf32>,
                           uri = "file:arg0.data"}
  rhal.codeobj @model_kernels {id = 1 : i32, kind = "host_shared_lib",
                                backend = "cpu", uri = "file:deepseek_r1_model.so"}
  rhal.buffer @prefill_tokens {space = "host", type = tensor<1x1024xi64>}
  // ...
  rhal.func @forward_prefill {
    inputs   = ["prefill_tokens"],
    outputs  = ["logits_prefill"],
    dispatch = "model_kernels",
    args     = ["prefill_tokens", "kv0", ..., "kv55", "logits_prefill"]}
}
```

### rax-inspect

```bash
build/bin/rax-inspect <file.rax>
```

---

## Shared generation API

`buddy_runtime_llm` provides `runServingGeneration` through
`buddy/runtime/llm/ServingGeneration.h`. Callers supply either an `LLMSession`
with host sampling or a `ServingTokenSource` whose callbacks perform execution
and token selection. A `ServingTextCodec` supplies complete prompt encoding,
raw token bytes, the context length, and an optional decodable vocabulary prefix.
Encoding must preserve the prompt; adapters apply templates and merge model
stop IDs into `SamplingParams::stopTokenIds` before calling the controller.
Token sources must reject sampling options they cannot implement.

`SamplingParams::maxNewTokens` limits newly selected tokens, including the first
prediction and EOS/stop tokens. Zero performs prefill without selecting a token;
`-1` uses the remaining context. Oversized prompts are rejected without
truncation or context shifting. Usage counts the full prompt and every selected
token, including stop tokens whose bytes are omitted from the returned content.
String stops match raw bytes across token boundaries before UTF-8 decoding;
incomplete trailing text is repaired when output is finished.

`seedPolicy` selects random sampling or an explicit `fixedSeed`, including zero.
It is independent of the legacy `SamplerConfig::seed` convention; `UINT32_MAX`
is reserved for random selection. The host sampler uses the existing sampling
formulas and applies repetition penalties to unique IDs in the requested
history window. Sampling scalars, stop strings, static codec configuration, and
required callback presence are validated before any source or codec callback
runs. The controller then resets the source before token validation, encoding,
and prefill. After these checks, cancellation or an exception, including an
initial reset failure, triggers a best-effort cleanup reset. The source must
support repeated reset attempts after partial failure. Cleanup failures
preserve the original exception but do not guarantee source reuse.

Streaming callbacks receive deltas and a terminal summary. Returning false
from a delta cancels immediately without a terminal summary. Returning false
from the terminal summary resets the source but keeps the finalized result
and its Stop/Length reason consistent with that summary.
Callback exceptions propagate after cleanup.

For `runServingGeneration`, `prefillMs` includes prefill execution and the first
token selection; a zero token budget measures prefill alone. `decodeMs` sums
each subsequent decode and its token selection. `tokensPerSecond` is the number
of these subsequent selected tokens times 1000 divided by `decodeMs`, or zero
if no decode occurs or elapsed decode time is zero. EOS/stop tokens count as
selection work, and cancellation retains the work already completed. For
example, selecting two tokens with 12 ms of prefill/first selection and 8 ms of
decode/second selection reports 125 tokens/s. Timings include work inside these
source callbacks but exclude reset, codec calls, controller-side token
validation, text/stop processing, and transport callbacks. They are not HTTP
end-to-end throughput.

The existing `runGeneration` API continues to provide the CLI's historical
total-token budget and stdout/JSONL behavior. Production DeepSeek R1 resident
completion/chat now use the LLMSession serving overload through the unified
plugin ABI and HTTP capability negotiation. Other resident adapters keep their
legacy contract until they advertise the shared serving capabilities. See the
[server generation contract](../tools/buddy-server/README.md#deepseek-r1-generation-contract)
for request fields, upgrade rules and streaming behavior.

DeepSeek uses a raw byte codec over the checked-in line-based vocabulary.
Encoding preserves whitespace and the entire prompt; completion adds an initial
BOS only when absent, and chat encodes the configured template exactly once.
Padding logits beyond the decodable vocabulary are excluded from host sampling.
The vocabulary has no Hugging Face merge ranks, so the codec's deterministic
longest-score segmentation does not claim Hugging Face tokenizer equivalence.

Serving usage counts the first prediction and EOS/stop tokens. The retained CLI
`GenerationResult::generatedTokens` instead counts decode calls, excluding the
first prediction. CLI timings measure prefill/decode execution alone; serving
timings include host selection. The CLI's budget, stdout/JSONL, repeated-token
penalties and zero-means-random seed convention remain unchanged.

### Generation-policy consolidation inventory

| Code | Disposition and callers | Concrete consolidation/removal condition |
| --- | --- | --- |
| DeepSeek resident callback `runGeneration` call | Removed; completion/chat now share the LLMSession controller overload | Complete in this change |
| Resident `toUsage`, `toTimings`, `toFinishReason` and hand-built done summary | Removed; no remaining caller | Complete in this change |
| Resident extra prompt tokenization and adapter-owned sampler | Removed; raw prompt encoded once by controller, sampler created in LLMSession overload | Complete in this change |
| Budgets, raw string stops, UTF-8 repair, usage, history, seed handling | Delegated to `ServingGeneration.cpp`; no adapter loop | Future serving features belong in shared controller/contracts |
| ABI FINAL construction in `ServerModelPluginAdapters.h` | Retained for all resident plugins, streaming and non-streaming | Required transport result boundary; must not be removed as a duplicate summary |
| Callback `runGeneration` overload in `TextGeneration.{h,cpp}` | Retained exported compatibility API; no production in-tree caller after migration; `TextGenerationTest.cpp` exercises it | Under the compatibility disposition of Issue #1021, remove only after downstream caller audit, announced deprecation and equivalent compatibility coverage; do not add serving features here |
| Bool `runGeneration` overload | Retained for `DeepSeekR1Runner`, `Qwen3VLMoeRunner`, `Qwen3Runner` (present at this baseline), `runInteractiveSession`, and legacy golden tests | Long-term CLI contract; internally consolidate only with equivalent budget/EOS/sampling/stdout/JSONL/execution-option and statistics regressions |
| Independent `examples/BuddyDeepSeekR1/buddy-deepseek-r1-cli.cpp::runGeneration` | Retained independent example CLI | Same CLI compatibility condition; no server dependency |
| Llama TT/Qwen3-VL adapter loops | Retained for their own legacy resident contracts; not silently activated by this change | Their separately tracked migrations in Issues #1022/#1023 must advertise capabilities and supply adapter/HTTP regression evidence before removing their loops |
| Legacy JSON parser and legacy chat SSE branch | Retained for plugins without serving capability, including old V1 binaries | Remove only when support for those plugins/contracts is deprecated and their migrations have landed; frozen V1 and existing server tests protect this path |

Cleanup remains tied to [Issue #1021](https://github.com/buddy-compiler/buddy-mlir/issues/1021),
[Llama TT #1022](https://github.com/buddy-compiler/buddy-mlir/issues/1022), and
[Qwen3-VL #1023](https://github.com/buddy-compiler/buddy-mlir/issues/1023).
No duplicate serving policy remains in the migrated DeepSeek route.

### Reference-code provenance

The raw codec was extracted from [PR #994](https://github.com/buddy-compiler/buddy-mlir/pull/994),
head `bcf2349b3e2ad662a524dd2b1f5b9d28cc1cde42`, files
`models/deepseek_r1/DeepSeekR1RawCodec.cpp` and
`models/deepseek_r1/include/buddy/runtime/models/DeepSeekR1RawCodec.h`.
Its deterministic segmentation and raw byte mapping are retained. Adaptation
removes that branch's unavailable detokenize DTO/API and `withPieces` /
`parseSpecial` request fields; current tokenization supports `addSpecial` and
`countOnly`, with special-token parsing enabled. No old resident ABI v2 design
was transplanted: this implementation extends the current unified V1 C ABI.
The resident integration was compared with that PR, while retaining the current
production ModelSession factory and the existing compile-time execution seam.

---

## Perplexity

`buddy-cli --perplexity <ids>` reports the perplexity of a model over a file of
token ids instead of generating text (LLM runners that support it: DeepSeek
R1). It is scored like llama.cpp's `llama-perplexity`, so that the two can be
compared on the same tokens:

- the ids are cut into chunks of `--ppl-context` tokens (default 512, at most
  the model's KV cache); `--ppl-chunks N` keeps the first N chunks (default:
  all);
- each chunk starts from an empty KV cache, and only its second half is scored:
  position j predicts token j + 1 for j in [context / 2, context - 1);
- the first token of a chunk runs as a one-token prompt, the others one decode
  step each, so the decode path is measured.

The ids file holds the token ids in order, whatever separates them: the output
of `llama-tokenize --ids` (`[715, 284, ...]`) or one id per line. To score
wikitext-2 like `llama-perplexity -f wiki.test.raw -c 512 --chunks 40`, with
the model's Hugging Face tokenizer (`add_bos_token` false for DeepSeek R1, as
llama.cpp does here):

```bash
python3 -c "import sys; from transformers import AutoTokenizer; \
t = AutoTokenizer.from_pretrained(sys.argv[1]); \
print(t(open(sys.argv[2]).read(), add_special_tokens=False)['input_ids'])" \
  deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B wiki.test.raw > wt2.ids
buddy-cli --model deepseek_r1.rax --perplexity wt2.ids --ppl-chunks 40
```

`RunConfig`, which `buddy-cli` hands to the runner plugin, gained the
perplexity fields: use a `buddy-cli` and a `.rax` built from the same sources.

---

## FAQ

**Q: I changed the manifest (e.g. weight path in the spec or generated MLIR). Do I need to rebuild C++?**

No—repack only (regenerate manifest from spec if needed, then `rax-pack`):

```bash
ninja deepseek_r1_rax
```

Paths live in the `.rax` FlatBuffer; C++ reads them at runtime via `ModelManifest`.

Server packages use one optional `model_library` module attribute for the model
HTTP adapter. `buddy-server --model <file.rax>` resolves that URI, validates the
adapter's `buddy_server_model_descriptor_v1` descriptor, and invokes every
service through the unified Server Model ABI operation table. Service type,
operations, input modalities, result kind, and execution capabilities are
declared separately. `runner_library` remains the independent `buddy-cli`
runner ABI. Packages that only export the legacy server ABI are rejected with
an instruction to use a newly generated `.rax`.

**Q: Do I need to prepare `vocab.txt` manually?**

No. `ninja deepseek_r1_rax` copies `examples/BuddyDeepSeekR1/vocab.txt` (already in the repo) next to the build outputs. Only `arg0.data` (~7 GB) is omitted from the repo; when using Mode A/B, symlink it into the build directory.

**Q: `dlopen` fails with `libomp.so: not found`?**

The `.so` is linked with `-Wl,-rpath,${LLVM_LIBRARY_DIR}`. If you still see this, the `.so` may be stale—rebuild:

```bash
ninja deepseek_r1_model_so
```

**Q: How do I set OpenMP compile thread count?**

Set `num_threads` in your variant JSON (processed by `gen_config.py` / `compile_pipeline.py`), or pass the appropriate `-D` if your workflow exposes it. Runtime thread count is still controlled by `OMP_NUM_THREADS`.

**Q: After changing the `rax.fbs` schema, how do I refresh `RAX.h`?**

`RAX.h` is generated by `flatc` from `rax.fbs` under `build/runtime/include/buddy/runtime/rax/` and renamed by CMake (it does not live in the source tree). Ninja regenerates it when `rax.fbs` changes. Code should `#include "buddy/runtime/rax/RAX.h"`.
