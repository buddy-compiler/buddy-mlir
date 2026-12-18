# buddy-server

`buddy-server` exposes model service HTTP APIs. A server process receives one
model package with `--model <file.rax>`; it does not accept standalone model or
plugin paths.

Each RAX package contains one model and may contain one server adapter:

```text
runner_library = "payload:<runner-plugin>"   # used by buddy-cli
model_library = "payload:<model-server-plugin>"
```

`model_library` is resolved by `ModelManifest`, including `file:` and embedded
`payload:` URIs. The server opens that shared library with
`RTLD_NOW | RTLD_LOCAL`, calls `buddy_server_model_descriptor_v1`, and
validates the Server Model ABI descriptor before creating a model object.

The descriptor declares the service kind separately from its operations, input
modalities, result kind, and execution capabilities. All services use the same
`create`, `load`, `getStatus`, `invoke`, and `destroy` operation table.

Packages containing the legacy `buddy_model_plugin_descriptor_v1` server ABI
are detected but not executed. `buddy-server` asks the user to install a newly
generated `.rax`; the independent `runner_library` and `buddy-cli` flow are not
affected.

```bash
cmake --build build --target buddy-server
build/bin/buddy-server --model build/models/deepseek_r1/deepseek_r1.rax
```

For a riscv64 Linux board, cross-compile the server with the toolchain and
runtime built by `make riscv`:

```bash
make riscv-server
build-cross-rv/bin/buddy-server --model /path/to/model.rax
```

Use `--host`, `--port`, `--model-type`, and `--chat-template` for configuration.
Routes are selected by the descriptor service kind:

* Resident: `/completion`, `/v1/chat/completions`, `/tokenize`
* Embedding: `/v1/embeddings`
* MaskedLM: `/v1/masked-lm`
* Transcription: `/v1/audio/transcriptions`

## Shared generation contract

A resident plugin can select shared serving rules through an optional,
size-gated capability query on the unified V1 ABI. No client switch is needed.
`n_predict`, `max_completion_tokens`, and `max_tokens` limit newly selected tokens;
zero performs prefill only, and fixed seed zero is supported. Unknown or
unsupported options fail before execution. Old V1 plugins retain legacy rules.
Rebuild the server/plugin and repackage embedded RAX payloads when upgrading.

The budget aliases above are listed in precedence order. Their default is 512;
`-1` uses the remaining context. A positive budget includes the first prediction
and any sampled EOS/stop token. Every explicitly supplied alias is validated.
Existing `max_tokens` JSON requests automatically receive these generated-token
semantics on a migrated plugin. Direct C++ callers use `maxNewTokens`,
`seedPolicy` and `fixedSeed`; `maxTokens` remains a legacy field for other adapters.

| Field | Supported values |
| --- | --- |
| `temperature` | Finite; <=0 is greedy. |
| `top_k` | Integer; <=0 disables filtering. |
| `top_p`, `min_p` | `(0,1]` and `[0,1]` respectively. |
| `repeat_penalty`, `repeat_last_n` | Positive finite penalty and nonnegative history window; each ID is penalized once within that window. |
| `seed` | Omitted, -1 or 4294967295 selects random sampling; 0..4294967294 is fixed. |
| `stop` | A nonempty string or an array of nonempty strings; matches raw bytes across token boundaries. |
| `stop_token_ids` | Array of decodable IDs, merged with model/template defaults. |
| `stream` | Boolean. |
| `stream_options.include_usage` | Boolean, supported for streaming chat only. |

Normal native SSE emits content deltas, one controller summary, then one
`[DONE]` sentinel. Chat emits role, content, finish, optional usage-only, then
one `[DONE]`. The plugin's ABI `FINAL` event is a separate required result
boundary; it supplies transport termination rather than another content chunk.
Parameter/context errors return HTTP 400 before SSE starts. Model failures before
the first event return HTTP 500; failures after streaming starts emit an error
event and close without a successful `[DONE]`.

The generation metadata is appended after the V1 request union; the optional
capability query is appended after `destroy` in the operation table. Reads are
size-gated, leaving the old nested structures and base layouts intact. A new
host supports old V1 plugins through legacy rules. An old host calling a
migrated plugin receives an explicit upgrade error before execution. Capabilities
are queried from the loaded artifact and cleared after failed reloads.

## Source layout

Production code is grouped by responsibility under `src/`: HTTP transport,
JSON protocol handling, and model plugin loading. `BuddyServerApp` owns model
startup and route registration, while `buddy-server.cpp` only handles the CLI.

Tests live under `tests/`, split into unit, integration, packaging, and fixture
directories. Build all server-specific tests and run them with:

```bash
cmake --build build --target check-buddy-server
```

`runner_library`, `rhal.codeobj`, weights, tokenizer resources, and the
`buddy-cli` loading flow are unchanged. A new server model exports the unified
Server Model ABI from `model_library`; no new RAX library attribute is required.
