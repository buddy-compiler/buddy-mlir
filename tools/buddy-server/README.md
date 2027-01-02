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
`RTLD_NOW | RTLD_LOCAL`. The default and `--abi-version 1` select
`buddy_server_model_descriptor_v1` for HTTP serving. Explicit
`--abi-version 2` serves the [V2 text endpoints](#v2-text-generation).
Selection never falls back to another ABI. See [Server Model ABI V2](ServerModelV2.md)
for plugin development, validation and migration.

Both versions keep established connections open when `accept()` temporarily
runs out of file descriptors, socket buffers or memory. The listener retries
after 10 ms and doubles the delay up to 500 ms. A successful accept resets
the delay.

## V1 services

The V1 descriptor declares the service kind separately from its operations, input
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

## V2 text generation

Choose a RAX package that exports `buddy_server_model_descriptor_v2`. The
production V1 packages still need V1. For a V2 instance called `demo`, start
the process in one terminal.

```sh
build/bin/buddy-server --model model.rax --abi-version 2 --model-type demo \
  --host 127.0.0.1 --port 8080 --write-timeout 30
```

To try the same requests locally without model weights, use the scripted
Linux test plugin. Run these commands from the repository root with
`BUDDY_ENABLE_TESTS=ON`. The temporary directory contains the fixture's
RAX package, capabilities and request log. Remove it after stopping the server.

```sh
ninja -C build buddy-server buddy-server-v2-tests
demo=$(mktemp -d)
cp build/tools/buddy-server/tests/model-service-test/resident/service.rax "$demo/"
cp build/lib/libbuddy-server-v2-http-plugin.so "$demo/service.so"
PYTHONPATH=tools/buddy-server/tests/v2 python -B -c \
  'import json, HttpFixture; print(json.dumps(HttpFixture.DESCRIPTION))' > "$demo/description"
BUDDY_HTTP_TEST_DIR="$demo" build/bin/buddy-server --model "$demo/service.rax" \
  --abi-version 2 --model-type demo
```

The server listens before loading. All five routes return 503 while the
model loads. A load failure stops the server with a diagnostic and a nonzero
exit status. Once ready, use a second terminal to check the model and its
frozen capabilities.

```sh
base=http://127.0.0.1:8080
curl --noproxy 127.0.0.1 -sS "$base/health"
curl --noproxy 127.0.0.1 -sS "$base/v1/models"
curl --noproxy 127.0.0.1 -sS "$base/v1/models/demo/capabilities"
```

The ID in `data[0].id` comes from a nonempty `--model-type` or the manifest
model name. One is required. Percent-encode the UTF-8 ID as one path segment
for discovery, for example `org%2Fmodel%20A` for `org/model A`. Use the
original ID in JSON. The `endpoints` object lists the supported text routes,
streaming flag, generation parameters and instance constraints. A route may
be unavailable on a given instance.

When the instance supports a token budget, the endpoint's `budget` object
lists the available request fields in `aliases`. The fields are mutually
exclusive. If `required` is true, supply exactly one. Otherwise you may omit
the budget. For example, a chat endpoint might advertise the following group.

```json
{
  "budget": {
    "aliases": ["max_tokens", "max_completion_tokens", "buddy.max_new_tokens"],
    "required": true,
    "mutually_exclusive": true
  }
}
```

Check the individual limits under `parameters` and `buddy`. An instance
that accepts only 0 and -1 lists only `buddy.max_new_tokens`.

```sh
curl --noproxy 127.0.0.1 -sS "$base/v1/completions" -H 'Content-Type: application/json' \
  -d '{"model":"demo","prompt":"Hello","max_tokens":8,"seed":0}'

curl --noproxy 127.0.0.1 -sSN "$base/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"demo","messages":[{"role":"user","content":"Hello"}],
       "max_completion_tokens":8,"stream":true,"stream_options":{"include_usage":true},
       "buddy":{"include_token_id":true}}'
```

Both POST endpoints accept JSON and support a single result (`n` omitted
or 1). Supply a string `prompt` for completions. For chat, each message needs
a nonempty `role` and a string or ordered array of `{"type":"text","text":"..."}`
blocks in `content`. The plugin applies the template. Unknown fields, explicit
nulls and unsupported parameters fail preflight.

| Request fields | Meaning |
| --- | --- |
| `temperature`, `top_p`, `seed`, `stop` | Public sampling and stop options. Seeds 0 through 4294967294 are fixed. Use `"random"` for randomness. A nonempty stop string becomes a one-element array. Arrays may be empty, with nonempty strings as elements. |
| `max_tokens`, chat-only `max_completion_tokens`, `buddy.max_new_tokens` | Choose one if the budget is required, otherwise at most one. The public aliases take positive integers. The Buddy form also accepts 0 for prefill and -1 for the remaining context when the instance permits them. |
| `buddy.top_k`, `buddy.min_p`, `buddy.repeat_penalty`, `buddy.repeat_last_n`, `buddy.stop_token_ids` | Standard Buddy generation options. Omission leaves defaults to the plugin. |
| `buddy.extensions` | Object of private options declared by the selected operation. |
| `stream_options.include_usage`, `buddy.include_token_id` | Boolean output controls, off by default. Require `stream: true`, even for an empty `stream_options` object or an explicit false flag. |

Ordinary JSON exposes `choices[0].text` or `choices[0].message.content`, a
finish reason and usage. Read SSE as blank-line-separated `data:` frames.
Concatenate `choices[0].text` or `choices[0].delta.content`. The first chat
delta includes `"role": "assistant"` and `content`, even for an empty reply,
so clients can reuse the assembled message in the next turn. Token IDs are
optional even when requested. A finish block precedes the optional usage
block with `choices: []`. Only `data: [DONE]` confirms normal stream termination.

Check the HTTP status and the `error` object (`message`, `type`, `param`,
`code`). An invalid request gets a JSON error before streaming starts.
After the SSE headers, an invocation failure sends one `data:` frame with
`error` and closes the connection without `[DONE]`. For example, a full
instance returns HTTP 429 for JSON or HTTP 200 followed by a
`resource_exhausted` error for SSE. A broken connection may end without
any error frame.

The official OpenAI Python SDK can use the local service directly. This
example assumes the chat operation supports streaming, `max_completion_tokens`
and `top_k`.

```python
import httpx
import openai

with openai.OpenAI(
    base_url="http://127.0.0.1:8080/v1", api_key="local", max_retries=0,
    http_client=httpx.Client(trust_env=False),
) as client:
    try:
        model = client.models.list().data[0].id
        with client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Hello"}],
            max_completion_tokens=8, stream=True, stream_options={"include_usage": True},
            extra_body={"buddy": {"top_k": 20, "include_token_id": True}},
        ) as stream:
            for chunk in stream:
                if chunk.choices:
                    print(chunk.choices[0].delta.content or "", end="", flush=True)
                else:
                    print("\n", chunk.usage)
    except openai.APIStatusError as error:
        print(error.status_code, error.code)
    except openai.APIError as error:
        print("Generation interrupted", error)
```

V2 uses one thread per connection and no inference queue. The write
timeout (default 30 seconds, range 1–2147483647) applies separately to
one entire HTTP response, the SSE headers and each full frame. Partial
writes share that deadline. Generation between frames has no timeout or
heartbeat. Slow connections can occupy threads, and proxies may close
idle streams. A client can close its write side after sending a complete
request and still read the response. During silent generation a TCP FIN
alone leaves the call running. A reset, socket failure or failed write
(including a timeout) triggers cancellation. How quickly a long computation
stops depends on how often the plugin polls the cancellation callback.

## Source layout

Production code is grouped by responsibility under `src/`: HTTP transport,
JSON protocol handling, and model plugin loading. `BuddyServerApp` owns model
startup and route registration, while `buddy-server.cpp` only handles the CLI.

Tests live under `tests/`, split into unit, integration, packaging, and fixture
directories. Enable `BUDDY_ENABLE_TESTS` and use the Python interpreter
selected by CMake. The SDK test requires the official `openai` package
(tested with 2.54.0, including its HTTPX dependency). Both integration
tests use temporary local RAX packages and loopback connections.

```bash
python -m pip install openai==2.54.0
ninja -C build buddy-server buddy-server-v2-tests
ctest --test-dir build -V -R '^buddy-server-v2-(http|openai-sdk)$'
ninja -C build check-buddy-server
```

`runner_library`, `rhal.codeobj`, weights, tokenizer resources, and the
`buddy-cli` loading flow are unchanged. A new server model exports the unified
Server Model ABI from `model_library`; no new RAX library attribute is required.
