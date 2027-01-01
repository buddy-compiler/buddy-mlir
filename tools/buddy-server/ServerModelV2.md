# Server Model ABI V2

V2 lets the host load a new model with an existing service protocol and
discover its supported options at runtime. A C plugin needs only
[ServerModelABIV2.h](../../runtime/include/buddy/runtime/core/ServerModelABIV2.h).
The [C++ adapter](../../runtime/include/buddy/runtime/server/PluginAdapter.h)
is optional.

## Select a deployment

The existing RAX `model_library` points to the server plugin. The deployment
chooses the entry once. The server chooses each fully versioned operation.

| Exported descriptors | Default | `--abi-version 1` | `--abi-version 2` |
| --- | --- | --- | --- |
| V1 | Serve V1 | Serve V1 | Fail |
| V2 | Fail with selection hint | Fail | Inspect V2 |
| Both | Serve V1 | Serve V1 | Inspect V2 |

A missing, damaged or incompatible selected entry fails startup. There is no
fallback to the other version. The older `buddy_model_plugin_descriptor_v1`
entry is unsupported.

```sh
build/bin/buddy-server --model model.rax --abi-version 2
```

This command loads dependencies, calls `open`, runs `buddy.describe@1`,
validates and prints the instance description, closes the instance and exits.
V2 requires UTF-8 for deployment paths, model names and manifest attributes.
Invalid strings produce a diagnostic and a nonzero exit before plugin loading.
V2 has no HTTP routes or SSE transport yet. Existing production plugins use V1.
The runner library, RAX format and `buddy-cli` are unchanged.

## Implement a plugin

Export `buddy_server_model_descriptor_v2` with C linkage. Its immutable
descriptor must remain valid until unload. The required prefix ends at
`close`. Check each incoming record through the last field needed using
`BUDDY_V2_FIELD_END`. The required request prefix ends at `payload`. Use the
optional cancellation pair only when the prefix covers both members.
Fixed string and byte views retain their array strides. Add optional record
fields only at the end. Changing ownership, layout of existing fields or
synchronous callback semantics requires separate ABI version review.

1. `open` borrows a payload for the duration of the call. Server inspection
   supplies `rax_path`, `model_name`, `model_so_path`, `weight_paths`,
   `vocab_path`, `chat_template_path` and `attributes`. Copy retained values.
   On failure clean up partial resources and leave the output handle null.
2. `invoke` borrows the host's request, buffers and callback context until
   return. Each event carries the original ID. The event and its payload
   expire when the callback returns. Never throw through the ABI, free the
   other side's memory or emit after returning.
3. `close` releases each successfully opened instance once, including when
   discovery fails. The host unloads the library after close returns.

Every payload has a UTF-8 JSON object and zero or more read-only host byte
buffers. Strings count bytes and need no terminator. Reference buffers by
zero-based index within the same payload. A nonzero length requires data.
Use `checkedBuffer` to check an index and, when applicable, the product of
dimensions and element size. Diagnostic storage belongs to the host. Write
one complete JSON detail if it fits, otherwise report zero bytes and keep
the original failure status.

Use JSON number syntax. Write large IDs as plain decimal integers to
preserve all 64 bits. For integer fields, decimal and exponent forms
such as `1.0` and `1e0` must convert exactly. Exact integers are stored
as integers so capability descriptions preserve them across round trips.
This includes integral doubles supplied directly by a C++ plugin. Use
an integer type for IDs that cannot be represented exactly as doubles.

V2 reads decimals with round-to-nearest, ties-to-even, independently of
the caller's rounding mode. Floating-point options allow rounding within
their declared and target ranges. For example, `1.0000000000000001` is a
valid `temperature` but an invalid `max_new_tokens`. Overflow and underflow
to zero are rejected.

## Discover and validate

The first invocation is a serial `buddy.describe@1` with `{}`. Its single
accepted `FINAL` and an `OK` return supply the frozen instance snapshot.
The host serves subsequent description queries from that snapshot.
`buddy.status@1` accepts `{}` when registered.

```json
{
  "max_concurrency": 2,
  "operations": {
    "buddy.completion@1": {
      "input": ["text"],
      "streaming": true,
      "parameters": {"max_new_tokens": {"maximum": 128}, "seed": {}},
      "extensions": {"custom_sampling": {"type": "number", "minimum": 0, "maximum": 1}}
    }
  }
}
```

The host accepts the following request for this operation.

```json
{
  "prompt": "Hello",
  "generation": {"max_new_tokens": 0, "seed": 0},
  "extensions": {"custom_sampling": 0.8}
}
```

Standard generation parameters must appear in `parameters`. Empty rules
inherit the standard limits. An override can narrow a range or restrict
values with `enum`. Set `required` to true for a mandatory field. A type
conflict, wider limit or empty intersection invalidates the entire instance.
Unknown optional standard declarations can be ignored. Unknown required
semantics fail discovery. Explicit unsupported operations, options and
modalities return `NOT_SUPPORTED`. Invalid values return `INVALID_ARGUMENT`.

For `temperature`, `top_p`, `min_p` and `repeat_penalty`, each enum value
and at least one value in the declared range must convert to `float` without
overflow or underflow to zero. With default rounding, a maximum of `1e-60`
allows zero for `min_p` but leaves no valid value for `top_p`.

Private options belong under `extensions`. Declare a type from `number`,
`integer`, `boolean`, `string`, `string_array` or `integer_array`.
Integer extensions support the range from INT64_MIN through UINT64_MAX.
Declare narrower bounds when the handler uses a smaller domain. A failed
conversion of an explicit value must be reported as an invalid argument.
The array rules accept nonempty strings or nonnegative integer IDs,
respectively. The host can check an unfamiliar private option using known
rules. New standard options require protocol support. A changed meaning,
removed field or new mandatory standard field requires a new operation
major version. Hosts never select a higher or lower version automatically.

## Generate text

`buddy.completion@1` takes a complete prompt. `buddy.chat@1` takes ordered
messages. A chat plugin declares its own inputs, parameters and extensions.
For example, with image bytes in buffer zero a request can contain

```json
{
  "messages": [
    {"role": "system", "content": []},
    {"role": "user", "content": [
      {"type": "text", "text": "Describe "},
      {"type": "image", "buffer": 0, "mime_type": "image/png"}
    ]}
  ],
  "stream": true
}
```

Keep empty turns, roles, image ownership and block order. The plugin applies
the chat template once and checks its artifact's layout, context,
vocabulary and parameter dependencies before model execution.

Omission leaves defaults to the plugin. Explicit zero and empty arrays
remain explicit. `max_new_tokens` counts selected tokens, including the first
prediction and a selected EOS or stop token. Zero runs prefill only and -1
uses remaining context. `seed` accepts fixed integers from 0 to 4294967294
or `"random"`. `temperature` must be finite and `top_k` integral. `top_p`
lies in (0, 1], `min_p` in [0, 1], `repeat_penalty` is positive and finite,
and `repeat_last_n` is a nonnegative integer. Supply nonempty strings in
`stop` and decodable IDs in `stop_token_ids`.

C++ plugins can link `buddy_server_adapter` and export
`buddy::runtime::v2::descriptor<configure>()`. Register each supported
operation and handler together. The host and plugin independently link
`buddy_server_protocol`. Handlers receive validated JSON. For generation,
link `buddy_runtime_llm`, pass plugin defaults and mandatory stop IDs to
`samplingParams`, and call `runServingGeneration`. Use `forwardChunk` for
controller callbacks and return `finalResult` once. The controller matches
raw stop bytes across tokens and accounts for usage.

## Completion and shutdown

Only streaming calls can emit `CHUNK` events with `delta` and optional
`token_id`. A controller `done` callback summarizes execution. The adapter
emits one `FINAL` with complete `content`, `finish_reason` and `usage`
(`prompt_tokens`, `completion_tokens`, `total_tokens`). Accept the result
only after exactly one accepted final event and an `OK` return. On callback
cancellation, including at the final event, stop emitting and return
`CANCELLED`. The C++ adapter preserves an observed interruption even if a
handler catches or wraps its exception. On callback error return failure.
A zero deadline is unlimited.
Poll for cancellation and deadline expiry during long handlers.

[ModelServiceV2](src/ModelServiceV2.h) provides a bounded FIFO independent
of the loader's instance limit (default one). A full queue returns
`RESOURCE_EXHAUSTED`. Event listeners and cancellation probes may invoke
a service already in their synchronous call chain. This applies during
admission and on plugin worker threads. The nested call can use a free
slot if the queue is empty. If it would have to wait, it returns
`RESOURCE_EXHAUSTED` immediately. For example, with one slot,
defer a `buddy.status@1` query until the outer invocation returns.

Unloading prevents admission and cancels waiters, then drains active
calls and callbacks. Run unload or reload outside those
callbacks. Reload closes the previous instance first. A failed replacement
leaves no published instance or stale capabilities.

## Verify and migrate

With tests enabled, run from the repository root on Linux.

```sh
ninja -C build check-buddy-server
ctest --test-dir build -V -R '^buddy-server-v2-'
ninja -C build buddy-serving-generation-test buddy-legacy-generation-test
ninja -C build check-buddy
```

To verify independent compilation against the already built test host, run

```sh
cc -std=c11 -pedantic-errors -fPIC -shared -Iruntime/include \
  tools/buddy-server/tests/v2/Standalone.c -o build/standalone-v2.so
build/bin/buddy-server-v2-host "$PWD/build/standalone-v2.so" \
  "$PWD/build/lib/libbuddy-server-legacy-model-plugin.so" build/v2-calls.log
```

| Tests under [tests/v2](tests/v2/CMakeLists.txt) | Evidence |
| --- | --- |
| standalone, prefixes | T01, C and C++ prefixes, independent loading and cleanup |
| capabilities, registry | T02–T03, omission, private options, conflicts and dispatch |
| generation, chat | T04–T06, real controller with scripted execution and ordered blocks |
| events | T07, success, rejection, malformed sequences and recovery |
| lifecycle | T08–T09, bounded concurrency, unload and failed replacement |
| versions | T10, deployment matrix and V1 HTTP regression |

Numeric layout baselines cover Linux x86-64 LP64. Same-version tests do
not establish historical binary interoperability. Scripted sessions and
token sources cannot establish real model quality, device behavior or TTNN
SDK compatibility.

Keep V1 available while migrating plugins. Its historic budget and zero-seed
behavior can produce different lengths and token sequences from V2. Before
removing V1, separately review the production plugin inventory, supported
service coverage, compatibility and regression evidence, migration guide,
deprecation notice and downstream schedule. There is no automatic removal
date.
