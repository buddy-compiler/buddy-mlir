#!/usr/bin/env python3
# ===- Http.py - HTTP and SSE integration tests -------===//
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
# ===----------------------------------------------------------------------===//

import http.client
import json
import re
import socket
import struct
import subprocess
import sys
import time
from itertools import product
from urllib.parse import quote

from HttpFixture import CAPS, CHAT, COMPLETIONS, MODEL, SPEC, USAGE, fixture

PROMPT = {"model": MODEL, "prompt": "hello"}
MESSAGES = {"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]}
INVALID = "invalid_argument"
UNSUPPORTED = "unsupported_parameter"


def check_error(result, status, code, param=None):
    assert list(result) == ["error"], result
    error = result["error"]
    assert error["code"] == code and error["param"] == param, error
    expected = "invalid_request_error" if status in (400, 404, 405) else code
    assert error["type"] == expected and error["message"], error
    assert "private diagnostic" not in json.dumps(result)


def error(host, path, data, status, code, param=None):
    check_error(host.get_json(path, data, status=status), status, code, param)


def raw_socket(host, message):
    sock = socket.create_connection(("127.0.0.1", host.port), timeout=6)
    try:
        sock.sendall(message)
        return sock
    except BaseException:
        sock.close()
        raise


def read_all(sock):
    with sock.makefile("rb") as reader:
        return reader.read()


def startup(args):
    with fixture(args, gated=True, ready=False) as host:
        host.expect("open")
        for path, body in [
            ("/health", None),
            ("/v1/models", None),
            (CAPS, None),
            (COMPLETIONS, PROMPT),
            (CHAT, MESSAGES),
        ]:
            error(host, path, body, 503, "model_not_ready")
        assert not host.records() and not host.records("describe")
        host.signal("load")
        host.ready()
        assert host.get_json("/health")["model"] == MODEL
        assert host.records("open")[0]["model_name"] == MODEL
        assert host.get_json("/v1/models")["data"][0]["id"] == MODEL
        view = host.get_json(CAPS)
        assert host.get_json(CAPS) == view
        assert view["model"] == MODEL and view["max_concurrency"] == 1
        assert set(view["endpoints"]) == {COMPLETIONS, CHAT}
        for path, spec in view["endpoints"].items():
            assert spec["input"] == ["text"] and spec["streaming"] is True
            public = spec["parameters"]
            assert set(public) == {
                "temperature",
                "top_p",
                "seed",
                "stop",
                "max_tokens",
            } | ({"max_completion_tokens"} if path == CHAT else set())
            assert public["max_tokens"] == {"minimum": 1, "maximum": 32}
            if path == CHAT:
                assert public["max_completion_tokens"] == public["max_tokens"]
            buddy = spec["buddy"]
            assert buddy["extensions"] == SPEC["extensions"]
            assert buddy["top_k"] == {"maximum": 100}
            assert buddy["max_new_tokens"] == {"maximum": 32}
            assert set(buddy) == {
                "extensions",
                "top_k",
                "max_new_tokens",
                "min_p",
                "repeat_penalty",
                "repeat_last_n",
                "stop_token_ids",
            }
        assert host.records("describe") == [True]

    # A failed discovery must drain even clients blocked in header/body reads.
    with fixture(args, description={}, gated=True, ready=False) as host:
        host.expect("open")
        with (
            raw_socket(host, b"GET /health HTTP/1.1\r\n") as first,
            raw_socket(
                host,
                b"POST /v1/completions HTTP/1.1\r\nContent-Length: 500\r\n\r\n{",
            ) as second,
        ):
            error(host, "/health", None, 503, "model_not_ready")
            host.signal("load")
            assert host.process.wait(timeout=4) == 1
            assert b"" == first.recv(1) == second.recv(1)
        assert host.records("closed") == [True]
        assert "missing operations" in host.process.stderr.read()

    with fixture(args, unnamed=True, ready=False) as host:
        assert host.process.wait(timeout=4) == 1
        assert "missing model name" in host.process.stderr.read()
        assert not host.records("open")

    # A failed bind must never start the loader.
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        with fixture(args, gated=True, ready=False) as host:
            host.expect("open")
            result = subprocess.run(
                [
                    args[0],
                    "--model",
                    host.directory / "service.rax",
                    "--abi-version",
                    "2",
                    "--port",
                    str(busy.getsockname()[1]),
                ],
                env={"BUDDY_HTTP_TEST_DIR": str(host.directory)},
                capture_output=True,
                timeout=4,
            )
            assert result.returncode == 1 and b"bind failed" in result.stderr
            assert len(host.records("open")) == 1


def routing(args):
    model = "org/模型 A+%2F"
    path = f"/v1/models/{quote(model, safe='+')}/capabilities"
    with fixture(args, "--model-type", model) as host:
        assert host.records("open")[0]["model_name"] == model
        assert host.get_json("/v1/models?x=y")["data"][0]["id"] == model
        assert host.get_json(path + "?q=/")["model"] == model
        assert host.get_json(path.replace("+", "%2B"))["model"] == model
        for encoded in ["%", "%F", "%0G", "%ff", "%C0%80"]:
            error(
                host,
                f"/v1/models/{encoded}/capabilities",
                None,
                400,
                INVALID,
                "model",
            )
        for wrong in [
            path.replace("org", "ORG"),
            path.replace("%252F", "%2F"),
            CAPS,
        ]:
            error(host, wrong, None, 404, "model_not_found", "model")
        for unknown in [
            "/",
            "/completion",
            "/v1/embeddings",
            "/v1/models//capabilities",
            "/v1/models/a/b/capabilities",
            path + "/extra",
            "/v1/models/",
            "/v1/%63ompletions",
        ]:
            error(host, unknown, None, 404, "not_found")
        for method, target, allow in [
            ("PUT", COMPLETIONS, "POST"),
            ("POST", "/health", "GET"),
            ("DELETE", "/v1/models", "GET"),
            ("POST", path, "GET"),
            ("GET", CHAT, "POST"),
        ]:
            with host.connect(target, PROMPT, method) as response:
                assert (
                    response.status == 405
                    and response.headers["Allow"] == allow
                )
                check_error(json.load(response), 405, "method_not_allowed")
        # http.client discards bodies for HEAD. Read the wire directly.
        for target, status in [(CHAT, 405), ("/missing", 404)]:
            with raw_socket(
                host, f"HEAD {target} HTTP/1.1\r\nHost: local\r\n\r\n".encode()
            ) as sock:
                header, body = read_all(sock).split(b"\r\n\r\n")
                assert (
                    header.startswith(f"HTTP/1.1 {status} ".encode())
                    and body == b""
                )
                assert (b"Allow: POST" in header) == (status == 405)
        error(
            host,
            COMPLETIONS,
            {**PROMPT, "stream": True},
            404,
            "model_not_found",
            "model",
        )
        assert not host.records()
        assert (
            host.get_json(COMPLETIONS, {**PROMPT, "model": model})["model"]
            == model
        )

    restricted = {
        "operations": {
            "buddy.chat@1": {"input": ["image"]},
            "buddy.completion@1": {
                "input": ["text"],
                "parameters": {
                    "max_new_tokens": {"enum": [-1, 0]},
                    "top_k": {"required": True},
                },
            },
        }
    }
    with fixture(args, description=restricted) as host:
        endpoints = host.get_json(CAPS)["endpoints"]
        assert (
            list(endpoints) == [COMPLETIONS]
            and endpoints[COMPLETIONS]["parameters"] == {}
        )
        assert endpoints[COMPLETIONS]["budget"]["aliases"] == [
            "buddy.max_new_tokens"
        ]
        assert endpoints[COMPLETIONS]["buddy"]["top_k"]["required"]
        error(
            host,
            CHAT,
            {**MESSAGES, "stream": True},
            400,
            "unsupported_operation",
        )
        error(
            host,
            COMPLETIONS,
            {**PROMPT, "stream": True},
            400,
            "unsupported_streaming",
            "stream",
        )
        error(host, COMPLETIONS, PROMPT, 400, INVALID, "buddy.top_k")
        error(
            host, COMPLETIONS, {**PROMPT, "seed": 0}, 400, UNSUPPORTED, "seed"
        )
        assert not host.records()
    with fixture(
        args, description={"operations": {"buddy.chat@1": SPEC}}
    ) as host:
        error(
            host,
            COMPLETIONS,
            {**PROMPT, "stream": True},
            400,
            "unsupported_operation",
        )
        assert not host.records()


def budget_aliases(args):
    for required in (True, False):
        rule = {"required": required, "maximum": 16}
        spec = {"input": ["text"], "parameters": {"max_new_tokens": rule}}
        description = {
            "operations": {"buddy.completion@1": spec, "buddy.chat@1": spec}
        }
        with fixture(args, description=description) as host:
            endpoints = host.get_json(CAPS)["endpoints"]
            for path, base in [(CHAT, MESSAGES), (COMPLETIONS, PROMPT)]:
                endpoint = endpoints[path]
                public = ["max_tokens"]
                if path == CHAT:
                    public.append("max_completion_tokens")
                assert endpoint["parameters"] == {
                    key: {"minimum": 1, "maximum": 16} for key in public
                }
                assert endpoint["buddy"]["max_new_tokens"] == {"maximum": 16}
                assert endpoint["budget"] == {
                    "aliases": [*public, "buddy.max_new_tokens"],
                    "required": required,
                    "mutually_exclusive": True,
                }
                if required:
                    error(
                        host, path, base, 400, INVALID, "buddy.max_new_tokens"
                    )
                else:
                    host.get_json(path, base)
                    assert "generation" not in host.records()[-1]["payload"]
                for key in public:
                    host.get_json(path, {**base, key: 5})
                    assert host.records()[-1]["payload"]["generation"] == {
                        "max_new_tokens": 5
                    }
                    for value in (-1, 0, 17):
                        error(
                            host, path, {**base, key: value}, 400, INVALID, key
                        )
                    error(
                        host,
                        path,
                        {**base, key: 5, "buddy": {"max_new_tokens": 5}},
                        400,
                        INVALID,
                        "buddy.max_new_tokens",
                    )
                if path == CHAT:
                    error(
                        host,
                        path,
                        {**base, "max_tokens": 5, "max_completion_tokens": 5},
                        400,
                        INVALID,
                        "max_completion_tokens",
                    )
                for value in (-1, 0, 5):
                    host.get_json(
                        path, {**base, "buddy": {"max_new_tokens": value}}
                    )
                    assert host.records()[-1]["payload"]["generation"] == {
                        "max_new_tokens": value
                    }


def mapping(host):
    def verify(path, data, payload):
        before = len(host.records())
        result = host.get_json(path, data)
        chat = path == CHAT
        assert (
            result["id"] and result["model"] == MODEL and result["created"] > 0
        )
        assert result["object"] == (
            "chat.completion" if chat else "text_completion"
        )
        (choice,) = result["choices"]
        assert choice["finish_reason"] == "stop" and choice["index"] == 0
        assert result["usage"] == USAGE
        if chat:
            assert choice["message"] == {"role": "assistant", "content": "你好"}
        else:
            assert choice["text"] == "你好"
        calls = host.records()
        assert len(calls) == before + 1
        assert calls[-1] == {
            "operation": "buddy.chat@1" if chat else "buddy.completion@1",
            "payload": payload,
            "deadline": 0,
            "probe": True,
        }, calls[-1]

    verify(COMPLETIONS, PROMPT, {"prompt": "hello"})
    messages = [
        {"role": "system", "content": []},
        {"role": "developer", "content": ""},
        {
            "role": "任意",
            "content": [{"type": "text", "text": x} for x in ["A", "", "B"]],
        },
    ]
    normalized = [
        messages[0],
        {"role": "developer", "content": [{"type": "text", "text": ""}]},
        messages[2],
    ]
    public = {"temperature": 0, "top_p": 1, "seed": 0, "stop": "END"}
    buddy = {
        "top_k": 0,
        "min_p": 0,
        "repeat_penalty": 1.2,
        "repeat_last_n": 0,
        "max_new_tokens": 0,
        "stop_token_ids": [9, 0],
    }
    extensions = {"id": 2**64 - 1, "tune": 0.25, "mode": "y"}
    verify(
        CHAT,
        {
            "model": MODEL,
            "n": 1,
            "messages": messages,
            **public,
            "stream": False,
            "buddy": {**buddy, "extensions": extensions},
        },
        {
            "messages": normalized,
            "stream": False,
            "generation": {**public, **buddy, "stop": ["END"]},
            "extensions": extensions,
        },
    )
    for key in ["max_tokens", "max_completion_tokens"]:
        verify(
            CHAT,
            {**MESSAGES, key: 7},
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "Hello"}],
                    }
                ],
                "generation": {"max_new_tokens": 7},
            },
        )
    verify(
        COMPLETIONS,
        {
            **PROMPT,
            "seed": "random",
            "stop": [],
            "buddy": {
                "max_new_tokens": -1,
                "stop_token_ids": [],
                "extensions": {},
            },
        },
        {
            "prompt": "hello",
            "generation": {
                "seed": "random",
                "stop": [],
                "max_new_tokens": -1,
                "stop_token_ids": [],
            },
            "extensions": {},
        },
    )
    verify(
        COMPLETIONS,
        {**PROMPT, "seed": 4294967294, "stop": ["z", "x"]},
        {
            "prompt": "hello",
            "generation": {"seed": 4294967294, "stop": ["z", "x"]},
        },
    )
    verify(
        COMPLETIONS,
        b'{"model":"fake_model","prompt":"","n":1e0,"max_tokens":1e0,"temperature":1.0000000000000001,'
        b'"buddy":{"extensions":{"id":9007199254740993,"tune":1.0000000000000001}}}',
        {
            "prompt": "",
            "generation": {"max_new_tokens": 1, "temperature": 1},
            "extensions": {"id": 9007199254740993, "tune": 1},
        },
    )


def rejected(host):
    before = host.records()
    for body, param in [
        (b"{", None),
        (b"[]", None),
        (b'{"model":"\xff"}', None),
        ({"model": MODEL}, "prompt"),
        ({"prompt": ""}, "model"),
    ]:
        error(host, COMPLETIONS, body, 400, INVALID, param)
    error(host, CHAT, {"model": MODEL}, 400, INVALID, "messages")
    for key, values in {
        "model": ["", 1, None],
        "prompt": [[], ["a"], None],
        "n": [0, 2, True, None],
        "stream": [1, "true", None],
        "temperature": ["0", 1e40, 1e-60, None],
        "top_p": [0, -1, 1.1, None],
        "seed": [-1, 4294967295, "0", "Random", False, None],
        "stop": ["", ["x", ""], [1], [None], {}, None],
        "max_tokens": [0, -1, 33, 1.1, None],
        "buddy": [[], None],
        "stream_options": ["on", None],
    }.items():
        for value in values:
            error(
                host,
                COMPLETIONS,
                {**PROMPT, "stream": True, key: value},
                400,
                INVALID,
                key,
            )
    for key, values in {
        "max_new_tokens": [-2, 33, None],
        "min_p": [1.1, None],
        "top_k": [101, 0.5, None],
        "repeat_penalty": [0, None],
        "repeat_last_n": [-1, None],
        "stop_token_ids": [[-1], [2.5], None],
        "extensions": [1, None],
        "include_token_id": [0, None],
    }.items():
        for value in values:
            error(
                host,
                COMPLETIONS,
                {**PROMPT, "stream": True, "buddy": {key: value}},
                400,
                INVALID,
                "buddy." + key,
            )
    for field, value in [
        ("id", 1.2),
        ("mode", "unknown"),
        ("id", None),
        ("tune", -1),
    ]:
        error(
            host,
            CHAT,
            {
                **MESSAGES,
                "stream": True,
                "buddy": {"extensions": {field: value}},
            },
            400,
            INVALID,
            "buddy.extensions." + field,
        )
    for value in [None, 0]:
        error(
            host,
            CHAT,
            {
                **MESSAGES,
                "stream": True,
                "stream_options": {"include_usage": value},
            },
            400,
            INVALID,
            "stream_options.include_usage",
        )
    for stream in [{}, {"stream": False}]:
        for key, option in [
            ("stream_options", {}),
            ("stream_options", {"include_usage": False}),
            ("buddy", {"include_token_id": False}),
        ]:
            error(
                host,
                CHAT,
                {**MESSAGES, **stream, key: option},
                400,
                INVALID,
                "buddy.include_token_id" if key == "buddy" else key,
            )

    for key in [
        "top_k",
        "max_new_tokens",
        "generation",
        "extensions",
        "messages",
        "max_completion_tokens",
        "tools",
        "frequency_penalty",
        "include_usage",
    ]:
        error(
            host,
            COMPLETIONS,
            {**PROMPT, "stream": True, key: 1},
            400,
            UNSUPPORTED,
            key,
        )
    for extra, param in [
        ({"prompt": ""}, "prompt"),
        ({"buddy": {"future": 0}}, "buddy.future"),
        ({"buddy": {"temperature": 0}}, "buddy.temperature"),
        ({"buddy": {"extensions": {"private": 1}}}, "buddy.extensions.private"),
        ({"stream_options": {"extra": True}}, "stream_options.extra"),
    ]:
        error(
            host,
            CHAT,
            {**MESSAGES, "stream": True, **extra},
            400,
            UNSUPPORTED,
            param,
        )
    for extra, param in [
        (
            {"max_tokens": 1, "max_completion_tokens": 1},
            "max_completion_tokens",
        ),
        (
            {"max_tokens": 1, "buddy": {"max_new_tokens": 1}},
            "buddy.max_new_tokens",
        ),
        (
            {"max_completion_tokens": 1, "buddy": {"max_new_tokens": 1}},
            "buddy.max_new_tokens",
        ),
        ({"max_completion_tokens": 33}, "max_completion_tokens"),
        ({"max_completion_tokens": None}, "max_completion_tokens"),
        ({"max_completion_tokens": 0}, "max_completion_tokens"),
        ({"max_tokens": 33}, "max_tokens"),
        ({"buddy": {"max_new_tokens": 33}}, "buddy.max_new_tokens"),
        ({"messages": None}, "messages"),
    ]:
        error(
            host,
            CHAT,
            {**MESSAGES, "stream": True, **extra},
            400,
            INVALID,
            param,
        )
    for change, param, code in [
        ({"role": ""}, "role", INVALID),
        ({"role": None}, "role", INVALID),
        ({"name": ""}, "name", UNSUPPORTED),
        ({"content": None}, "content", INVALID),
        ({"content": ["text"]}, "content[0]", INVALID),
        ({"content": [{"type": "image"}]}, "content[0].type", INVALID),
        ({"content": [{"type": "audio"}]}, "content[0].type", INVALID),
        (
            {"content": [{"type": "text", "text": None}]},
            "content[0].text",
            INVALID,
        ),
        (
            {"content": [{"type": "text", "text": "", "x": 0}]},
            "content[0].x",
            UNSUPPORTED,
        ),
    ]:
        message = {"role": "a", "content": "", **change}
        error(
            host,
            CHAT,
            {"model": MODEL, "stream": True, "messages": [message]},
            400,
            code,
            "messages[0]." + param,
        )
    for param in [
        "max_tokens",
        "max_completion_tokens",
        "n",
        "seed",
        "buddy.max_new_tokens",
        "buddy.top_k",
        "buddy.repeat_last_n",
        "buddy.stop_token_ids",
        "buddy.extensions.id",
    ]:
        value = ["NUMBER"] if param.endswith("ids") else "NUMBER"
        for key in reversed(param.split(".")):
            value = {key: value}
        raw = json.dumps({**MESSAGES, "stream": True, **value})
        for token in ("1.0000000000000001", "18446744073709551616"):
            body = raw.replace('"NUMBER"', token).encode()
            error(host, CHAT, body, 400, INVALID, param)
    for token in ("1e9999", "1e-9999"):
        raw = json.dumps({**PROMPT, "temperature": "NUMBER"}).replace(
            '"NUMBER"', token
        )
        error(host, COMPLETIONS, raw.encode(), 400, INVALID, "temperature")
    assert host.records() == before


def frame(response):
    line = response.readline()
    assert line.startswith(b"data: ") and line.endswith(b"\n"), line
    assert response.readline() == b"\n"
    return "[DONE]" if line == b"data: [DONE]\n" else json.loads(line[6:])


def sse(response):
    assert (
        response.status == 200
        and response.headers.get_content_type() == "text/event-stream"
    )


def stream_request(path, mode):
    data = {"model": MODEL, "stream": True}
    if path == COMPLETIONS:
        data["prompt"] = mode
    else:
        data["messages"] = [{"role": "user", "content": mode}]
    return data


def streams(host):
    for path in (COMPLETIONS, CHAT):
        for mode, deltas in [
            ("hello", [("你", 42), ("好", None)]),
            ("only-final", [("你好", None)]),
            ("blank", [("", 0), ("你好", None)]),
            ("empty", [("", None)] if path == CHAT else []),
        ]:
            for include in (True, False):
                data = stream_request(path, mode)
                if include:
                    data.update(
                        stream_options={"include_usage": True},
                        buddy={"include_token_id": True},
                    )
                with host.connect(path, data) as response:
                    sse(response)
                    frames = [
                        frame(response)
                        for _ in range(len(deltas) + 1 + include)
                    ]
                    assert frame(response) == "[DONE]"
                    assert response.read() == b""
                assert len({f["id"] for f in frames}) == 1
                for f in frames:
                    assert f["model"] == MODEL and f["created"] > 0
                    assert f["object"] == (
                        "chat.completion.chunk"
                        if path == CHAT
                        else "text_completion"
                    )
                if include:
                    last = frames.pop()
                    assert (
                        last["choices"] == []
                        and last["usage"] == USAGE
                        and "buddy" not in last
                    )
                for i, item in enumerate(frames):
                    if include:
                        assert item["usage"] is None
                    else:
                        assert "usage" not in item
                    (choice,) = item["choices"]
                    finish = i == len(deltas)
                    text, token = ("", None) if finish else deltas[i]
                    assert choice["index"] == 0
                    assert choice["finish_reason"] == (
                        "stop" if finish else None
                    )
                    if path == CHAT:
                        expected = {} if finish else {"content": text}
                        if i == 0:
                            expected["role"] = "assistant"
                        assert choice["delta"] == expected, choice
                    else:
                        assert choice["text"] == text
                    if include and token is not None:
                        assert item["buddy"] == {"token_id": token}
                    else:
                        assert "buddy" not in item
                call = host.records()[-1]
                assert call["probe"] and call["deadline"] == 0
                assert set(call["payload"]) == {
                    "stream",
                    "messages" if path == CHAT else "prompt",
                }
                assert call["payload"]["stream"] is True


def stream_error(host, mode, status, code, partial=False):
    for path in (COMPLETIONS, CHAT):
        data = stream_request(path, mode)
        data["stream_options"] = {"include_usage": True}
        with host.connect(path, data) as response:
            sse(response)
            if partial:
                choice = frame(response)["choices"][0]
                if path == CHAT:
                    assert choice["delta"] == {
                        "role": "assistant",
                        "content": "你",
                    }
                else:
                    assert choice["text"] == "你"
            check_error(frame(response), status, code)
            assert response.read() == b""


def failures(host):
    for mode, status, code in [
        ("status-1", 400, INVALID),
        ("status-2", 400, "not_supported"),
        ("status-3", 503, "model_not_ready"),
        ("status-4", 429, "resource_exhausted"),
        ("status-5", 499, "cancelled"),
        ("status-6", 504, "deadline_exceeded"),
        ("status-7", 500, "model_error"),
        ("status-8", 500, "internal_error"),
        ("status-99", 500, "internal_error"),
        ("missing", 500, "internal_error"),
        ("duplicate", 500, "internal_error"),
        ("late", 500, "model_error"),
    ]:
        error(host, COMPLETIONS, {**PROMPT, "prompt": mode}, status, code)
        stream_error(host, mode, status, code)
    stream_error(host, "partial", 500, "model_error", partial=True)


def admission_and_streaming(args):
    with fixture(args, "--write-timeout", "1") as host:
        body = {**PROMPT, "prompt": "gated", "stream": True}
        with host.connect(COMPLETIONS, body) as response:
            sse(response)
            host.expect("entered")
            # Admission is occupied, but discovery and invalid requests bypass it.
            assert host.get_json(CAPS)["max_concurrency"] == 1
            assert host.get_json("/v1/models")["data"][0]["id"] == MODEL
            error(host, CHAT, MESSAGES, 429, "resource_exhausted")
            stream_error(host, "hello", 429, "resource_exhausted")
            error(
                host,
                CHAT,
                {**MESSAGES, "stream": True, "max_tokens": -1},
                400,
                INVALID,
                "max_tokens",
            )
            assert len(host.records()) == 1 and host.records("describe") == [
                True
            ]
            host.signal("first")
            assert frame(response)["choices"][0]["text"] == "你"
            host.expect("between")
            # The plugin is at a barrier. Deliberately exceed one write
            # timeout *between* frames without allowing a second chunk.
            time.sleep(1.2)
            host.signal("second")
            assert frame(response)["choices"][0]["text"] == "好"
            assert frame(response)["choices"][0]["finish_reason"] == "stop"
            assert frame(response) == "[DONE]" and response.read() == b""
        host.get_json(COMPLETIONS, PROMPT)


def request_bytes(mode, stream):
    body = json.dumps({**PROMPT, "prompt": mode, "stream": stream}).encode()
    return (
        b"POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Type: application/json\r\n"
        + f"Content-Length: {len(body)}\r\n\r\n".encode()
        + body
    )


def recovered(host):
    # The plugin signals cancellation just before returning from invoke.
    def available():
        with host.connect(COMPLETIONS, PROMPT) as response:
            if response.status == 429:
                return False
            assert (
                response.status == 200
                and json.load(response)["choices"][0]["text"] == "你好"
            )
            return True

    host.wait(available)
    assert len(host.records()) == 2


def half_close(args):
    for stream, during_call in product((False, True), repeat=2):
        with (
            fixture(args) as host,
            raw_socket(host, request_bytes("hold", stream)) as sock,
        ):
            # Send FIN either immediately or after admission. In both cases
            # keep the plugin from producing output until after shutdown.
            if during_call:
                host.expect("holding")
            sock.shutdown(socket.SHUT_WR)
            host.signal("release")
            with http.client.HTTPResponse(sock) as response:
                response.begin()
                assert response.status == 200
                if stream:
                    sse(response)
                    for text in ("你", "好"):
                        assert frame(response)["choices"][0]["text"] == text
                    assert (
                        frame(response)["choices"][0]["finish_reason"] == "stop"
                    )
                    assert (
                        frame(response) == "[DONE]" and response.read() == b""
                    )
                else:
                    result = json.load(response)
                    assert result["choices"][0]["text"] == "你好"
                    assert result["usage"] == USAGE
            assert len(host.records()) == 1
            assert not host.records("cancelled")

    with (
        fixture(args) as host,
        raw_socket(host, b"GET /none HTTP/1.1\r\nHost: local\r\n\r\n") as sock,
    ):
        sock.shutdown(socket.SHUT_WR)
        with http.client.HTTPResponse(sock) as response:
            response.begin()
            assert response.status == 404
            check_error(json.load(response), 404, "not_found")


def disconnect(args):
    for stream in (True, False):
        with fixture(args) as host:
            with raw_socket(host, request_bytes("hold", stream)) as sock:
                host.expect("holding")
                if stream:
                    assert sock.recv(4096).startswith(b"HTTP/1.1 200")
                # Abort with RST. A FIN alone also occurs for a client
                # waiting for its response after shutdown(SHUT_WR).
                sock.setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                )
            host.expect("cancelled")
            recovered(host)


def slow_reader(args):
    with fixture(args, "--write-timeout", "1") as host:
        with raw_socket(host, request_bytes("huge", True)) as sock:
            host.expect("sending")
            # Read enough to unblock repeated partial writes but never a
            # full 16 MiB frame within one second.
            with sock.makefile("rb") as reader:
                assert reader.readline().startswith(b"HTTP/1.1 200")
                while True:
                    line = reader.readline()
                    assert line
                    if line == b"\r\n":
                        break
                assert reader.read(6) == b"data: "
                start = time.monotonic()
                received = bytearray()
                while not (host.directory / "emit-cancelled").exists():
                    piece = reader.read(128 * 1024)
                    assert piece, "stream ended without callback cancellation"
                    received.extend(piece)
                    time.sleep(0.04)
                    assert time.monotonic() - start < 2.5, (
                        "partial writes reset the deadline"
                    )
                elapsed = time.monotonic() - start
                assert 0.8 < elapsed < 2.5, elapsed
                received.extend(reader.read())
                assert 1024**2 < len(received) < 16 * 1024**2
                assert b"\n" not in received and b"error" not in received
                print(
                    f"Single-frame timeout after {elapsed:.2f}s, {len(received)} bytes"
                )
        recovered(host)


def timeout_options(args):
    help_text = subprocess.check_output(
        [args[0], "--help"], text=True, timeout=5
    )
    assert re.search(r"--write-timeout.*\[30\]", help_text)
    for value in ["0", "-1", "1.5", "+1", "1s", "x", "2147483648", "9" * 25]:
        with fixture(args, "--write-timeout", value, ready=False) as host:
            assert host.process.wait(timeout=4) > 0
            message = host.process.stderr.read()
            assert "--write-timeout" in message and "listening" not in message
            assert not host.records("open")
    with fixture(args, "--write-timeout", "2147483647") as host:
        host.get_json(COMPLETIONS, PROMPT)


if __name__ == "__main__":
    args = sys.argv[1:]
    for test in [
        startup,
        routing,
        budget_aliases,
        timeout_options,
        admission_and_streaming,
        half_close,
        disconnect,
        slow_reader,
    ]:
        print(test.__name__, flush=True)
        test(args)
    with fixture(args) as host:
        for test in [mapping, rejected, streams, failures]:
            print(test.__name__, flush=True)
            test(host)
