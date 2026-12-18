#!/usr/bin/env python3
# ===- BuddyServerServiceIntegrationTest.py - Service HTTP checks -------===//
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

"""Socket tests of production DeepSeek/plugin with scripted logits, no weights."""

import concurrent.futures
import http.client
import json
import pathlib
import socket
import subprocess
import sys
import time


class Fixture:
    def __init__(self, server, pack, plugin, vocab, template, directory):
        self.directory = pathlib.Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.script = self.directory / "execution.json"
        self.trace = self.directory / "execution.json.trace"
        self.plan()
        for source, name in [(plugin, "service.so"), (vocab, "vocab.txt")]:
            target = self.directory / name
            if target.exists() or target.is_symlink():
                target.unlink()
            target.symlink_to(pathlib.Path(source).resolve())
        (self.directory / "weights.bin").write_bytes(b"unused scripted weights")
        manifest = self.directory / "model.mlir"
        manifest.write_text(
            'rhal.module @deepseek_test attributes {version = "0.1.0", '
            'model_name = "deepseek_r1", vocab_uri = "file:vocab.txt", '
            'model_library = "file:service.so"} {\n'
            'rhal.constant @params {id = 1 : i32, storage = "external", '
            'type = tensor<1xf32>, uri = "file:weights.bin"}\n'
            'rhal.codeobj @model {id = 1 : i32, kind = "host_shared_lib", '
            'backend = "cpu", uri = "file:execution.json"}\n}\n'
        )
        rax = self.directory / "model.rax"
        subprocess.run([pack, str(manifest), "-o", str(rax)], check=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        command = [
            server,
            "--model",
            str(rax),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
        ]
        if template:
            command += ["--chat-template", template]
        self.log = (self.directory / "server.log").open("w+")
        self.process = subprocess.Popen(
            command, stdout=self.log, stderr=self.log
        )
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self.log.seek(0)
                raise AssertionError(self.log.read())
            try:
                status, payload = self.request("/health")
                if status == 200 and payload["status"] == "ok":
                    assert payload["context_length"] == 64
                    break
            except OSError:
                pass
            time.sleep(0.03)
        else:
            raise AssertionError("server did not become ready")

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
        self.log.close()

    def plan(self, steps=None, **extra):
        if steps is None:
            steps = [[[32, 10]], [[33, 10]], [[151643, 10]]]
        self.script.write_text(json.dumps({"steps": steps, **extra}))
        self.trace.write_text("")

    def events(self, kind):
        return [
            line
            for line in self.trace.read_text().splitlines()
            if line.split()[0] == kind
        ]

    def request(self, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request(
                "GET" if body is None else "POST",
                path,
                None if body is None else json.dumps(body),
                {"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            data = response.read().decode("utf-8")
            if response.getheader("Content-Type", "").startswith(
                "text/event-stream"
            ):
                return response.status, data
            return response.status, json.loads(data)
        finally:
            conn.close()

    def ok(self, path, body):
        status, value = self.request(path, body)
        assert status == 200, (status, value, body)
        return value

    def bad(self, path, body, expected=400):
        status, value = self.request(path, body)
        assert status == expected, (status, value, body)
        assert "error" in value, value
        return value


def sse(raw):
    blocks = [block for block in raw.split("\n\n") if block]
    assert blocks[-1] == "data: [DONE]", blocks
    assert blocks.count("data: [DONE]") == 1, blocks
    assert all(block.startswith("data: ") for block in blocks)
    return [json.loads(block[6:]) for block in blocks[:-1]]


def completion_checks(f):
    path = "/completion"
    for budget, content, count, decodes in [
        (0, "", 0, 0),
        (1, "A", 1, 0),
        (-1, "AB", 3, 2),
    ]:
        for stream in (False, True):
            f.plan()
            body = {"prompt": "A", "n_predict": budget, "stream": stream}
            result = f.ok(path, body)
            if stream:
                events = sse(result)
                assert sum(event["stop"] for event in events) == 1
                assert events[-1]["stop"]
                assert "".join(event["content"] for event in events) == content
                result = events[-1]
            else:
                assert result["content"] == content
            assert result["usage"] == {
                "prompt_tokens": 2,
                "completion_tokens": count,
                "total_tokens": 2 + count,
            }
            assert result["stop_reason"] == (
                "stop" if budget == -1 else "length"
            )
            assert len(f.events("prefill")) == 1
            assert len(f.events("select")) == count
            assert len(f.events("decode")) == decodes
            assert f.events("prefill")[0] == "prefill 151646 32"
            if count <= 1:
                assert result["timings"]["tokens_per_second"] == 0
    # Existing JSON shape is automatically upgraded by the loaded contract.
    for field in ("max_tokens", "max_completion_tokens", "n_predict"):
        f.plan()
        result = f.ok(path, {"prompt": "A", field: 1})
        assert (
            result["content"] == "A"
            and result["usage"]["completion_tokens"] == 1
        )
    f.plan()
    result = f.ok(
        path,
        {
            "prompt": "A",
            "n_predict": 0,
            "max_completion_tokens": 2,
            "max_tokens": 3,
        },
    )
    assert result["content"] == "" and not f.events("select")
    f.plan([[[32, 10], [151900, 100]]])
    result = f.ok(path, {"prompt": "A", "n_predict": -1})
    assert (
        result["content"] == "A" * 62
        and result["usage"]["completion_tokens"] == 62
    )
    assert len(f.events("decode")) == 61
    for stop in ({"stop": "AB"}, {"stop": ["AB"]}, {"stop_token_ids": [33]}):
        f.plan()
        result = f.ok(path, {"prompt": "A", "n_predict": 8, **stop})
        assert result["content"] == ("A" if "stop_token_ids" in stop else "")
        assert (
            result["usage"]["completion_tokens"] == 2
            and result["stop_reason"] == "stop"
        )
        assert len(f.events("select")) == 2 and len(f.events("decode")) == 1

    # Byte-BPE single byte IDs from production /tokenize; no surrogate adapter.
    def token(text):
        result = f.ok("/tokenize", {"content": text, "add_special": False})
        return result["tokens"]

    space = token(" ")
    assert len(space) == 1
    f.plan([[[space[0], 10]], [[32, 10]], [[151643, 10]]])
    assert f.ok(path, {"prompt": "  A  \n"})["content"] == " A"
    expected = f.ok("/tokenize", {"content": "  A  \n"})["tokens"]
    assert f.events("prefill")[0] == "prefill " + " ".join(map(str, expected))
    for prompt, expected in [("<|EOT|>" * 63, 200), ("<|EOT|>" * 64, 400)]:
        f.plan()
        status, result = f.request(
            path, {"prompt": prompt, "n_predict": 1, "stream": True}
        )
        assert status == expected, result
        if expected == 200:
            assert sse(result)[-1]["usage"]["completion_tokens"] == 0
            assert len(f.events("prefill")) == 1 and not f.events("select")
        else:
            assert not f.events("prefill")


def sampling_checks(f):
    path = "/completion"
    base = {"prompt": "A", "n_predict": 12, "temperature": 1}
    sequences = []
    for seed in (0, 19):
        f.plan([[[32, 1.5], [33, 1.0]]])
        first = f.ok(path, {**base, "seed": seed})
        repeat = f.ok(path, {**base, "seed": seed})
        streamed = sse(f.ok(path, {**base, "seed": seed, "stream": True}))
        text = "".join(event["content"] for event in streamed)
        assert first["content"] == repeat["content"] == text
        assert [event["token_id"] for event in streamed[:-1]] == [
            ord(c) - ord("A") + 32 for c in text
        ]
        assert len(text) == 12 and set(text) <= {"A", "B"}
        sequences.append(text)
    assert sequences[0] != sequences[1], sequences
    for seed in ({}, {"seed": -1}, {"seed": 4294967295}):
        f.plan([[[32, 1.5], [33, 1.0]]])
        result = f.ok(path, {**base, **seed})
        assert len(result["content"]) == 12 and set(result["content"]) <= {
            "A",
            "B",
        }
    for options in (
        {"top_k": 1},
        {"top_p": 0.01},
        {"min_p": 1.0},
        {"temperature": 0},
        {"temperature": -1},
    ):
        f.plan([[[32, 4], [33, 3]]])
        result = f.ok(path, {**base, "seed": 0, **options})
        assert result["content"] == "A" * 12, (options, result)
    for window, expected in [(0, "AAAA"), (1, "BABA"), (64, "BAAA")]:
        f.plan([[[32, 4], [33, 3]]])
        result = f.ok(
            path,
            {
                "prompt": "A",
                "n_predict": 4,
                "repeat_penalty": 2,
                "repeat_last_n": window,
            },
        )
        assert result["content"] == expected, (window, result)


def chat_checks(f):
    path = "/v1/chat/completions"
    body = {
        "messages": [{"role": "user", "content": "A"}],
        "max_completion_tokens": 2,
    }
    for budget in (0, 1, -1):
        for include_usage in (False, True):
            f.plan()
            body["max_completion_tokens"] = budget
            normal = f.ok(path, body)
            raw = f.ok(
                path,
                {
                    **body,
                    "stream": True,
                    "stream_options": {"include_usage": include_usage},
                },
            )
            events = sse(raw)
            assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
            assert events[0]["choices"][0]["finish_reason"] is None
            chunks = events[1:-1] if include_usage else events[1:]
            assert (
                chunks[-1]["choices"][0]["finish_reason"]
                == normal["choices"][0]["finish_reason"]
            )
            assert chunks[-1]["choices"][0]["delta"] == {}
            assert all(
                c["choices"][0]["finish_reason"] is None for c in chunks[:-1]
            )
            text = "".join(
                c["choices"][0]["delta"].get("content", "") for c in chunks
            )
            assert text == normal["choices"][0]["message"]["content"]
            assert len({e["id"] for e in events}) == 1
            if include_usage:
                assert (
                    events[-1]["choices"] == []
                    and events[-1]["usage"] == normal["usage"]
                )
            else:
                assert all("usage" not in e for e in events)
            assert (
                f.events("prefill")
                == ["prefill 151646 151644 32 151643 151645"] * 2
            )
    f.plan()
    legacy = f.ok(path, {"input": "A", "max_tokens": 1})
    assert legacy["choices"][0]["message"]["content"] == "A"


def failure_checks(f):
    for path, content in [
        ("/completion", {"prompt": "A"}),
        ("/v1/chat/completions", {"input": "A"}),
    ]:
        for extra in (
            {"n_predict": -2},
            {"n_predict": True},
            {"max_tokens": 1.5},
            {"seed": -2},
            {"seed": 4294967296},
            {"seed": "0"},
            {"stop": [""]},
            {"stop": [1]},
            {"stop_token_ids": [-1]},
            {"stop_token_ids": [151900]},
            {"top_p": 0},
            {"min_p": 2},
            {"repeat_penalty": 0},
            {"repeat_last_n": -1},
            {"temperature": "1"},
            {"grammar": ""},
            {"frequency_penalty": 0},
            {"n": 1},
            {"generation_contract": "serving"},
            {"stream": "true"},
            {"image_path": "unused.png"},
        ):
            f.plan()
            f.bad(path, {**content, "stream": True, **extra})
            assert not f.events("prefill"), extra
    for messages in (
        [{"role": "tool", "content": "A"}],
        [{"role": "system", "content": "A"}],
    ):
        f.plan()
        f.bad("/v1/chat/completions", {"messages": messages, "stream": True})
        assert not f.events("prefill")
    for failure, expected in [("prefill", 500), ("logits", 500)]:
        for stream in (False, True):
            f.plan(failure=failure)
            f.bad(
                "/completion",
                {"prompt": "A", "n_predict": 3, "stream": stream},
                expected,
            )
            assert len(f.events("reset")) == 2
            f.plan()
            assert (
                f.ok("/completion", {"prompt": "A", "n_predict": 1})["content"]
                == "A"
            )
    f.plan(failure="decode")
    status, raw = f.request(
        "/completion", {"prompt": "A", "n_predict": 3, "stream": True}
    )
    assert (
        status == 200 and raw.count("event: error") == 1 and "[DONE]" not in raw
    )
    assert len(f.events("reset")) == 2
    f.plan()
    assert (
        f.ok("/completion", {"prompt": "A", "n_predict": 1})["content"] == "A"
    )
    # A TCP reset is observed on a later write; cancellation is cooperative.
    f.plan([[[32, 10]]], delay_ms=40)
    conn = http.client.HTTPConnection("127.0.0.1", f.port, timeout=10)
    conn.request(
        "POST",
        "/completion",
        json.dumps({"prompt": "A", "n_predict": -1, "stream": True}),
    )
    response = conn.getresponse()
    assert response.readline().startswith(b"data:")
    response.close()
    conn.close()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and len(f.events("reset")) < 2:
        time.sleep(0.02)
    assert len(f.events("reset")) == 2, f.trace.read_text()
    assert len(f.events("decode")) < 61
    f.plan()
    assert (
        f.ok("/completion", {"prompt": "A", "n_predict": 1})["content"] == "A"
    )
    # Concurrent HTTP calls share the production session safely.
    f.plan()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _: f.ok("/completion", {"prompt": "A", "n_predict": 2}),
                range(4),
            )
        )
    assert all(r["content"] == "AB" for r in results)
    assert len({r["id"] for r in results}) == 4


def main():
    server, pack, plugin, vocab, template, directory = sys.argv[1:]
    f = Fixture(server, pack, plugin, vocab, template, directory)
    try:
        completion_checks(f)
        sampling_checks(f)
        chat_checks(f)
        failure_checks(f)
    finally:
        f.close()
    # Template capabilities and template-supplied stops reflect each load.
    f = Fixture(server, pack, plugin, vocab, "", directory + "-no-template")
    try:
        f.plan()
        f.bad("/v1/chat/completions", {"input": "A", "stream": True})
        assert not f.events("prefill")
        assert (
            f.ok("/completion", {"prompt": "A", "n_predict": 1})["content"]
            == "A"
        )
    finally:
        f.close()
    custom = pathlib.Path(directory) / "custom-template.json"
    data = json.loads(pathlib.Path(template).read_text())
    data["stop_token_ids"] = [33]
    data["stop_tokens"] = ["CD"]
    custom.write_text(json.dumps(data))
    f = Fixture(
        server, pack, plugin, vocab, str(custom), directory + "-custom-template"
    )
    try:
        f.plan()
        result = f.ok("/completion", {"prompt": "A", "n_predict": 8})
        assert (
            result["content"] == "A"
            and result["usage"]["completion_tokens"] == 2
        )
        f.plan([[[34, 10]], [[35, 10]]])
        result = f.ok("/v1/chat/completions", {"input": "A", "n_predict": 8})
        assert result["choices"][0]["message"]["content"] == ""
        assert result["usage"]["completion_tokens"] == 2
    finally:
        f.close()
    print(
        "DeepSeek production HTTP integration tests passed (scripted execution)"
    )


if __name__ == "__main__":
    main()
