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

"""Optional smoke test: requires a real, rebuilt DeepSeek model RAX and weights.

Usage: python test.py SERVER REAL_RAX CHAT_TEMPLATE OUTPUT_JSON
This is deliberately separate from the scripted default CTest fixtures.
"""

import http.client
import json
import pathlib
import socket
import subprocess
import sys
import time


def main():
    server, rax, template, output = sys.argv[1:]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    output = pathlib.Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    evidence = []

    def request(path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        try:
            conn.request(
                "GET" if body is None else "POST",
                path,
                None if body is None else json.dumps(body),
                {"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            raw = response.read().decode("utf-8")
            assert response.status == 200, (response.status, raw)
            is_stream = response.getheader("Content-Type", "").startswith(
                "text/event-stream"
            )
            result = raw if is_stream else json.loads(raw)
            evidence.append({"path": path, "request": body, "response": result})
            output.write_text(
                json.dumps(evidence, ensure_ascii=False, indent=2)
            )
            return result
        finally:
            conn.close()

    with output.with_suffix(".log").open("w") as log:
        process = subprocess.Popen(
            [
                server,
                "--model",
                rax,
                "--chat-template",
                template,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            stdout=log,
            stderr=log,
        )
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                assert process.poll() is None, "real model server exited"
                try:
                    if request("/health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.1)
            else:
                raise AssertionError("real model did not load")
            zero = request("/completion", {"prompt": "A", "n_predict": 0})
            assert zero["content"] == "" and zero["stop_reason"] == "length"
            assert zero["usage"] == {
                "prompt_tokens": 2,
                "completion_tokens": 0,
                "total_tokens": 2,
            }
            one = request(
                "/completion",
                {"prompt": "A", "max_tokens": 1, "temperature": 0},
            )
            assert one["usage"]["completion_tokens"] == 1
            assert one["timings"]["tokens_per_second"] == 0
            for path, prompt in [
                ("/completion", {"prompt": "The answer is"}),
                ("/v1/chat/completions", {"input": "What is 2+2?"}),
            ]:
                body = {**prompt, "n_predict": 4, "temperature": 0, "seed": 0}
                normal = request(path, body)
                raw = request(path, {**body, "stream": True})
                blocks = [
                    line[6:]
                    for line in raw.splitlines()
                    if line.startswith("data: ")
                ]
                assert blocks.count("[DONE]") == 1 and blocks[-1] == "[DONE]"
                chunks = [json.loads(line) for line in blocks[:-1]]
                if path == "/completion":
                    text = "".join(chunk["content"] for chunk in chunks)
                    assert text == normal["content"]
                    assert chunks[-1]["usage"] == normal["usage"]
                    assert chunks[-1]["stop_reason"] == normal["stop_reason"]
                else:
                    text = "".join(
                        chunk["choices"][0]["delta"].get("content", "")
                        for chunk in chunks
                    )
                    assert text == normal["choices"][0]["message"]["content"]
                    assert chunks[0]["choices"][0]["delta"] == {
                        "role": "assistant"
                    }
                    assert (
                        chunks[-1]["choices"][0]["finish_reason"]
                        == normal["choices"][0]["finish_reason"]
                    )
                assert 1 <= normal["usage"]["completion_tokens"] <= 4
            seeded = {
                "input": "What is 2+2?",
                "n_predict": 4,
                "temperature": 0.8,
                "seed": 0,
            }
            first = request("/v1/chat/completions", seeded)
            second = request("/v1/chat/completions", seeded)
            assert (
                first["choices"] == second["choices"]
                and first["usage"] == second["usage"]
            )
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
    print(
        "Real-weight DeepSeek HTTP smoke test passed; no accuracy benchmark claimed"
    )


if __name__ == "__main__":
    main()
