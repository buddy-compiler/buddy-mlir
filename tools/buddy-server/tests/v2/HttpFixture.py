#!/usr/bin/env python3
# ===- HttpFixture.py - Local server and RAX fixture -------===//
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
import os
import shutil
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

MODEL = "fake_model"
COMPLETIONS = "/v1/completions"
CHAT = "/v1/chat/completions"
CAPS = f"/v1/models/{MODEL}/capabilities"


SPEC = {
    "input": ["text", "image"],
    "streaming": True,
    "parameters": {
        "temperature": {},
        "top_p": {},
        "seed": {},
        "stop": {},
        "max_new_tokens": {"maximum": 32},
        "top_k": {"maximum": 100},
        "min_p": {},
        "repeat_penalty": {},
        "repeat_last_n": {},
        "stop_token_ids": {},
        "future": {},
    },
    "extensions": {
        "id": {"type": "integer"},
        "tune": {"type": "number", "minimum": 0},
        "mode": {"type": "string", "enum": ["x", "y"]},
    },
}
DESCRIPTION = {
    "operations": {
        "buddy.completion@1": SPEC,
        "buddy.chat@1": SPEC,
        "buddy.chat@2": {},
        "buddy.status@1": {},
    }
}
USAGE = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Host:
    def __init__(self, process, port, directory=None):
        self.process = process
        self.port = port
        self.directory = directory

    @contextmanager
    def connect(self, path, data=None, method=None):
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.port, timeout=6
        )
        try:
            if data is not None and not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode()
            connection.request(
                method or ("GET" if data is None else "POST"),
                path,
                data,
                {"Content-Type": "application/json"},
            )
            with connection.getresponse() as response:
                yield response
        finally:
            connection.close()

    def get_json(self, path, data=None, method=None, status=200):
        with self.connect(path, data, method) as response:
            assert response.headers.get_content_type() == "application/json"
            result = json.load(response)
            assert response.status == status, (
                path,
                data,
                response.status,
                result,
            )
            return result

    def wait(self, check):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise AssertionError(self.process.stderr.read())
            if check():
                return
            time.sleep(0.01)
        raise TimeoutError(f"Timed out waiting for {check}")

    def ready(self):
        def health():
            try:
                with self.connect("/health") as response:
                    return (
                        response.status == 200
                        and json.load(response)["status"] == "ok"
                    )
            except OSError:
                return False

        self.wait(health)

    def signal(self, name):
        (self.directory / name).touch()

    def expect(self, name):
        self.wait((self.directory / name).exists)

    def records(self, name="calls"):
        path = self.directory / name
        return (
            [json.loads(line) for line in path.read_text().splitlines()]
            if path.exists()
            else []
        )


@contextmanager
def running(command, env=None, directory=None):
    port = free_port()
    with subprocess.Popen(
        [*command, "--port", str(port)],
        env=env,
        text=True,
        stderr=subprocess.PIPE,
    ) as process:
        try:
            yield Host(process, port, directory)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)


@contextmanager
def fixture(
    args,
    *options,
    description=DESCRIPTION,
    ready=True,
    unnamed=False,
    gated=False,
):
    server, source, plugin = args
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        manifest = directory / "service.rax"
        raw = Path(source).read_bytes()
        if unnamed:
            assert raw.count(b"model_name") == 1
            raw = raw.replace(b"model_name", b"unused_key")
        manifest.write_bytes(raw)
        shutil.copyfile(plugin, directory / "service.so")
        env = dict(os.environ, BUDDY_HTTP_TEST_DIR=temporary)
        if description is not None:
            (directory / "description").write_text(json.dumps(description))
        if gated:
            (directory / "gate").touch()
        command = [server, "--abi-version", "2", "--model", manifest, *options]
        with running(command, env, directory) as host:
            if ready:
                host.ready()
            yield host
