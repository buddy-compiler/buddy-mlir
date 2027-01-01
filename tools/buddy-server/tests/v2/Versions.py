#!/usr/bin/env python3
# ===- Versions.py - Deployment selection and V1 regression -------===//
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

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

from BuddyServerServiceIntegrationTest import request, stop, wait_until_ready


def check(server, manifest, plugin, version, expected, broken=False):
    shutil.copyfile(plugin, manifest.parent / "service.so")
    command = [server, "--model", str(manifest)]
    if version:
        command += ["--abi-version", str(version)]
    env = os.environ.copy()
    if broken:
        env["BUDDY_TEST_BROKEN_V2"] = "1"
    print(Path(plugin).name, version or "default", expected)
    if expected == "http":
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        process = subprocess.Popen(
            command + ["--port", str(port)],
            env=env,
            text=True,
            stderr=subprocess.PIPE,
        )
        try:
            wait_until_ready(process, port)
            code, body = request(
                port, "/completion", {"prompt": "hello", "max_tokens": 1}
            )
            assert code == 200 and body["content"] == "fake completion", body
        finally:
            stop(process)
        return

    result = subprocess.run(
        command, env=env, capture_output=True, text=True, timeout=8
    )
    if expected == "inspect":
        assert result.returncode == 0, result.stderr
        assert "buddy.completion@1" in json.loads(result.stdout)["operations"]
    else:
        assert result.returncode > 0 and expected in result.stderr, result


def check_utf8(server, manifest, plugin):
    shutil.copyfile(plugin, manifest.parent / "service.so")

    def inspect(path, *args):
        return subprocess.run(
            [server, "--abi-version", "2", "--model", path, *args],
            capture_output=True,
            timeout=8,
        )

    def rejected(result, field):
        # A negative return code means the process died from a signal.
        assert result.returncode == 1 and not result.stdout, result
        assert b"UTF-8" in result.stderr and field in result.stderr, result

    valid = inspect(manifest, "--chat-template", "模板", "--model-type", "模型")
    assert valid.returncode == 0 and json.loads(valid.stdout)["operations"], (
        valid
    )
    rejected(inspect(manifest, "--chat-template", b"\xff"), b"--chat-template")
    rejected(inspect(manifest, "--model-type", b"\xfe"), b"--model-type")
    rejected(inspect(os.fsencode(manifest) + b"\xff"), b"--model")

    # Change one byte without disturbing offsets in the fixture FlatBuffer.
    original = manifest.read_bytes()
    damaged = manifest.with_name("invalid.rax")
    for text, field in (
        (b"file:model.so", b"model_so_path"),
        (b"file:service.so", b"model_library"),
        (b"model_name", b"attribute key"),
        (b"fake_model", b"attribute value"),
    ):
        assert original.count(text) == 1
        damaged.write_bytes(original.replace(text, text[:-1] + b"\xff"))
        rejected(inspect(damaged), field)


def main(server, source, v1, v2, dual, malformed, legacy):
    with tempfile.TemporaryDirectory() as directory:
        manifest = Path(directory) / "service.rax"
        shutil.copyfile(source, manifest)
        for version in (None, 1, 2):
            select_v2 = version == 2
            for plugin, first, second, fault in (
                (v1, "http", "missing buddy_server_model_descriptor_v2", False),
                (v2, "--abi-version 2", "inspect", False),
                (dual, "http", "inspect", False),
                (dual, "http", "invalid V2 descriptor", True),
                (malformed, "structSize is too small", "inspect", False),
                (legacy, "legacy server ABI", "legacy server ABI", False),
            ):
                check(
                    server,
                    manifest,
                    plugin,
                    version,
                    second if select_v2 else first,
                    fault,
                )
        check(server, manifest, dual, 3, "--abi-version")
        check_utf8(server, manifest, v2)


if __name__ == "__main__":
    main(*sys.argv[1:])
