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

import errno
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from BuddyServerServiceIntegrationTest import request, wait_until_ready
from HttpFixture import fixture, free_port, running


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
        with running(command, env) as host:
            if version == 2:
                verify_v2(host)
            else:
                verify_v1(host)
        return
    command += ["--port", str(free_port())]
    result = subprocess.run(
        command, env=env, capture_output=True, text=True, timeout=8
    )
    assert result.returncode > 0 and expected in result.stderr, result


def verify_v1(host):
    wait_until_ready(host.process, host.port)
    code, body = request(
        host.port, "/completion", {"prompt": "hello", "max_tokens": 1}
    )
    assert code == 200 and body["content"] == "fake completion", body


def verify_v2(host, name="fake_model"):
    host.ready()
    status, data = request(host.port, "/v1/models")
    assert status == 200 and data["data"][0]["id"] == name, data
    status, data = request(
        host.port, "/v1/completions", {"model": name, "prompt": "hello"}
    )
    assert status == 200 and data["choices"][0]["text"] == "hello", data


def inject(host, fault, error, count=1):
    fault.write_text(f"{error} {count}")
    # Wake a listener that is already inside the real accept().
    with socket.create_connection(("127.0.0.1", host.port), timeout=3):
        pass
    host.wait(lambda: not fault.exists())


def check_recovery(host, fault, verify):
    host.ready()
    for error, count in [
        (errno.EPROTO, 1),
        (errno.ENOBUFS, 1),
        (errno.EMFILE, 1),
        (errno.ENFILE, 1),
        (errno.ENOMEM, 1),
        (errno.EMFILE, 5),
    ]:
        print(verify.__name__, errno.errorcode[error], count)
        with socket.create_connection(
            ("127.0.0.1", host.port), timeout=3
        ) as pending:
            pending.sendall(b"GET /health HTTP/1.1\r\n")
            # A later request proves the pending connection was accepted.
            host.get_json("/health")
            start = time.monotonic()
            inject(host, fault, error, count)
            pending.sendall(b"\r\n")
            with pending.makefile("rb") as reader:
                assert reader.readline().startswith(b"HTTP/1.1 200")
        verify(host)
        if count > 1:
            # Five consecutive failures must not result in a tight loop.
            assert time.monotonic() - start >= 0.1


def check_accept(server, manifest, v1, v2, http_plugin):
    fault = manifest.parent / "fault"
    with patch.dict(os.environ, BUDDY_TEST_ACCEPT_FAULT=str(fault)):
        for plugin, options, verify in [
            (v1, [], verify_v1),
            (v2, ["--abi-version", "2"], verify_v2),
        ]:
            shutil.copyfile(plugin, manifest.parent / "service.so")
            with running([server, "--model", manifest, *options]) as host:
                check_recovery(host, fault, verify)

        # A load failure must stop the retry loop and drain incomplete reads.
        with fixture(
            (server, manifest, http_plugin),
            description={},
            gated=True,
            ready=False,
        ) as host:
            host.expect("open")
            with socket.create_connection(
                ("127.0.0.1", host.port), timeout=3
            ) as pending:
                pending.sendall(b"GET /health HTTP/1.1\r\n")
                host.get_json("/health", status=503)
                inject(host, fault, errno.ENOMEM, 1000)
                host.signal("load")
                assert host.process.wait(timeout=4) == 1
                assert pending.recv(1) == b""
            assert host.records("closed") == [True]
            assert "missing operations" in host.process.stderr.read()


def check_utf8(server, manifest, plugin):
    shutil.copyfile(plugin, manifest.parent / "service.so")

    def failed_start(path, *args):
        return subprocess.run(
            [
                server,
                "--abi-version",
                "2",
                "--model",
                path,
                "--port",
                str(free_port()),
                *args,
            ],
            capture_output=True,
            timeout=8,
        )

    def rejected(result, field):
        # A negative return code means the process died from a signal.
        assert result.returncode == 1 and not result.stdout, result
        assert b"UTF-8" in result.stderr and field in result.stderr, result

    with running(
        [
            server,
            "--abi-version",
            "2",
            "--model",
            manifest,
            "--chat-template",
            "模板",
            "--model-type",
            "模型",
        ]
    ) as host:
        verify_v2(host, "模型")
    rejected(
        failed_start(manifest, "--chat-template", b"\xff"), b"--chat-template"
    )
    rejected(failed_start(manifest, "--model-type", b"\xfe"), b"--model-type")
    rejected(failed_start(os.fsencode(manifest) + b"\xff"), b"--model")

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
        rejected(failed_start(damaged), field)


def main(server, source, v1, v2, dual, malformed, legacy, *accept_args):
    with tempfile.TemporaryDirectory() as directory:
        manifest = Path(directory) / "service.rax"
        shutil.copyfile(source, manifest)
        for version in (None, 1, 2):
            select_v2 = version == 2
            for plugin, first, second, fault in (
                (v1, "http", "missing buddy_server_model_descriptor_v2", False),
                (v2, "--abi-version 2", "http", False),
                (dual, "http", "http", False),
                (dual, "http", "invalid V2 descriptor", True),
                (malformed, "structSize is too small", "http", False),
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
        if accept_args:
            server, http_plugin = accept_args
            check_accept(server, manifest, v1, v2, http_plugin)


if __name__ == "__main__":
    main(*sys.argv[1:])
