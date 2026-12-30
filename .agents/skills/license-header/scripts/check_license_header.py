#!/usr/bin/env python3
# ===- check_license_header.py - Check and align license headers ----------===//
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
#
# Usage: check_license_header.py [--fix] <file>...
#
# Checks the headers of the given files against ../SKILL.md. --fix fills the
# first line and the rules up to 80 columns; the rest is only reported. It
# changes a file only if its first line names a file and the license follows.
# Files of other types, and symbolic links, are skipped. Exit code 1:
# something is left to correct. Test: tests/Python/test_license_header.py.
#
# ===----------------------------------------------------------------------===//

import argparse
import os
import re
import sys

WIDTH = 80
END = "===//"
LICENSE = [
    "",
    'Licensed under the Apache License, Version 2.0 (the "License");',
    "you may not use this file except in compliance with the License.",
    "You may obtain a copy of the License at",
    "",
    "    http://www.apache.org/licenses/LICENSE-2.0",
    "",
    "Unless required by applicable law or agreed to in writing, software",
    'distributed under the License is distributed on an "AS IS" BASIS,',
    "WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.",
    "See the License for the specific language governing permissions and",
    "limitations under the License.",
    "",
]
SLASHES = (".c", ".cc", ".cpp", ".h", ".hpp", ".td", ".mlir")
HASHES = (".py", ".sh", ".cmake")
REQUIRED = (".c", ".cc", ".cpp", ".h", ".hpp", ".td", ".py")
# A first line, also a misaligned one: "//===- x.cpp - Some text --===//". It
# names a file; any other text between the dashes may be a comment.
TITLE = re.compile(
    r"(?://|#+) ?=+-+ ?([\w.+-]*\w\.\w+(?: \S.*?)??)[ -]*=*(?://|#)?\s*"
)
RULE = re.compile(r"(?://|#+) ?=+-{3,}=*(?://|#)?\s*")
# PEP 263: "# coding: utf-8", "# -*- coding: utf-8 -*-"
ENCODING = re.compile(r"[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+")


def comment_of(path):
    """The comment sign and what stands before "===", or None."""
    name = os.path.basename(path)
    if name.endswith(SLASHES):
        return "//", "//"
    if name.endswith(HASHES) or name == "CMakeLists.txt":
        return "#", "# "
    return None


def title_line(start, text):
    """The aligned first line, or None if `text` is too long. An editor mode
    ("-*- C++ -*-") stays at the end."""
    mode = re.search(r"-\*- (.*) -\*-?$", text)
    tail = (f"-*- {mode[1]} -*-" if mode else "") + END
    if mode:
        text = text[: mode.start()].rstrip(" -")
    head = f"{start}===- {text} "
    dashes = WIDTH - len(head) - len(tail)
    return head + "-" * dashes + tail if dashes >= 1 else None


def in_tests(path):
    """Whether a directory between the root of the repository and the file is
    called "tests". Without a repository: as the path was given."""
    directory = os.path.dirname(os.path.abspath(path))
    root = directory
    while not os.path.exists(os.path.join(root, ".git")):
        if root == os.path.dirname(root):
            return "tests" in os.path.dirname(path).split(os.sep)
        root = os.path.dirname(root)
    return "tests" in os.path.relpath(directory, root).split(os.sep)


def check(path, lines):
    """Aligns `lines` in place; returns (what it aligned, what is left)."""
    comment, start = comment_of(path)
    name = os.path.basename(path)
    rule = start + "===" + "-" * (WIDTH - len(start) - 3 - len(END)) + END
    aligned, left = [], []
    at = 0
    if lines and lines[0].startswith("#!"):
        at = 1
    if name.endswith(".py") and at < len(lines) and ENCODING.match(lines[at]):
        at += 1
    end = at
    while end < len(lines) and lines[end].startswith(comment):
        end += 1
    licensed = any("Licensed under" in line for line in lines[at:end])
    titled = (
        at < end
        and not RULE.fullmatch(lines[at])
        and TITLE.fullmatch(lines[at])
    )
    if not licensed or not titled:
        if licensed:
            left.append((at + 1, "no first line with the name of the file"))
        elif titled or (
            name.endswith(REQUIRED) and lines and not in_tests(path)
        ):
            left.append((at + 1, "no license header"))
        return aligned, left

    text = titled[1]
    want = title_line(start, text)
    if want is None:
        left.append((at + 1, "the description is too long: shorten it"))
    elif want != lines[at]:
        aligned.append((at + 1, f"first line has {len(lines[at])} columns"))
        lines[at] = want
    if text.split()[0] != name:
        left.append((at + 1, f"names {text.split()[0]}, not {name}"))

    for i, words in enumerate(LICENSE, at + 1):
        if i >= len(lines) or lines[i] != f"{comment} {words}".rstrip():
            left.append((i + 1, "not the license text of the skill"))
            break
    else:
        after = at + 1 + len(LICENSE)
        if after >= end or not RULE.fullmatch(lines[after]):
            left.append((after + 1, "no rule after the license"))

    # The rules and the description, up to the end of the comment.
    for i in range(at + 1, end):
        line = lines[i]
        if RULE.fullmatch(line):
            if line != rule:
                aligned.append((i + 1, f"rule has {len(line)} columns"))
                lines[i] = rule
        elif len(line) > WIDTH and " " in line[len(comment) :].strip():
            left.append((i + 1, f"{len(line)} columns: wrap the comment"))
    return aligned, left


def main():
    p = argparse.ArgumentParser(description="Check license headers")
    p.add_argument("--fix", action="store_true", help="align the lines")
    p.add_argument("files", nargs="+")
    args = p.parse_args()
    bad = False
    for path in args.files:
        if not comment_of(path) or os.path.islink(path):
            continue
        # newline="": the line ends stay as they are, also mixed ones.
        how = {"encoding": "utf-8", "errors": "surrogateescape", "newline": ""}
        with open(path, **how) as f:
            whole = f.readlines()
        lines = [line.rstrip("\r\n") for line in whole]
        ends = [line[len(line.rstrip("\r\n")) :] for line in whole]
        aligned, left = check(path, lines)
        if args.fix and aligned:
            with open(path, "w", **how) as f:
                f.writelines(a + b for a, b in zip(lines, ends))
            print(f"{path}: aligned {len(aligned)} line(s)")
            aligned = []
        for line, what in sorted(aligned + left):
            print(f"{path}:{line}: {what}")
            bad = True
    return int(bad)


if __name__ == "__main__":
    sys.exit(main())
