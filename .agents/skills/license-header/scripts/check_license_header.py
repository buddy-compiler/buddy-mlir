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
# first line and the rules up to 80 columns; the rest is only reported. Files
# of other types, and symbolic links, are skipped. Exit code 1: something is
# left to correct.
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
    "",
][:-1]
SLASHES = (".c", ".cc", ".cpp", ".h", ".hpp", ".td", ".mlir")
HASHES = (".py", ".sh", ".cmake")
REQUIRED = (".c", ".cc", ".cpp", ".h", ".hpp", ".td", ".py")
# A first line or a rule, also a misaligned one: "//===- x.cpp - X --===//"
TITLE = re.compile(r"(?://|#+) ?=+-+ ?(\S.*?)[ -]*=*(?://|#)?\s*")
RULE = re.compile(r"(?://|#+) ?=+-{3,}=*(?://|#)?\s*")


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


def check(path, lines):
    """Aligns `lines` in place; returns (what it aligned, what is left)."""
    comment, start = comment_of(path)
    name = os.path.basename(path)
    rule = start + "===" + "-" * (WIDTH - len(start) - 3 - len(END)) + END
    aligned, left = [], []
    # after "#!..." and an encoding line
    at = 0
    while at < len(lines) and re.match(r"#!|# -\*-", lines[at]):
        at += 1
    if at == len(lines) or not TITLE.fullmatch(lines[at]):
        in_tests = "tests" in os.path.abspath(path).split(os.sep)
        if name.endswith(REQUIRED) and lines and not in_tests:
            left.append((at + 1, "no license header"))
        return aligned, left

    text = TITLE.fullmatch(lines[at])[1]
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
        end = at + 1 + len(LICENSE)
        if end >= len(lines) or not RULE.fullmatch(lines[end]):
            left.append((end + 1, "no rule after the license"))

    # The rules and the description, up to the end of the comment.
    for i in range(at + 1, len(lines)):
        line = lines[i]
        if not line.startswith(comment):
            break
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
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        lines = text.split("\n")
        aligned, left = check(path, lines)
        if args.fix and aligned:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write("\n".join(lines))
            print(f"{path}: aligned {len(aligned)} line(s)")
            aligned = []
        for line, what in sorted(aligned + left):
            print(f"{path}:{line}: {what}")
            bad = True
    return int(bad)


if __name__ == "__main__":
    sys.exit(main())
