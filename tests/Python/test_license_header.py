# RUN: %PYTHON %s

# check_license_header.py of the license-header skill: what it reports, and
# that --fix changes the alignment of a header and nothing else.

import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
SCRIPTS = os.path.join(ROOT, ".agents/skills/license-header/scripts")
SCRIPT = os.path.join(SCRIPTS, "check_license_header.py")
sys.path.insert(0, SCRIPTS)
from check_license_header import LICENSE  # noqa: E402

RULE = "//===" + "-" * 70 + "===//"


def title(name, dashes=None, text="Text", mode=""):
    head = f"//===- {name} - {text} "
    if dashes is None:
        dashes = 80 - len(head) - len(mode) - 5
    return head + "-" * dashes + mode + "===//"


def header(name, first=None, rule=RULE):
    text = [f"// {line}".rstrip() for line in LICENSE]
    return "\n".join([first or title(name), *text, rule, "", "int x;", ""])


def python(text):
    """The header of a C++ file as that of a Python file."""
    text = text.replace("int x;", "x = 1")
    lines = [
        line.replace("//", "# " if line.startswith("//===") else "#", 1)
        for line in text.split("\n")
    ]
    return "\n".join(lines)


class LicenseHeader(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        # In a repository below a directory called "tests".
        self.root = os.path.join(directory.name, "tests", "repo")
        os.makedirs(os.path.join(self.root, ".git"))

    def write(self, name, text):
        path = os.path.join(self.root, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(text.encode() if isinstance(text, str) else text)
        return path

    def run_script(self, *args):
        r = subprocess.run(
            [sys.executable, SCRIPT, *args], capture_output=True, text=True
        )
        self.assertEqual(r.stderr, "")
        return r.returncode, r.stdout

    def fix(self, name, text):
        """(exit code, output, the file after it); a second run changes
        nothing."""
        path = self.write(name, text)
        code, out = self.run_script("--fix", path)
        with open(path, "rb") as f:
            after = f.read()
        self.assertNotIn("aligned", self.run_script("--fix", path)[1])
        with open(path, "rb") as f:
            self.assertEqual(f.read(), after)
        return code, out, after.decode(errors="surrogateescape")

    def assert_kept(self, name, text, message=None):
        """--fix does not change the file and reports `message` or nothing."""
        code, out, after = self.fix(name, text)
        self.assertEqual(after, text)
        self.assertEqual(code, int(message is not None), out)
        self.assertIn(message or "", out)
        if message is None:
            self.assertEqual(out, "")

    def test_good(self):
        self.assert_kept("x.cpp", header("x.cpp"))
        self.assert_kept("x.py", python(header("x.py")))

    def test_aligned(self):
        good = header("x.cpp")
        for change in (-20, -1, 1):
            dashes = title("x.cpp").count("-") - 2 + change
            bad = header("x.cpp", title("x.cpp", dashes), RULE[:-6] + "===//")
            path = self.write("x.cpp", bad)
            code, out = self.run_script(path)
            self.assertEqual(code, 1)
            self.assertIn(f"first line has {80 + change} columns", out)
            self.assertIn("rule has 79 columns", out)
            self.assertEqual(self.fix("x.cpp", bad)[::2], (0, good))

    def test_editor_mode(self):
        mode = "*- C++ -*-"
        good = header("x.h", title("x.h", mode=mode))
        self.assert_kept("x.h", good)
        bad = header("x.h", title("x.h", 9, mode=mode))
        self.assertEqual(self.fix("x.h", bad)[::2], (0, good))

    def test_no_description(self):
        first = "//===- x.cpp " + "-" * 62 + "===//"
        self.assert_kept("x.cpp", header("x.cpp", first))
        for bad in ("//===- x.cpp ---===//", "//====--- x.cpp ----====//"):
            self.assertEqual(
                self.fix("x.cpp", header("x.cpp", bad))[::2],
                (0, header("x.cpp", first)),
            )

    def test_other_comments(self):
        for line in (
            RULE,
            RULE[:40],
            "//===- Helpers ---===//",
            "//===----- Part 1.5 -----===//",
            "// -----",
        ):
            text = f"{line}\n// Text.\n{line}\nfunc.func @f()\n"
            self.assert_kept("x.mlir", text)
            self.assert_kept("x.cpp", text, "no license header")
            shell = text.replace("//", "#")
            self.assert_kept("x.sh", shell)
            self.assert_kept("CMakeLists.txt", shell)
        # The name of a file, but no license below it.
        self.assert_kept(
            "x.sh", "# ===- x.sh ---===//\n# Text.\n", "no license header"
        )
        # A license, but another first line.
        self.assert_kept("x.cpp", header("x.cpp", RULE), "no first line")

    def test_reported(self):
        self.assert_kept("y.cpp", header("x.cpp"), "names x.cpp, not y.cpp")
        for line in ("Unless required", "limitations under"):
            text = header("x.cpp").replace(line, "Text")
            self.assert_kept("x.cpp", text, "not the license text")
        long = header("x.cpp", title("x.cpp", 3, "long " * 14 + "text"))
        self.assert_kept("x.cpp", long, "too long")
        self.assert_kept("x.cpp", "int x;\n", "no license header")
        self.assert_kept("x.cpp", "")

    def test_line_ends(self):
        good = header("x.cpp")
        bad = header("x.cpp", title("x.cpp", 9))
        for text in (good, good[:-1]):
            self.assert_kept("x.cpp", text.replace("\n", "\r\n"))
        code, _, after = self.fix("x.cpp", bad.replace("\n", "\r\n"))
        self.assertEqual((code, after), (0, good.replace("\n", "\r\n")))
        # Characters that str.splitlines() takes for the end of a line, and
        # bytes that are not UTF-8.
        rest = "// \x0c \u2028 \x85\r\n// a\n".encode() + b"// \xff\n"
        path = self.write("x.cpp", bad.encode() + rest)
        self.assertEqual(self.run_script("--fix", path)[0], 0)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), good.encode() + rest)

    def test_first_lines(self):
        good = python(header("x.py"))
        for before in (
            "#!/usr/bin/env python3\n",
            "# coding: utf-8\n",
            "# -*- coding: utf-8 -*-\n",
            "#!/usr/bin/env python3\n# vim: set fileencoding=utf-8 :\n",
        ):
            self.assert_kept("x.py", before + good)

    def test_tests_directory(self):
        self.assert_kept("tests/Runtime/x.cpp", "int x;\n")
        self.assert_kept("models/m/tests/x.py", "x = 1\n")
        self.assert_kept("src/x.cpp", "int x;\n", "no license header")

    def test_symbolic_link(self):
        bad = header("x.cpp", title("x.cpp", 9))
        path = self.write("x.cpp", bad)
        link = os.path.join(self.root, "y.cpp")
        os.symlink(path, link)
        self.assertEqual(self.run_script("--fix", link), (0, ""))
        with open(path) as f:
            self.assertEqual(f.read(), bad)


if __name__ == "__main__":
    unittest.main()
