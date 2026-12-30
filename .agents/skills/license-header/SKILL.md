---
name: license-header
description: Format of the license header at the top of Buddy-MLIR source files (C/C++, TableGen, Python, shell, CMake, MLIR) - the 80-column first line, the license text, the closing rule - with a script that checks and aligns it. Use when creating or renaming a source file, changing its header, or before committing new files.
---

# License header

The first line and the rules are **exactly 80 columns** wide, comment sign and
`===//` included. Never count the dashes by hand: write the text and let the
script fill the lines.

```bash
S=.agents/skills/license-header/scripts/check_license_header.py
python3 $S --fix <new or changed files>   # aligns, reports the rest
python3 $S <new or changed files>         # must print nothing
```

`--fix` changes a file only if its first line names a file and the license
follows; it reports what it does not recognize and leaves it alone.

Run it on the files of your change only; many old files differ from this
format, and aligning them does not belong in an unrelated PR.

## C, C++, TableGen, MLIR

```cpp
//===- LtxPicture.h - The first frame of LTX-Video from a picture ---------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// What the file is for, wrapped at 80 columns.
//
//===----------------------------------------------------------------------===//
```

## Python, shell, CMake

`#` and one space before `===`; the line still ends with `===//`. The header
follows `#!/usr/bin/env ...` if there is one.

```python
# ===- import_ltx_video.py - LTX-Video importer ---------------------------===//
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
# What the file is for, wrapped at 80 columns.
#
# ===----------------------------------------------------------------------===//
```

## Rules

- First line: `===- <file name> - <short description> ---...---===//`. The
  name is that of the file: change it when the file is renamed.
- A description that does not fit is shortened, not wrapped and not allowed
  to push the line past 80 columns. Without a description:
  `===- <file name> ---...---===//`.
- The license text is copied in full, not shortened or reworded.
- The description block after the license, with its own closing rule, is
  optional. Neither clang-format nor ruff wraps it.
- New C, C++, TableGen and Python files have a header. Shell scripts, CMake
  and MLIR files may have one, in this format. Tests under a `tests/`
  directory, JSON and Markdown need none.
