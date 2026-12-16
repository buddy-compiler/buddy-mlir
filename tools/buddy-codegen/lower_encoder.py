#!/usr/bin/env python3
# ===- lower_encoder.py - Compile fused FP16 encoder graphs ---------------===//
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
import sys
from pathlib import Path

from compile_pipeline import build_stages, run_pipeline
from gen_config import derive_encoder_optimizations


def main():
    opt, llvm, src, obj, threads, *attrs = sys.argv[1:]
    threads = int(threads)
    spec = json.loads(Path(os.environ["BUDDY_MODEL_SPEC"]).read_text())
    prefill = derive_encoder_optimizations(spec)
    if threads != spec["num_threads"]:
        raise ValueError("Encoder thread count does not match the spec")
    stages = build_stages(
        "subgraph", threads, " ".join(attrs), "f16", prefill=prefill
    )
    run_pipeline(stages, src, obj, opt, llvm)


if __name__ == "__main__":
    main()
