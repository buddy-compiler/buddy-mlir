# RUN: %PYTHON %s buddy-opt 2>&1 | FileCheck %s
#
# "prefill_xsai_ame" (gen_config.derive_prefill_xsai_ame) in compile_pipeline:
# the matmul of the prefill subgraph run on the XSAI matrix unit, those of
# decode stay on RVV.

import os
import subprocess
import sys

sys.path.insert(
    0, os.path.join(os.environ["BUDDY_SRC_ROOT"], "tools", "buddy-codegen")
)
import compile_pipeline  # noqa: E402

RISCV = "-mtriple=riscv64-unknown-linux-gnu -mattr=+m,+d,+v,+zfh,+zvfh"
PREFILL = {"xsai_ame": True}


def stages(pipeline_type, llc_attrs=RISCV):
    return compile_pipeline.build_stages(
        pipeline_type,
        num_threads=1,
        llc_attrs=llc_attrs,
        variant="f16",
        prefill=PREFILL,
    )


def xsai_args(pipeline_type):
    return [
        arg
        for tool, args in stages(pipeline_type)
        for arg in args
        if "xsai" in arg or "zames" in arg
    ]


for pipeline_type in ("subgraph", "subgraph_decode", "standard"):
    print(f"{pipeline_type}: {' '.join(xsai_args(pipeline_type))}")
# CHECK: subgraph: -linalg-to-xsai-ame -lower-xsai-ame=synchronous=true -mattr=+zames,+zmasync
# CHECK-NEXT: subgraph_decode:{{ *$}}
# CHECK-NEXT: standard:{{ *$}}

try:
    stages("subgraph", llc_attrs="-mcpu=native")
except ValueError as error:
    print(error)
# CHECK-NEXT: XSAIAME prefill requires a RISC-V target

# A prefill matmul as Qwen3 imports it with promote_matmul_accumulator: a
# weight argument, which bufferizes to a view of fully dynamic layout, f16
# operands and a zero C in f32. Through the stage that bufferizes, it runs on
# mma; without a provable unit inner stride of the weight view, RVV code
# would compute it instead.
MLIR = """
func.func @prefill(%x: tensor<128x1024xf16>, %w: tensor<1024x256xf16>)
    -> tensor<128x256xf32> {
  %zero = arith.constant dense<0.0> : tensor<128x256xf32>
  %r = linalg.matmul ins(%x, %w : tensor<128x1024xf16>, tensor<1024x256xf16>)
      outs(%zero : tensor<128x256xf32>) -> tensor<128x256xf32>
  return %r : tensor<128x256xf32>
}
"""
(stage3,) = [
    args
    for tool, args in stages("subgraph")
    if tool == "buddy-opt" and "-linalg-to-xsai-ame" in args
]
out = subprocess.run(
    [sys.argv[1], *stage3],
    input=MLIR,
    capture_output=True,
    text=True,
    check=True,
).stdout
print(out.count('llvm.call_intrinsic "llvm.riscv.xsai.zames.mma'), "mma")
# CHECK-NEXT: 1 mma
