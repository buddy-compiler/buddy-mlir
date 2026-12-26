#!/usr/bin/env python3
# ruff: noqa: E501
# ===- compile_pipeline.py - MLIR → .o compilation pipeline ---------------===//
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
# Replaces the CMake macros dsr1_mlir_to_obj / dsr1_subgraph_to_obj /
# dsr1_subgraph_decode_to_obj with a single config-driven Python script.
# Subgraph, whole-graph, and partitioned forward dispatcher passes are selected
# here. Partitioned forward dispatchers contain calls and memref view plumbing,
# so they use a lighter lowering pipeline than compute-heavy subgraphs.
#
# Single file:
#   python compile_pipeline.py --config config.json \
#       --input forward_prefill.mlir --output forward_prefill.o \
#       --pipeline standard \
#       --buddy-opt /path/to/buddy-opt --llvm-tools-dir /path/to/llvm/bin
#
# All files at once:
#   python compile_pipeline.py --config config.json \
#       --compile-all --mlir-dir ./mlir --output-dir ./obj \
#       --buddy-opt /path/to/buddy-opt --llvm-tools-dir /path/to/llvm/bin
#
# ===----------------------------------------------------------------------===//

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack

# ──────────────────────────────────────────────────────────────────────────────
# Pass pipeline definitions
# ──────────────────────────────────────────────────────────────────────────────

TOSA_PIPELINE = (
    "builtin.module(func.func(tosa-to-linalg-named),"
    "func.func(tosa-to-linalg),"
    "func.func(tosa-to-tensor),"
    "func.func(tosa-to-arith))"
)

LLVM_CONVERSIONS = [
    "-convert-arith-to-llvm",
    "-finalize-memref-to-llvm",  # see lower_to_llvm()
    "-convert-scf-to-cf",
    "-convert-cf-to-llvm",
    "-llvm-request-c-wrappers",
    "-convert-openmp-to-llvm",
    "-convert-arith-to-llvm",
    "-convert-math-to-llvm",
    "-convert-math-to-libm",
    "-convert-func-to-llvm",
    "-reconcile-unrealized-casts",
]


LOWER_TO_LLVM = [
    "-memref-expand",
    "-arith-expand",
    "-convert-vector-to-llvm",
    *LLVM_CONVERSIONS,
]


# The buffer deallocation passes, left out with the arena.
BUFFER_DEALLOCATION = [
    "-ownership-based-buffer-deallocation",
    "-canonicalize",
    "-buffer-deallocation-simplification",
    "-bufferization-lower-deallocations",
]


# The matrix-engine code of the SpacemiT K3 A100 cores (pipeline
# "kernels_ime") is written for exactly this VLEN: vscale 16, at which
# vector<[8]xi8> is one 8 x 16 int8 tile of smt.vmadot. Not a setting: the
# VLEN of a build is BUDDY_RISCV_VLEN's (in the llc options), which the A100
# pipelines check against it.
A100_VLEN = 1024


def rvv_enabled(llc_args: list[str]) -> bool:
    """Whether the llc options `llc_args` enable RVV by a +v of -mattr (the
    last of +v / -v, as llc applies them). A V that only an -mcpu implies is
    not seen: the RVV builds of buddy_model.cmake give +v with the VLEN of
    BUDDY_RISCV_VLEN (buddy_rvv_vlen.cmake)."""
    v = [
        f
        for a in llc_args
        if a.startswith("-mattr=")
        for f in a[len("-mattr=") :].split(",")
        if f in ("+v", "-v")
    ]
    return v[-1:] == ["+v"]


def exact_rvv_vlen(llc_args: list[str]) -> int | None:
    """The exact RVV VLEN of the llc options `llc_args`, or None: not RVV
    (no +v, rvv_enabled), or no exact VLEN.

    The VLEN options are read as llc reads them: the minimum VLEN is the
    zvl (+v: 128), or -riscv-v-vector-bits-min when it is positive (-1 and 0
    leave the zvl); -riscv-v-vector-bits-max is the maximum, 0 none. The VLEN
    is exact when both are equal. Options that disagree are an error:
    several +zvlNb, or a -riscv-v-vector-bits-min / -max below the zvl or
    the max below the min."""
    features = [
        f
        for a in llc_args
        if a.startswith("-mattr=")
        for f in a[len("-mattr=") :].split(",")
    ]

    def option(name):
        values = {
            int(a.split("=", 1)[1])
            for a in llc_args
            if a.startswith(name + "=")
        }
        if len(values) > 1:
            raise ValueError(f"llc options of several {name}: {sorted(values)}")
        return next(iter(values), None)

    zvl = {
        int(m[1]) for f in features if (m := re.fullmatch(r"\+zvl(\d+)b", f))
    }
    if len(zvl) > 1:
        raise ValueError(f"llc options of several VLEN: +zvl{sorted(zvl)}b")
    vmin = next(iter(zvl), 128 if rvv_enabled(llc_args) else 0)
    bits_min = option("-riscv-v-vector-bits-min") or -1
    bits_max = option("-riscv-v-vector-bits-max") or 0
    for name, bits in (("min", bits_min), ("max", bits_max)):
        if 0 < bits < vmin:
            raise ValueError(
                f"llc options of a -riscv-v-vector-bits-{name}={bits} "
                f"below the VLEN of +zvl{vmin}b"
            )
    vmin = max(vmin, bits_min)
    if 0 < bits_max < vmin:
        raise ValueError(
            f"llc options of a maximum VLEN below the minimum {vmin}: "
            f"-riscv-v-vector-bits-max={bits_max}"
        )
    if not rvv_enabled(llc_args) or vmin != bits_max:
        return None
    return vmin


def kernels_lower_vir(llc_args: list[str]) -> str:
    """-lower-vir-to-vector of the generated kernels (the decode attention of
    the K3 kernels, k3_w4._attn_decode_vir_fn) for the target of the llc
    options `llc_args`:

    - RVV (+v) of an exact VLEN V (exact_rvv_vlen): scalable vectors for it
      (rvv-vlen=V; the A100: one vector<[8]xf32> of 128 lanes per head, LMUL
      4), valid on that VLEN only;
    - RVV of no exact VLEN: use-scalable without rvv-vlen, code valid on
      any VLEN (a vir.set_vl with results is rejected);
    - other targets (x86, Arm NEON; SVE, whose scalable vectors the pass
      does not size yet): fixed vectors sized for the host's registers.

    VLEN options that disagree are an error (exact_rvv_vlen)."""
    vlen = exact_rvv_vlen(llc_args)
    if vlen is not None:
        return f"-lower-vir-to-vector=rvv-vlen={vlen} use-scalable=true"
    if not rvv_enabled(llc_args):
        return "-lower-vir-to-vector"
    return "-lower-vir-to-vector=use-scalable=true"


def kernels_vir_passes(llc_args: list[str]) -> list[str]:
    """The VIR passes of the generated kernels for the target of the llc
    options `llc_args`: -vir-schedule, which orders the ops of each
    vir.set_vl region for fewer dynamic vectors live at once (the same
    results), then -lower-vir-to-vector (kernels_lower_vir), which sizes the
    vectors for them. On RVV (+v) the scheduling counts the vector registers
    as -lower-vir-to-vector does there (rvv=true: a broadcast that is only
    the scalar operand of a .vf instruction stays in a scalar register)."""
    schedule = (
        "-vir-schedule=rvv=true" if rvv_enabled(llc_args) else "-vir-schedule"
    )
    return [schedule, kernels_lower_vir(llc_args)]


def a100_llc_args(llc_base_args: list[str]) -> list[str]:
    """llc options of the A100 code, on top of the build's: the IME
    extension and the A100 scheduling model, top down (it issues the weight
    load of an IME step first and unpacks it while the activations load).
    The build's options must be of the exact VLEN of the A100 (A100_VLEN):
    the VLEN of a build is set in one place, BUDDY_RISCV_VLEN."""
    vlen = exact_rvv_vlen(llc_base_args)
    if vlen != A100_VLEN:
        raise ValueError(
            f"the A100 code needs the exact VLEN {A100_VLEN} "
            f"(BUDDY_RISCV_VLEN={A100_VLEN}); the build's llc options give "
            f"{'no exact VLEN' if vlen is None else f'VLEN {vlen}'}"
        )
    return [
        "-mattr=+xsmtvdotii",
        "-mcpu=spacemit-a100",
        "-misched-prera-direction=topdown",
    ]


def lower_to_llvm(arena: bool) -> list[str]:
    """LOWER_TO_LLVM. With the arena (gen_config.derive_memory_options),
    allocations and frees call _mlir_memref_to_llvm_alloc / _aligned_alloc /
    _free, which runtime/arena/BuddyArena.c implements, instead of malloc /
    aligned_alloc / free."""
    if not arena:
        return list(LOWER_TO_LLVM)
    return [
        (
            "-finalize-memref-to-llvm=use-generic-functions=true"
            if p == "-finalize-memref-to-llvm"
            else p
        )
        for p in LOWER_TO_LLVM
    ]


def build_named_stages(config: dict, kind: str, llc_attrs: str) -> list:
    """Lower a named wrapper or tensor graph with optional shared RHS panels."""
    attrs = llc_attrs.split()
    translate = ("mlir-translate", ["-mlir-to-llvmir"])
    obj = ["-filetype=obj", "-relocation-model=pic"]
    if kind == "forward":
        # ABI wrappers only unpack memref views and dispatch the subgraph.
        return [
            (
                "buddy-opt",
                [
                    "-llvm-request-c-wrappers",
                    "-expand-strided-metadata",
                    "-lower-affine",
                    "-convert-arith-to-llvm",
                    "-finalize-memref-to-llvm",
                    "-convert-func-to-llvm",
                    "-reconcile-unrealized-casts",
                ],
            ),
            translate,
            ("llc", [*attrs, *obj, "-O0"]),
        ]
    if kind != "subgraph":
        raise ValueError(f"Unsupported named graph kind: {kind}")

    shapes = config["shared_shapes"]
    threads = config["num_threads"]
    vision = config["role"] == "vision"
    decode = config["role"] in ("decode", "decode_short")
    tosa = ["-simplify-tosa-reshape", "-silu-fusion"]
    tensor = []
    compute = ["-staticize-memref-layout"]
    batch = "-batchmatmul-optimize"
    parallel = ["-affine-parallelize"]
    before_openmp = []
    if shapes:
        attrs.extend(a100_llc_args(attrs))
        tosa.append("-fuse-attention-softmax")
        tensor.append("-fuse-prefill-elementwise=same-shape-only")
        batch += "=vector-size=64"
        kernel = "a100-gemv" if decode else "a100-gemm"
        flags = f"target=k3 a100-fp16 {kernel}"
        if vision:
            flags += " fuse-attention"
            compute.append("-polynomial-approximate-math=ops=tanh")
        else:
            flags += f" packed-vector-size=32 matmul-shapes={','.join(shapes)}"
        if decode:
            # GEMV tiles are already parallel. Fold trivial loops before OpenMP.
            parallel = []
            before_openmp = ["-canonicalize", "-cse"]
        compute.extend(
            [
                f"-lower-linalg-to-ime={flags}",
                "-lower-ime=target=k3",
                "-lower-vector-softmax-erf",
            ]
        )
        if not vision:
            compute.extend(
                [
                    f"-lower-strided-copies=vector-bits={A100_VLEN}",
                    "-lower-linalg-to-vir=exp-only=true",
                    "-lower-vir-to-vector=vector-width=32",
                ]
            )
        compute.append("-approximate-vector-exp")

    # Expand arithmetic before bufferization. Preserve the existing pass
    # order and pass boundaries for both plain and prepacked graphs.
    stages = [
        ("buddy-opt", tosa),
        ("mlir-opt", [f"-pass-pipeline={TOSA_PIPELINE}"]),
        (
            "buddy-opt",
            [
                *tensor,
                "-arith-expand",
                "-eliminate-empty-tensors",
                "-convert-elementwise-to-linalg",
                "-eliminate-large-zero-constants",
                "-empty-tensor-to-alloc-tensor",
                "-one-shot-bufferize=bufferize-function-boundaries",
                "-expand-strided-metadata",
                "-ownership-based-buffer-deallocation",
                "-buffer-deallocation-simplification",
                "-bufferization-lower-deallocations",
                *compute,
                "-expand-strided-metadata",
            ],
        ),
    ]
    if shapes and not vision:
        stages.append(
            (
                "buddy-opt",
                [
                    "-pass-pipeline=builtin.module(func.func(convert-strided-memref-copy-to-linalg))"
                ],
            )
        )
    stages.append(
        (
            "buddy-opt",
            [
                "-matmul-vectorization-blis",
                batch,
                "-convert-linalg-to-affine-loops",
                *parallel,
                "-lower-affine",
                *before_openmp,
                f"-convert-scf-to-openmp=num-threads={threads}",
                "-convert-linalg-to-loops",
                "-convert-vector-to-scf",
                "-expand-strided-metadata",
                "-lower-affine",
                "-cse",
                "-convert-vector-to-llvm",
                "-memref-expand",
                *LLVM_CONVERSIONS,
            ],
        )
    )
    stages.append(translate)
    if shapes:
        stages.append(("opt", [*attrs, "-O2"]))
    stages.append(("llc", [*attrs, *obj, "-O3"]))
    return stages


def build_stages(
    pipeline_type: str,
    num_threads: int,
    llc_attrs: str,
    variant: str = "f32",
    tiered: bool = False,
    decode_pack: dict | None = None,
    arena: bool = False,
    chunked_prefill: bool = False,
    ime: dict | None = None,
    prefill: dict | None = None,
    decode: dict | None = None,
):
    """
    Build the list of (tool_name, [args]) stages for a given pipeline type.

    Pipeline types mirror the three CMake macros:
      - "standard":        forward_prefill / forward_decode
      - "forward":         partitioned forward dispatcher wrappers
      - "subgraph":        subgraph_prefill
      - "subgraph_decode": subgraph_decode
    """
    stages = []
    llc_base_args = llc_attrs.split()
    prefill = prefill or {}
    is_prefill = pipeline_type in ("standard", "subgraph")
    native_vlen = prefill.get("vlen_bits", 0) if is_prefill else 0
    prefill_width = prefill.get("vector_size", 0) if is_prefill else 0
    optimize_silu = bool(prefill.get("optimize_silu", False)) and is_prefill
    prefill_shapes = prefill.get("ime_shapes", []) if is_prefill else []
    ime_shapes = (ime or {}).get("decode_shapes", [])
    use_ime = bool(ime_shapes) and pipeline_type == "subgraph_decode"
    fast_ime = use_ime and ime.get("kernel") == "gemv"
    if (use_ime or prefill_shapes) and variant != "f16":
        raise ValueError("A100 FP16 kernels require variant=f16")
    if native_vlen:
        if (
            type(native_vlen) is not int
            or native_vlen < 128
            or native_vlen > 65536
            or native_vlen & (native_vlen - 1)
        ):
            raise ValueError("Invalid Prefill VLEN")
        if not any("riscv" in arg for arg in llc_base_args):
            raise ValueError("Native Prefill VLEN requires a RISC-V target")
        build_vlen = exact_rvv_vlen(llc_base_args)
        if build_vlen is not None and build_vlen != native_vlen:
            raise ValueError(
                f"Prefill VLEN {native_vlen} conflicts with build VLEN {build_vlen}"
            )
        if build_vlen is None:
            # Tighten an unspecified (or compatible partial) build range.
            for bound in ("min", "max"):
                prefix = f"-riscv-v-vector-bits-{bound}="
                for arg in llc_base_args:
                    if arg.startswith(prefix):
                        value = int(arg[len(prefix) :])
                        if value > 0 and (
                            (bound == "min" and value > native_vlen)
                            or (bound == "max" and value < native_vlen)
                        ):
                            raise ValueError(
                                f"Prefill VLEN {native_vlen} conflicts with {arg}"
                            )
                llc_base_args = [
                    arg for arg in llc_base_args if not arg.startswith(prefix)
                ]
                llc_base_args.append(f"{prefix}{native_vlen}")
            exact_rvv_vlen(llc_base_args)  # Also validate the +zvl minimum.
    if prefill_shapes and native_vlen != 1024:
        raise ValueError("A100 IME Prefill requires VLEN=1024")
    blis_option = "-matmul-vectorization-blis"
    if native_vlen or prefill_width:
        width = prefill_width or 32
        if type(width) is not int or width not in (8, 16, 32, 64, 128):
            raise ValueError("Invalid Prefill vector width")
        blis_option += f"=vector-size={width} target-vlen-bits={native_vlen}"
    if use_ime or prefill_shapes:
        if not any("riscv" in arg for arg in llc_base_args):
            raise ValueError("A100 IME kernels require a RISC-V target")
        if fast_ime and (
            not decode_pack
            or not decode_pack.get("enabled")
            or decode_pack.get("ime_layout") not in ("n32k8", "tiled_k8")
            or set(decode_pack.get("ime_shapes", [])) != set(ime_shapes)
        ):
            raise ValueError(
                "A100 GEMV requires matching offline IME weight packing"
            )
        features = ["+xsmtvdotii"] + (["+zicbop"] if fast_ime else [])
        llc_base_args.append("-mattr=" + ",".join(features))
    if variant.startswith("w") and not any(
        arg.startswith(("-code-model", "--code-model")) for arg in llc_base_args
    ):
        llc_base_args.append("-code-model=large")

    if pipeline_type in ("kernels", "kernels_a100", "kernels_ime"):
        # Generated kernels (graph/transform/k3_w4.py, a210_w4.py): scf / vector /
        # memref, scf.parallel for the threads. "kernels_ime": the prefill
        # tiles on the matrix engine of the SpacemiT K3 A100 cores (IME
        # dialect), for the A100 only (a100_llc_args). "kernels_a100": the
        # other kernels when the model runs on the A100 cores only, with
        # the same llc options: scheduled for the in-order A100, which
        # issues independent work in the latency of a reduction (decode
        # attention at position 900: 332 -> 284 us); the same results.
        ime = pipeline_type == "kernels_ime"
        a100 = pipeline_type != "kernels"
        llc_args = llc_base_args + (
            a100_llc_args(llc_base_args) if a100 else []
        )
        lower = lower_to_llvm(arena)
        i = lower.index("-convert-vector-to-llvm") + 1
        stages.append(
            (
                "buddy-opt",
                (["-lower-ime=target=k3"] if ime else [])
                + [
                    *kernels_vir_passes(llc_args),
                    f"-convert-scf-to-openmp=num-threads={num_threads}",
                    "-expand-strided-metadata",
                    "-convert-vector-to-scf",
                    "-lower-affine",
                    "-expand-strided-metadata",
                ]
                + lower[:i]
                + ["-convert-ub-to-llvm"]
                + lower[i:],
            )
        )
        # buddy-translate also translates the IME intrinsics.
        if ime:
            stages.append(("buddy-translate", ["--buddy-to-llvmir"]))
        else:
            stages.append(("mlir-translate", ["-mlir-to-llvmir"]))
        stages.append(("llvm-as", []))
        stages.append(
            (
                "llc",
                llc_args + ["-filetype=obj", "-relocation-model=pic", "-O3"],
            )
        )
        return stages

    if pipeline_type == "forward":
        stages.append(
            (
                "buddy-opt",
                [
                    "-expand-strided-metadata",
                    "-canonicalize",
                    "-cse",
                ]
                + lower_to_llvm(arena),
            )
        )
        stages.append(("mlir-translate", ["-mlir-to-llvmir"]))
        stages.append(("llvm-as", []))
        stages.append(
            (
                "llc",
                llc_base_args
                + [
                    "-filetype=obj",
                    "-relocation-model=pic",
                    "-O3",
                ],
            )
        )
        return stages

    if pipeline_type == "subgraph_decode":
        optimize_silu = bool((decode or {}).get("optimize_silu", False))

    # ── Stage 1: buddy-opt (initial simplification) ──────────────────────────
    init_opts = ["-simplify-tosa-reshape"]
    if optimize_silu:
        init_opts.append("-silu-fusion")
    if pipeline_type == "subgraph_decode":
        init_opts.append("-simplify-tosa-matmul-scalar")
    stages.append(("buddy-opt", init_opts))

    # ── Stage 2: mlir-opt (TOSA lowering) ────────────────────────────────────
    stages.append(("mlir-opt", [f"-pass-pipeline={TOSA_PIPELINE}"]))

    # ── Stage 3: buddy-opt (bufferize → vectorize → lower) ──────────────────
    opts = [
        *(["-fuse-prefill-elementwise"] if optimize_silu else []),
        "-eliminate-empty-tensors",
        "-empty-tensor-to-alloc-tensor",
    ]
    if pipeline_type in ("subgraph", "subgraph_decode"):
        opts.append("-convert-elementwise-to-linalg")

    opts.extend(
        [
            "-one-shot-bufferize=bufferize-function-boundaries",
            "-expand-strided-metadata",
            # With the arena, nothing is freed before the session resets it.
            *([] if arena else BUFFER_DEALLOCATION),
            "-convert-bufferization-to-memref",
            "-cse",
            "-canonicalize",
            "-optimize-allocation-liveness",
        ]
    )

    if prefill_shapes:
        panel_widths = prefill.get(
            "ime_widths", dict.fromkeys(prefill_shapes, 32)
        )
        if set(panel_widths) != set(prefill_shapes) or any(
            type(width) is not int or width != 32
            for width in panel_widths.values()
        ):
            raise ValueError(
                "A100 Prefill packing requires matching 32-column panels"
            )
        panel_width = next(iter(panel_widths.values()))
        opts.extend(
            [
                "-staticize-memref-layout",
                "-lower-linalg-to-ime="
                f"target=k3 matmul-shapes={','.join(prefill_shapes)} "
                f"a100-fp16=true a100-gemm=true gemm-panel-width={panel_width}",
                "-lower-ime=target=k3",
                "-expand-strided-metadata",
            ]
        )

    # The KV caches are function arguments that the graph updates: write them
    # in place instead of copying each into a new buffer first. Decode, and
    # prefill in chunks (gen_config.derive_prefill_chunk), which has the
    # decode ABI; the session handles results that alias its inputs.
    if pipeline_type == "subgraph_decode" or (
        pipeline_type == "subgraph" and chunked_prefill
    ):
        opts.append("-eliminate-memref-copy")
    if pipeline_type == "subgraph_decode":
        if not fast_ime:
            opts.append("-assume-tight-memref-layout")
        opts.append("-staticize-memref-layout")
        if use_ime:
            packed_width = (
                decode_pack["vector_size"]
                if decode_pack and decode_pack.get("enabled")
                else 0
            )
            groups = {packed_width: ime_shapes}
            if fast_ime and decode_pack["ime_layout"] == "tiled_k8":
                widths = decode_pack["ime_widths"]
                if set(widths) != set(ime_shapes):
                    raise ValueError(
                        "Decode packing and GEMV shape lists differ"
                    )
                groups = {}
                for shape, width in widths.items():
                    groups.setdefault(width, []).append(shape)
            for width, shapes in groups.items():
                opts.append(
                    "-lower-linalg-to-ime="
                    f"target=k3 matmul-shapes={','.join(shapes)} "
                    f"packed-vector-size={width} parallel-tiles=true "
                    f"a100-fp16=true a100-gemv={'true' if fast_ime else 'false'}"
                )
            opts.extend(["-lower-ime=target=k3", "-expand-strided-metadata"])
        if fast_ime:
            # Check GEMV's original descriptors before tightening other uses.
            opts.append("-assume-tight-memref-layout")
        if variant in ("w8a32", "w8a16"):
            opts.append("-dequant-matmul-vectorization-decode=vector-size=32")
            opts.append("-matmul-vectorization-decode=vector-size=32")
        elif variant == "w4a16":
            opts.append(
                "-int4-dequant-matmul-vectorization-decode=vector-size=32"
            )
            opts.append("-matmul-vectorization-decode=vector-size=32")
        elif variant != "w8a8":
            vector_size = 128 if tiered else 32
            if decode_pack and decode_pack.get("enabled"):
                if decode_pack["vector_size"] != vector_size:
                    raise ValueError(
                        f"decode_pack vector_size={decode_pack['vector_size']} must "
                        f"match the decode vector-size={vector_size} in use"
                    )
                # No packed-shapes: pack_decode_matmul_weights packed *every*
                # matmul weight in the decode graph -- and refuses to run at all
                # if it cannot -- so there is no list of exceptions to keep in
                # step, and hence no way for one to drift. A drifted list is
                # silent corruption: the plain kernel would read panel-packed
                # bytes as row-major and answer fluently and wrongly.
                opts.append(
                    "-matmul-vectorization-decode-packed="
                    f"vector-size={vector_size}"
                )
            opts.append(
                f"-matmul-vectorization-decode=vector-size={vector_size}"
            )
        opts.extend(
            [
                "-batch-matmul-vectorization-decode=vector-size=128",
                "-batchmatmul-transpose-b-vectorization=vector-size=16",
                "-convert-linalg-to-affine-loops",
                "-convert-vector-to-scf",
                "-lower-affine",
                f"-convert-scf-to-openmp=num-threads={num_threads}",
                "-cse",
            ]
        )
    elif pipeline_type == "subgraph":
        opts.extend(
            [
                blis_option,
                "-batchmatmul-optimize",
                "-batchmatmul-transpose-b-vectorization",
                "-convert-linalg-to-affine-loops",
                "-affine-parallelize",
                "-convert-vector-to-scf",
                "-lower-affine",
                # -affine-parallelize makes every parallel loop of a nest an
                # scf.parallel dimension, the unit batch dimension too, and
                # -convert-scf-to-openmp forks the threads over the outermost
                # scf.parallel only: with one iteration, one thread runs the
                # whole nest. -canonicalize drops single-iteration dimensions.
                "-canonicalize",
                f"-convert-scf-to-openmp=num-threads={num_threads}",
                "-cse",
            ]
        )
    else:  # standard
        opts.extend(
            [
                blis_option,
                "-batchmatmul-optimize",
                "-convert-linalg-to-affine-loops",
                "-affine-parallelize",
                "-convert-vector-to-scf",
                "-lower-affine",
                "-canonicalize",  # as for "subgraph" above
                f"-convert-scf-to-openmp=num-threads={num_threads}",
            ]
        )
        if tiered:
            opts.append("-cse")

    if optimize_silu:
        insertion = opts.index("-convert-linalg-to-affine-loops")
        opts[insertion:insertion] = [
            "-lower-linalg-to-vir=exp-only=true",
            "-lower-vir-to-vector=vector-width=32",
            "-approximate-vector-exp",
        ]

    opts.extend(lower_to_llvm(arena))
    stages.append(("buddy-opt", opts))

    # ── Stage 4–6: LLVM backend ─────────────────────────────────────────────
    stages.append(("mlir-translate", ["-mlir-to-llvmir"]))
    stages.append(("llvm-as", []))

    llc_args = llc_base_args + [
        "-filetype=obj",
        "-relocation-model=pic",
        "-O3",
    ]
    stages.append(("llc", llc_args))

    return stages


# ──────────────────────────────────────────────────────────────────────────────
# Execution
# ──────────────────────────────────────────────────────────────────────────────


def _resolve_tool(name: str, buddy_opt: str, llvm_dir: str) -> str:
    if name == "buddy-opt":
        return buddy_opt
    if name == "buddy-translate":
        return os.path.join(os.path.dirname(buddy_opt), name)
    return os.path.join(llvm_dir, name)


def run_pipeline(
    stages: list,
    input_file: str,
    output_file: str,
    buddy_opt: str,
    llvm_dir: str,
) -> None:
    """Execute a multi-stage piped compilation pipeline."""
    # A stage can fill stderr while its neighbours are blocked on stdin or
    # stdout. Give each one an independent sink before waiting on any stage.
    errors = []
    with ExitStack() as stack:
        procs = []
        for i, (name, args) in enumerate(stages):
            cmd = [_resolve_tool(name, buddy_opt, llvm_dir)]
            if i == 0:
                cmd.append(input_file)
            cmd.extend(args)
            last = i == len(stages) - 1
            if last:
                cmd.extend(["-o", output_file])

            stdin = procs[-1][0].stdout if procs else None
            log = stack.enter_context(tempfile.TemporaryFile())
            p = subprocess.Popen(
                cmd,
                stdin=stdin,
                stdout=None if last else subprocess.PIPE,
                stderr=log,
            )
            stack.enter_context(p)
            # On startup failure, stop upstream writers before waiting for them.
            stack.callback(p.kill)
            if stdin is not None:
                stdin.close()
            procs.append((p, log))

        for i, (p, log) in enumerate(procs):
            if p.wait() != 0:
                log.seek(0)
                stderr = log.read(2000).decode(errors="replace")
                errors.append(
                    f"Stage {i} ({stages[i][0]}) exit {p.returncode}:\n{stderr}"
                )

    if errors:
        raise RuntimeError(
            f"Pipeline failed for {input_file}:\n" + "\n".join(errors)
        )


# ──────────────────────────────────────────────────────────────────────────────
# Compile-all: process all 4 MLIR files according to config
# ──────────────────────────────────────────────────────────────────────────────

# Mapping from pipeline config key → (input MLIR basename, output .o basename)
MLIR_FILE_MAP = {
    "forward_prefill": ("forward_prefill.mlir", "forward_prefill.o"),
    "subgraph_prefill": ("subgraph0_prefill.mlir", "subgraph_prefill.o"),
    "forward_decode": ("forward_decode.mlir", "forward_decode.o"),
    "k3_kernels": ("k3_kernels.mlir", "k3_kernels.o"),
    "k3_kernels_ime": ("k3_kernels_ime.mlir", "k3_kernels_ime.o"),
    "a210_kernels": ("a210_kernels.mlir", "a210_kernels.o"),
    "subgraph_decode": ("subgraph0_decode.mlir", "subgraph_decode.o"),
}


def is_tiered_kv_cache(config: dict) -> bool:
    return bool(config.get("tiered_kv_cache", {}).get("enabled", False))


def tiered_cache_sizes(config: dict) -> list[int]:
    return [
        int(x) for x in config.get("tiered_kv_cache", {}).get("cache_sizes", [])
    ]


def compile_entries(config: dict) -> list[tuple[str, str, str]]:
    """Return (pipeline_key, input_mlir_name, output_obj_name) entries."""
    pipelines = config["compilation"]["pipelines"]
    if is_tiered_kv_cache(config):
        entries = []
        for cache_size in tiered_cache_sizes(config):
            for key in pipelines:
                if key == "forward_prefill":
                    entries.append(
                        (
                            key,
                            f"forward_prefill_{cache_size}.mlir",
                            f"forward_prefill_{cache_size}.o",
                        )
                    )
                elif key == "subgraph_prefill":
                    entries.append(
                        (
                            key,
                            f"subgraph0_prefill_{cache_size}.mlir",
                            f"subgraph_prefill_{cache_size}.o",
                        )
                    )
                elif key == "forward_decode":
                    entries.append(
                        (
                            key,
                            f"forward_decode_{cache_size}.mlir",
                            f"forward_decode_{cache_size}.o",
                        )
                    )
                elif key == "subgraph_decode":
                    entries.append(
                        (
                            key,
                            f"subgraph0_decode_{cache_size}.mlir",
                            f"subgraph_decode_{cache_size}.o",
                        )
                    )
                else:
                    raise KeyError(
                        f"Unknown pipeline key for tiered build: {key}"
                    )
        return entries

    variant = config.get("variant", "")
    suffix = f"-{variant}" if variant not in ("f32", "") else ""
    entries = []
    for key in pipelines:
        base_mlir, base_obj = MLIR_FILE_MAP[key]
        mlir_name = base_mlir.replace(".mlir", f"{suffix}.mlir")
        entries.append((key, mlir_name, base_obj))
    return entries


def _compile_one(task: dict) -> str:
    """Compile a single MLIR file. Returns a status message."""
    name = task["name"]
    started = time.perf_counter()
    input_file = task["input"]
    stages = build_stages(
        task["pipeline_type"],
        task["num_threads"],
        task["llc_attrs"],
        task.get("variant", "f32"),
        task.get("tiered", False),
        task.get("decode_pack"),
        task.get("arena", False),
        task.get("chunked_prefill", False),
        ime=task.get("ime"),
        prefill=task.get("prefill"),
        decode=task.get("decode"),
    )
    run_pipeline(
        stages,
        input_file,
        task["output"],
        task["buddy_opt"],
        task["llvm_dir"],
    )
    elapsed = time.perf_counter() - started
    return f"  {name}: {os.path.basename(task['output'])} ({elapsed:.2f}s)"


def compile_all(
    config: dict,
    mlir_dir: str,
    output_dir: str,
    buddy_opt: str,
    llvm_dir: str,
    llc_attrs: str,
    jobs: int = 1,
) -> None:
    """Compile all MLIR files defined in config['compilation']['pipelines']."""
    pipelines = config["compilation"]["pipelines"]
    num_threads = config["compilation"]["num_threads"]
    variant = config.get("variant", "")
    decode_pack = config.get("decode_pack", {"enabled": False})

    os.makedirs(output_dir, exist_ok=True)

    tasks = []
    for key, mlir_name, obj_name in compile_entries(config):
        pipeline_type = pipelines[key]
        input_path = os.path.join(mlir_dir, mlir_name)
        output_path = os.path.join(output_dir, obj_name)

        if not os.path.exists(input_path) and not is_tiered_kv_cache(config):
            # Fall back to name without suffix
            base_mlir, _ = MLIR_FILE_MAP[key]
            input_path = os.path.join(mlir_dir, base_mlir)

        tasks.append(
            {
                "name": key,
                "decode": config["compilation"].get("decode"),
                "pipeline_type": pipeline_type,
                "num_threads": num_threads,
                "llc_attrs": llc_attrs,
                "variant": variant,
                "tiered": is_tiered_kv_cache(config),
                "decode_pack": decode_pack,
                "ime": config["compilation"].get("ime"),
                "prefill": config["compilation"].get("prefill"),
                "arena": bool(config.get("arena", False)),
                "chunked_prefill": bool(config.get("prefill_chunk")),
                "input": input_path,
                "output": output_path,
                "buddy_opt": buddy_opt,
                "llvm_dir": llvm_dir,
            }
        )

    print(
        f"[compile] Compiling {len(tasks)} MLIR files (jobs={jobs})...",
        file=sys.stderr,
    )

    if jobs <= 1:
        for t in tasks:
            msg = _compile_one(t)
            print(msg, file=sys.stderr)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(_compile_one, t): t["name"] for t in tasks}
            for fut in as_completed(futures):
                msg = fut.result()
                print(msg, file=sys.stderr)

    print("[compile] All done.", file=sys.stderr)


def partitioned_compile_entries(
    mlir_dir: str,
    prefill_only: bool = False,
    full_mlir_dir: str | None = None,
    tiered: bool = False,
) -> list[tuple[str, str, str, str]]:
    """Discover per-layer MLIR files emitted by import_model.py."""
    if tiered:
        patterns = [
            (
                re.compile(r"^forward_prefill_(\d+)\.mlir$"),
                "forward_prefill",
                "forward",
            ),
            (
                re.compile(r"^forward_decode_(\d+)\.mlir$"),
                "forward_decode",
                "forward",
            ),
            (
                re.compile(r"^subgraph0_prefill_(\d+)_(\d+)\.mlir$"),
                "subgraph_prefill",
                "subgraph",
            ),
            (
                re.compile(r"^subgraph0_decode_(\d+)_(\d+)\.mlir$"),
                "subgraph_decode",
                "subgraph_decode",
            ),
            (
                re.compile(r"^subgraph0_decode_(\d+)\.mlir$"),
                "subgraph_decode",
                "subgraph_decode",
            ),
        ]
    else:
        patterns = [
            (
                re.compile(r"^forward_prefill\.mlir$"),
                "forward_prefill",
                "forward",
            ),
            (
                re.compile(r"^forward_decode\.mlir$"),
                "forward_decode",
                "forward",
            ),
            (
                re.compile(r"^subgraph0_prefill(\d+)\.mlir$"),
                "subgraph_prefill",
                "subgraph",
            ),
            (
                re.compile(r"^subgraph0_decode(\d+)\.mlir$"),
                "subgraph_decode",
                "subgraph_decode",
            ),
            (
                re.compile(r"^forward_prefill(\d+)\.mlir$"),
                "forward_prefill",
                "standard",
            ),
            (
                re.compile(r"^forward_decode(\d+)\.mlir$"),
                "forward_decode",
                "standard",
            ),
        ]

    entries = []
    for filename in os.listdir(mlir_dir):
        is_decode_file = (
            filename == "forward_decode.mlir"
            or re.match(r"^forward_decode\d+\.mlir$", filename)
            or re.match(r"^forward_decode_\d+\.mlir$", filename)
            or re.match(r"^subgraph0_decode\d+\.mlir$", filename)
            or re.match(r"^subgraph0_decode_\d+\.mlir$", filename)
            or re.match(r"^subgraph0_decode_\d+_\d+\.mlir$", filename)
        )
        if prefill_only and is_decode_file:
            continue
        for regex, key_prefix, pipeline_type in patterns:
            match = regex.match(filename)
            if not match:
                continue
            if len(match.groups()) >= 2:
                index = int(match.group(1)) * 10000 + int(match.group(2))
            else:
                index = int(match.group(1)) if match.groups() else -1
            stem = filename.removesuffix(".mlir")
            entries.append(
                (
                    f"{key_prefix}_{index}",
                    filename,
                    f"{stem}.o",
                    pipeline_type,
                    index,
                )
            )
            break

    if prefill_only:
        if not full_mlir_dir:
            raise RuntimeError(
                "--partitioned-prefill-only requires --full-mlir-dir"
            )
        entries.extend(
            [
                (
                    "forward_decode_-1",
                    os.path.join(full_mlir_dir, "forward_decode.mlir"),
                    "forward_decode.o",
                    "standard",
                    -1,
                ),
                (
                    "subgraph_decode_-1",
                    os.path.join(full_mlir_dir, "subgraph0_decode.mlir"),
                    "subgraph_decode.o",
                    "subgraph_decode",
                    -1,
                ),
            ]
        )

    entries.sort(key=lambda item: (item[3], item[4], item[0]))
    return [
        (name, mlir_name, obj_name, pipeline)
        for name, mlir_name, obj_name, pipeline, _ in entries
    ]


def compile_partitioned(
    config: dict,
    mlir_dir: str,
    output_dir: str,
    buddy_opt: str,
    llvm_dir: str,
    llc_attrs: str,
    jobs: int = 1,
    prefill_only: bool = False,
    full_mlir_dir: str | None = None,
) -> None:
    """Compile all per-layer MLIR files from a layer_partitioned directory."""
    entries = partitioned_compile_entries(
        mlir_dir,
        prefill_only=prefill_only,
        full_mlir_dir=full_mlir_dir,
        tiered=is_tiered_kv_cache(config),
    )
    if not entries:
        raise RuntimeError(f"No partitioned MLIR files found in {mlir_dir}")

    num_threads = config["compilation"]["num_threads"]
    variant = config.get("variant", "")
    decode_pack = config.get("decode_pack", {"enabled": False})
    os.makedirs(output_dir, exist_ok=True)

    tasks = []
    for key, mlir_name, obj_name, pipeline_type in entries:
        tasks.append(
            {
                "name": key,
                "decode": config["compilation"].get("decode"),
                "pipeline_type": pipeline_type,
                "num_threads": num_threads,
                "llc_attrs": llc_attrs,
                "variant": variant,
                "decode_pack": decode_pack,
                "ime": config["compilation"].get("ime"),
                "prefill": config["compilation"].get("prefill"),
                "tiered": is_tiered_kv_cache(config),
                "arena": bool(config.get("arena", False)),
                "chunked_prefill": bool(config.get("prefill_chunk")),
                "input": mlir_name
                if os.path.isabs(mlir_name)
                else os.path.join(mlir_dir, mlir_name),
                "output": os.path.join(output_dir, obj_name),
                "buddy_opt": buddy_opt,
                "llvm_dir": llvm_dir,
            }
        )

    started = time.perf_counter()
    print(
        f"[compile] Compiling {len(tasks)} partitioned MLIR files "
        f"(jobs={jobs})...",
        file=sys.stderr,
    )

    if jobs <= 1:
        for task in tasks:
            print(_compile_one(task), file=sys.stderr)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(_compile_one, t): t["name"] for t in tasks}
            for fut in as_completed(futures):
                print(fut.result(), file=sys.stderr)

    elapsed = time.perf_counter() - started
    print(f"[compile] All done in {elapsed:.2f}s.", file=sys.stderr)


# ──────────────────────────────────────────────────────────────────────────────
# Link .o files → shared library
# ──────────────────────────────────────────────────────────────────────────────


def link_shared_lib(
    obj_files: list[str],
    output_so: str,
    cxx: str = "c++",
    llvm_lib_dir: str = "",
    openmp_runtime_lib: str = "",
) -> None:
    """Link object files into a shared library."""
    lib_dirs = []
    if llvm_lib_dir:
        llvm_lib_dir = os.path.normpath(llvm_lib_dir)
        lib_dirs.append(llvm_lib_dir)

    if openmp_runtime_lib:
        openmp_runtime_lib = os.path.normpath(openmp_runtime_lib)
        openmp_runtime_dir = os.path.dirname(openmp_runtime_lib)
        if openmp_runtime_dir:
            lib_dirs.append(openmp_runtime_dir)

    deduped_lib_dirs = []
    seen_lib_dirs = set()
    for lib_dir in lib_dirs:
        if lib_dir in seen_lib_dirs:
            continue
        seen_lib_dirs.add(lib_dir)
        deduped_lib_dirs.append(lib_dir)

    cmd = [
        cxx,
        "-shared",
        "-fPIC",
        "-o",
        output_so,
    ] + obj_files

    if sys.platform == "darwin":
        cmd.insert(3, f"-Wl,-install_name,@rpath/{os.path.basename(output_so)}")
    else:
        cmd.insert(3, f"-Wl,-soname,{os.path.basename(output_so)}")
        cmd.insert(4, "-Wl,--allow-multiple-definition")

    for lib_dir in deduped_lib_dirs:
        cmd.extend(
            [
                f"-L{lib_dir}",
                f"-Wl,-rpath,{lib_dir}",
            ]
        )
    omp_link_arg = openmp_runtime_lib if openmp_runtime_lib else "-lomp"
    cmd.extend([omp_link_arg, "-lmlir_c_runner_utils", "-lm"])

    print(f"[link] {os.path.basename(output_so)}", file=sys.stderr)
    subprocess.check_call(cmd)


def partitioned_runtime_objects(
    output_dir: str,
    config: dict,
    prefill_only: bool = False,
) -> list[str]:
    """Return the object files needed by the runtime partitioned .so."""
    if is_tiered_kv_cache(config):
        patterns = [
            r"^subgraph0_prefill_\d+_\d+\.o$",
            r"^subgraph0_decode_\d+_\d+\.o$",
            r"^subgraph0_decode_\d+\.o$",
            r"^forward_prefill_\d+\.o$",
            r"^forward_decode_\d+\.o$",
        ]
        if prefill_only:
            patterns = [
                r"^subgraph0_prefill_\d+_\d+\.o$",
                r"^forward_prefill_\d+\.o$",
                r"^subgraph_decode\.o$",
                r"^forward_decode\.o$",
            ]
        obj_files = [
            os.path.join(output_dir, name)
            for name in os.listdir(output_dir)
            if any(re.match(pattern, name) for pattern in patterns)
        ]
        obj_files.sort()
        return obj_files

    patterns = [
        r"^subgraph0_prefill\d+\.o$",
        r"^subgraph0_decode\d+\.o$",
    ]
    if prefill_only:
        patterns = [
            r"^subgraph0_prefill\d+\.o$",
            r"^subgraph_decode\.o$",
        ]

    obj_files = []
    for name in os.listdir(output_dir):
        if any(re.match(pattern, name) for pattern in patterns):
            obj_files.append(os.path.join(output_dir, name))
    obj_files.sort()

    for name in ("forward_decode.o", "forward_prefill.o"):
        path = os.path.join(output_dir, name)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing partitioned runtime object: {path}"
            )
        obj_files.append(path)

    return obj_files


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="MLIR → .o compilation pipeline (replaces CMake macros)."
    )
    parser.add_argument(
        "--config", required=True, help="Full model config JSON"
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--compile-all",
        action="store_true",
        help="Compile all 4 MLIR files from config",
    )
    mode.add_argument(
        "--compile-partitioned",
        action="store_true",
        help="Compile per-layer MLIR files emitted under layer_partitioned",
    )
    mode.add_argument("--input", help="Single MLIR file to compile")

    parser.add_argument("--output", help="Output .o file (single-file mode)")
    parser.add_argument(
        "--stage-role",
        help="Named forward/subgraph role for a single file compiled from a spec",
    )
    parser.add_argument(
        "--pipeline",
        choices=["standard", "forward", "subgraph", "subgraph_decode"],
        help="Pipeline type (single-file mode)",
    )
    parser.add_argument(
        "--mlir-dir", help="Directory with MLIR files (compile-all)"
    )
    parser.add_argument(
        "--output-dir", help="Output directory for .o (compile-all)"
    )
    parser.add_argument(
        "--buddy-opt", required=True, help="Path to buddy-opt binary"
    )
    parser.add_argument(
        "--llvm-tools-dir",
        required=True,
        help="Directory containing mlir-opt, llc, etc.",
    )
    parser.add_argument(
        "--llc-attrs", default="-mcpu=native", help="LLC attributes string"
    )
    parser.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=1,
        help="Parallel jobs (compile-all mode)",
    )
    parser.add_argument(
        "--link",
        action="store_true",
        help="Also link .o → .so after compilation",
    )
    parser.add_argument("--cxx", default="c++", help="C++ compiler for linking")
    parser.add_argument(
        "--extra-obj",
        action="append",
        default=[],
        help="Another object file to link (repeatable), e.g. the VLEN check "
        "of runtime/rvv/BuddyRvvVlen.c",
    )
    parser.add_argument(
        "--llvm-lib-dir", default="", help="LLVM library directory"
    )
    parser.add_argument(
        "--openmp-runtime-lib",
        default="",
        help="Full path to the OpenMP runtime library used for linking",
    )
    parser.add_argument(
        "--output-so",
        help="Output shared library path when --link is used",
    )
    parser.add_argument(
        "--partitioned-prefill-only",
        action="store_true",
        help=(
            "With --compile-partitioned, compile partitioned prefill but keep "
            "decode from --full-mlir-dir."
        ),
    )
    parser.add_argument(
        "--full-mlir-dir",
        help="Directory containing whole-graph MLIR files for mixed partitioning",
    )

    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    if args.stage_role is not None:
        from gen_config import derive_named_stage

        if (
            not args.input
            or not args.output
            or args.pipeline not in ("forward", "subgraph")
        ):
            parser.error(
                "--stage-role requires a single named forward or subgraph"
            )
        stage = derive_named_stage(config, args.stage_role)
        run_pipeline(
            build_named_stages(stage, args.pipeline, args.llc_attrs),
            args.input,
            args.output,
            args.buddy_opt,
            args.llvm_tools_dir,
        )
        return

    if args.compile_all:
        if not args.mlir_dir or not args.output_dir:
            parser.error("--compile-all requires --mlir-dir and --output-dir")

        compile_all(
            config=config,
            mlir_dir=args.mlir_dir,
            output_dir=args.output_dir,
            buddy_opt=args.buddy_opt,
            llvm_dir=args.llvm_tools_dir,
            llc_attrs=args.llc_attrs,
            jobs=args.jobs,
        )

        if args.link:
            output_so = args.output_so or os.path.join(
                args.output_dir, config["compilation"]["so_name"]
            )

            obj_files = []
            for _key, _mlir_name, obj_name in compile_entries(config):
                obj_files.append(os.path.join(args.output_dir, obj_name))

            link_shared_lib(
                obj_files=obj_files + args.extra_obj,
                output_so=output_so,
                cxx=args.cxx,
                llvm_lib_dir=args.llvm_lib_dir,
                openmp_runtime_lib=args.openmp_runtime_lib,
            )
    elif args.compile_partitioned:
        if not args.mlir_dir or not args.output_dir:
            parser.error(
                "--compile-partitioned requires --mlir-dir and --output-dir"
            )

        compile_partitioned(
            config=config,
            mlir_dir=args.mlir_dir,
            output_dir=args.output_dir,
            buddy_opt=args.buddy_opt,
            llvm_dir=args.llvm_tools_dir,
            llc_attrs=args.llc_attrs,
            jobs=args.jobs,
            prefill_only=args.partitioned_prefill_only,
            full_mlir_dir=args.full_mlir_dir,
        )
        if args.link:
            output_so = args.output_so or os.path.join(
                args.output_dir, config["compilation"]["so_name"]
            )
            link_shared_lib(
                obj_files=partitioned_runtime_objects(
                    args.output_dir,
                    config,
                    prefill_only=args.partitioned_prefill_only,
                )
                + args.extra_obj,
                output_so=output_so,
                cxx=args.cxx,
                llvm_lib_dir=args.llvm_lib_dir,
                openmp_runtime_lib=args.openmp_runtime_lib,
            )
    else:
        if not args.output or not args.pipeline:
            parser.error("Single-file mode requires --output and --pipeline")

        num_threads = config["compilation"]["num_threads"]
        variant = config.get("variant", "f32")
        stages = build_stages(
            args.pipeline,
            num_threads,
            args.llc_attrs,
            variant,
            is_tiered_kv_cache(config),
            config.get("decode_pack"),
            bool(config.get("arena", False)),
            bool(config.get("prefill_chunk")),
            ime=config["compilation"].get("ime"),
            prefill=config["compilation"].get("prefill"),
            decode=config["compilation"].get("decode"),
        )

        print(
            f"[compile] {os.path.basename(args.input)} → {os.path.basename(args.output)} "
            f"(pipeline={args.pipeline})",
            file=sys.stderr,
        )
        run_pipeline(
            stages, args.input, args.output, args.buddy_opt, args.llvm_tools_dir
        )
        print("[compile] Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
