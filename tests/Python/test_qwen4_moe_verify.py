# REQUIRES: transformers-qwen4
# RUN: %PYTHON %s buddy-opt %openmp_runtime_dir 2>&1 | FileCheck %s

"""Bitwise comparison of a native verify-and-commit session with decode."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "Inputs/qwen4"
sys.path[:0] = [str(FIXTURES), str(REPO / "tools/buddy-codegen")]

import compile_pipeline  # noqa: E402
import toy  # noqa: E402


def compile_check(output, build_dir, binary_name="verify_check", source=None):
    generated = output / "generated"
    source = source or generated / "ModelSession.cpp"
    cxx = shlex.split(os.environ.get("CXX", "c++"))
    binary = output / binary_name
    subprocess.run(
        [
            *cxx,
            "-std=c++17",
            "-O2",
            f"-I{generated}",
            f"-I{REPO / 'runtime/include'}",
            f"-I{build_dir / 'runtime/include'}",
            f"-I{REPO / 'frontend/Interfaces'}",
            str(FIXTURES / "verify_check.cpp"),
            str(source),
            "-ldl",
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


def build_toy(work, buddy_opt, omp_dir, verify_rows=3):
    output = toy.import_toy(
        work, f"verify-{verify_rows}", verify_rows, emulate_ime=True
    )
    config = json.loads((output / "config.json").read_text())
    pipelines = config["compilation"]["pipelines"]
    pipelines["k3_kernels"] = "kernels"
    pipelines.pop("k3_kernels_ime")
    llvm_bin = Path(shutil.which("llc")).resolve().parent
    obj = output / "obj"
    compile_pipeline.compile_all(
        config,
        str(output),
        str(obj),
        str(buddy_opt),
        str(llvm_bin),
        "-mcpu=native",
        4,
    )
    cc = shlex.split(os.environ.get("CC", "cc"))
    arena = obj / "arena.o"
    subprocess.run(
        [
            *cc,
            "-O2",
            "-fPIC",
            "-c",
            str(REPO / "runtime/arena/BuddyArena.c"),
            "-o",
            str(arena),
        ],
        check=True,
    )
    omp = omp_dir / (
        "libomp.dylib" if sys.platform == "darwin" else "libomp.so"
    )
    compile_pipeline.link_shared_lib(
        [str(path) for path in sorted(obj.glob("*.o"))],
        str(output / "model.so"),
        llvm_lib_dir=str(llvm_bin.parent / "lib"),
        openmp_runtime_lib=str(omp),
    )
    return output, compile_check(output, buddy_opt.parent.parent)


def run_check(output, binary, length, steps, seed, *, check=True):
    prompt = output / f"prompt-{length}.txt"
    prompt.write_text(
        " ".join(str((41 + 61 * i) % toy.VOCAB) for i in range(length))
    )
    process = subprocess.run(
        [
            binary,
            output / "model.so",
            output / "arg0-w4g32-f32.data",
            output / "arg0-w4g32-q4.data",
            output / "ngram-q8.data",
            prompt,
            str(steps),
            str(seed),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"prompt={length} seed={seed}\n{process.stdout}", end="", flush=True)
    if process.stderr:
        print(process.stderr, end="", file=sys.stderr, flush=True)
    if check:
        process.check_returncode()
        assert (
            "verify identical" in process.stdout
            and "mixed identical" in process.stdout
        )
    return process


def main():
    buddy_opt = Path(shutil.which(sys.argv[1])).resolve()
    omp_dir = Path(sys.argv[2]).resolve()
    with TemporaryDirectory() as temp:
        output, binary = build_toy(Path(temp), buddy_opt, omp_dir)
        boundary = False
        for length in (1, 19, 70):
            for seed in range(5):
                steps = toy.CTX - length if length == 70 else 19
                result = run_check(output, binary, length, steps, seed)
                boundary |= "boundary=1" in result.stdout
        assert boundary, "no verify batch reached the context boundary exactly"
    print(
        "all 15 verify and mixed pairs identical, including the context boundary"
    )


if __name__ == "__main__":
    main()

# CHECK: all 15 verify and mixed pairs identical, including the context boundary
