# REQUIRES: transformers-qwen4
# RUN: %PYTHON %s buddy-opt %openmp_runtime_dir 2>&1 | FileCheck %s

"""Compile and check an MTP session, including an intentionally broken repair."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
MODEL = REPO / "models/qwen4_moe"
FIXTURES = Path(__file__).resolve().parent / "Inputs/qwen4"
CODEGEN = REPO / "tools/buddy-codegen"
sys.path[:0] = [
    str(FIXTURES),
    str(CODEGEN),
]

import toy  # noqa: E402

# isort: split
import compile_pipeline  # noqa: E402
import torch  # noqa: E402
from gen_config import gen_config  # noqa: E402
from import_model import import_model  # noqa: E402
from qwen4_moe import Qwen4MtpWeights  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402


def build_fixture(directory, buddy_opt, omp_dir):
    checkpoint = directory / "checkpoint"
    toy.make_checkpoint(checkpoint)
    weights_path = checkpoint / "model.safetensors"
    old_config = checkpoint / "config.json"
    config_json = json.loads(old_config.read_text())
    config_json["indexer_budget"] = 160
    old_config.write_text(json.dumps(config_json) + "\n")
    # random_model fixes the seed, including for the MTP weights below.
    weights = Qwen4MtpWeights(toy.random_model().config)
    with torch.no_grad():
        for parameter in weights.parameters():
            parameter.normal_(0, 0.05)
    tensors = load_file(weights_path)
    tensors.update(
        {f"mtp.{name}": value for name, value in weights.state_dict().items()}
    )
    staged = checkpoint / "with-mtp.safetensors"
    save_file(tensors, staged, metadata={"format": "pt"})
    staged.replace(weights_path)

    spec = json.loads((MODEL / "specs/k3_w4g32_mtp2.json").read_text())
    spec.update(
        hf_model_path="checkpoint",
        max_token_len=160,
        prefill_chunk=64,
        mtp_vocab=512,
    )
    output = directory / "model"
    output.mkdir()
    with chdir(directory):
        config = gen_config(spec, "checkpoint/config.json")
        (output / "config.json").write_text(json.dumps(config) + "\n")
        import_model(config, str(output), emulate_ime=True)
    abi = json.loads((output / "qwen4_abi.json").read_text())["mtp"]
    assert abi["forward_mtp_draft"] == {
        "inputs": ["embeds", "streams", "cache_position", "k_cache", "v_cache"],
        "results": ["k_cache", "v_cache", "streams", "mixed"],
    }
    pipelines = config["compilation"]["pipelines"]
    pipelines["k3_kernels"] = "kernels"
    pipelines.pop("k3_kernels_ime")
    llvm = Path(shutil.which("llc")).resolve().parent.parent
    objs = output / "obj"
    compile_pipeline.compile_all(
        config,
        str(output),
        str(objs),
        str(buddy_opt),
        str(llvm / "bin"),
        "-mcpu=native",
        4,
    )
    cc = shlex.split(os.environ.get("CC", "cc"))
    subprocess.run(
        [
            *cc,
            "-O2",
            "-fPIC",
            "-c",
            REPO / "runtime/arena/BuddyArena.c",
            "-o",
            objs / "arena.o",
        ],
        check=True,
    )
    omp = omp_dir / (
        "libomp.dylib" if sys.platform == "darwin" else "libomp.so"
    )
    compile_pipeline.link_shared_lib(
        [str(p) for p in sorted(objs.glob("*.o"))],
        str(output / "model.so"),
        llvm_lib_dir=str(llvm / "lib"),
        openmp_runtime_lib=str(omp),
    )
    gen = output / "generated"
    subprocess.run(
        [
            sys.executable,
            MODEL / "codegen/gen_session.py",
            "--config",
            output / "config.json",
            "--abi",
            output / "qwen4_abi.json",
            "--ngram",
            output / "qwen4_ngram.json",
            "--output-dir",
            gen,
        ],
        check=True,
    )
    return output, abi


def check_session(output, build, abi, *, perturb=False):
    generated = output / "generated"
    text = (generated / "ModelSession.cpp").read_text()
    anchor = "  impl_->observeMtp(targetHidden, position_, count, history_, mtpPrompt, chunk);"
    assert text.count(anchor) == 1
    text = (
        "#include <cstdint>\n"
        "extern void captureMtpPromptHidden(int, int, const float *, intptr_t);\n"
        + text.replace(
            anchor,
            "  if (mtpPrompt && impl_->mtp)\n"
            "    ::captureMtpPromptHidden(position_, count, targetHidden.aligned + "
            "targetHidden.offset, targetHidden.strides[0]);\n" + anchor,
        )
    )
    if perturb:
        original = "impl.mtp->row(i, start + i, target_.verifyHidden(i)"
        assert text.count(original) == 1
        text = text.replace(
            original, original.replace("start + i", "start + i + 1")
        )
    source = output / ("negative.cpp" if perturb else "check.cpp")
    source.write_text(text)
    binary = source.with_suffix("")
    cxx = shlex.split(os.environ.get("CXX", "c++"))
    subprocess.run(
        [
            *cxx,
            "-std=c++17",
            "-O2",
            f"-I{generated}",
            f"-I{REPO / 'runtime/include'}",
            f"-I{REPO / 'frontend/Interfaces'}",
            f"-I{build / 'runtime/include'}",
            f"-I{MODEL}",
            f"-I{MODEL / 'include'}",
            FIXTURES / "mtp_check.cpp",
            source,
            build / "lib/libbuddy_runtime_llm.a",
            "-ldl",
            "-o",
            binary,
        ],
        check=True,
    )
    args = [binary, output, str(abi["embedding_f32_offset"])]
    if perturb:
        result = subprocess.run(
            [*args, "negative"], text=True, capture_output=True
        )
        print(result.stdout, end="")
        print(result.stderr, end="")
        assert (
            result.returncode == 1
            and "MTP repair differs from one-row draft KV" in result.stderr
        )
    else:
        subprocess.run(args, check=True)


def main():
    buddy_opt = Path(shutil.which(sys.argv[1])).resolve()
    omp_dir = Path(sys.argv[2]).resolve()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with TemporaryDirectory() as tmp:
        output, abi = build_fixture(Path(tmp), buddy_opt, omp_dir)
        check_session(output, buddy_opt.parent.parent, abi)
        check_session(output, buddy_opt.parent.parent, abi, perturb=True)
    print("MTP session passed output, prefill, repair and draft checks")


if __name__ == "__main__":
    main()

# CHECK: commits of 1, 2 and 3 rows preserved every repaired K/V bit
# CHECK: prompt 149 generation identical
# CHECK: prompt 151 generation identical
# CHECK: Three REPL outputs and per-request MTP statistics agree
# CHECK: MTP repair differs from one-row draft KV
# CHECK: MTP session passed output, prefill, repair and draft checks
