#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.

"""Compare full MMS synthesis and isolated vocoder windows with PyTorch."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel


class SynthesisNoise(torch.overrides.TorchFunctionMode):
    """Replay just the two sampled noise tensors in the unmodified VitsModel."""

    def __init__(self, path):
        super().__init__()
        self.draws = [
            torch.from_numpy(np.fromfile(path / key, dtype=np.float32))
            for key in ("duration_noise", "prior_noise")
        ]
        for draw in self.draws:
            assert torch.isfinite(draw).all() and torch.count_nonzero(draw)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.randn or func is torch.randn_like:
            shape = args if func is torch.randn else args[0].shape
            return self.draws.pop(0).reshape(shape)
        return func(*args, **(kwargs or {}))


def compare_speech(reference, tokenizer, text, path, spec):
    ids = tokenizer(text, return_tensors="pt").input_ids
    np.testing.assert_array_equal(
        np.fromfile(path / "ids", dtype=np.int64), ids[0]
    )
    captured = {}
    hooks = [
        reference.text_encoder.register_forward_hook(
            lambda _, args, out: captured.update(encoder=out)
        ),
        reference.duration_predictor.conv_proj.register_forward_hook(
            lambda _, args, out: captured.update(condition=out)
        ),
        reference.duration_predictor.register_forward_hook(
            lambda _, args, out: captured.update(log_duration=out)
        ),
        reference.flow.register_forward_pre_hook(
            lambda _, args: captured.update(prior=args[0])
        ),
    ]
    try:
        with torch.no_grad(), SynthesisNoise(path) as noise:
            result = reference(ids)
            assert not noise.draws
    finally:
        for hook in hooks:
            hook.remove()

    def read(key):
        return np.fromfile(path / key, dtype=np.float32)

    errors = {}

    def check(key, actual, expected, atol, rtol=0):
        expected = expected.detach().contiguous().numpy().reshape(-1)
        actual = actual.reshape(-1)
        assert actual.shape == expected.shape and np.isfinite(actual).all()
        delta = actual.astype(np.float64) - expected
        errors[key] = {
            "atol": atol,
            "rtol": rtol,
            "max_abs": float(np.max(np.abs(delta))),
            "rmse": float(np.sqrt(np.mean(delta**2))),
        }
        print(key, errors[key], flush=True)
        np.testing.assert_allclose(
            actual, expected, atol=atol, rtol=rtol, err_msg=key
        )

    enc = captured["encoder"]
    stats = torch.cat(
        (
            enc.prior_means.transpose(1, 2),
            enc.prior_log_variances.transpose(1, 2),
            captured["condition"],
        ),
        dim=1,
    )
    compiled = read("encoder").reshape(1, -1, spec["max_tokens"])[
        :, :, : ids.shape[1]
    ]
    check("encoder", compiled, stats, 1e-4)
    duration = read("log_duration")
    check("log_duration", duration, captured["log_duration"], 1e-4)
    counts = captured["log_duration"].exp().ceil().long().flatten().numpy()
    np.testing.assert_array_equal(
        np.fromfile(path / "alignment", dtype=np.uintp),
        np.repeat(np.arange(ids.shape[1]), counts),
    )
    check("prior", read("prior"), captured["prior"], 1e-4)
    check("spectrogram", read("spectrogram"), result.spectrogram, 1e-4)
    # Decode the exact same full spectrogram to isolate window-boundary
    # errors from accumulated rounding in the preceding neural stages.
    latents = torch.from_numpy(read("spectrogram")).reshape_as(
        result.spectrogram
    )
    with torch.no_grad():
        decoded = reference.decoder(latents)
    audio = read("audio")
    check("windowed_decoder", audio, decoded, 1e-4, 1e-3)
    check("audio", audio, result.waveform, 5e-4)
    assert errors["audio"]["rmse"] <= 2e-5, errors["audio"]
    return errors, result.waveform[0].numpy()


def check_text_inputs(reference, tokenizer, samples, spec, package, args, env):
    checks = []
    for index, sample in enumerate(samples):
        text, seed = sample["text"], index + 1
        path = args.output_dir.resolve() / f"speech{index}"
        subprocess.run(
            [
                *args.trace,
                str(package),
                str(path),
                str(seed),
                text,
            ],
            check=True,
            env=env,
            timeout=args.timeout,
            cwd=package.parent,
        )
        errors, waveform = compare_speech(
            reference, tokenizer, text, path, spec
        )
        result = cli_run(args, package, text, env, seed)
        result.check_returncode()
        audio = json.loads(result.stdout)
        assert audio["sample_rate"] == spec["sample_rate"]
        assert audio["n_samples"] == waveform.size
        np.testing.assert_array_equal(
            np.asarray(audio["audio"], dtype=np.float32),
            np.fromfile(path / "audio", dtype=np.float32),
        )
        sf.write(
            path / "reference.wav",
            waveform,
            spec["sample_rate"],
            subtype="FLOAT",
        )
        sf.write(
            path / "compiled.wav",
            audio["audio"],
            spec["sample_rate"],
            subtype="FLOAT",
        )
        checks.append(
            {
                "id": sample["id"],
                "text": text,
                "seed": seed,
                "samples": waveform.size,
                "errors": errors,
            }
        )
        print("PASS text", sample["id"], waveform.size, flush=True)
    return checks


def cli_run(args, package, prompt, env, seed=0):
    return subprocess.run(
        [
            *args.cli,
            "--model",
            package,
            "--prompt",
            prompt,
            "--seed",
            str(seed),
            "--no-stats",
        ],
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        timeout=args.timeout,
        env=env,
        cwd=package.parent,
    )


def check_invalid_manifests(args, model_dir, output, latent_file, env, spec):
    manifest = (model_dir / "generated/mms.mlir").read_text()
    # Keep the real compiled kernel and weights; change only their metadata.
    manifest = manifest.replace('"file:', f'"file:{model_dir}/')
    cases = {
        "missing_flow_size": ("flow_size", None),
        "empty_flow_size": ("flow_size", ""),
        "negative_flow_size": ("flow_size", "-1"),
        "zero_params_size": ("params_size", "0"),
        "missing_encoder": ("encoder_params", None),
        "invalid_duration": ("duration_params", "1"),
        "mismatched_tokens": ("max_tokens", str(spec["max_tokens"] - 1)),
        "mismatched_flow": ("flow_window", str(spec["flow_window"] + 1)),
        "mismatched_speech": ("speech_window", str(spec["speech_window"] + 1)),
        "short_flow_window": ("flow_window", "64"),
        "short_speech_window": ("speech_window", "26"),
        "trailing_characters": ("max_seq_len", f"{spec['max_seq_len']}x"),
        "tensor_size_overflow": ("flow_size", str(np.iinfo(np.intp).max)),
        "inconsistent_waveform": (
            "audio_buffer_size",
            str(spec["max_seq_len"] * int(np.prod(spec["upsample_rates"])) + 1),
        ),
    }
    for label, (key, value) in cases.items():
        lines = manifest.splitlines(keepends=True)
        matching = [
            i
            for i, line in enumerate(lines)
            if line.strip().startswith(key + " =")
        ]
        if len(matching) != 1:
            raise AssertionError(
                f"expected one {key} attribute in the built manifest"
            )
        lines[matching[0]] = (
            "" if value is None else f'    {key} = "{value}",\n'
        )
        source = output / f"invalid_{label}.mlir"
        source.write_text("".join(lines))
        package = source.with_suffix(".rax")
        subprocess.run(
            [args.rax_pack, source, "-o", package],
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        result = cli_run(args, package, latent_file, env)
        (output / f"invalid_{label}.log").write_text(
            result.stdout + result.stderr
        )
        if result.returncode != 1 or "MMSRunner:" not in result.stderr:
            raise AssertionError(
                f"invalid {label} was not rejected cleanly: {result}"
            )
    return list(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "models/mms/specs/f32.json",
    )
    parser.add_argument("--local-model", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--buddy-cli", type=Path, required=True)
    parser.add_argument(
        "--emulator", help="User-mode emulator for target binaries"
    )
    parser.add_argument(
        "--rax-pack", type=Path, help="Host rax-pack executable"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--text", action="append", help="Repeat for additional English texts"
    )
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-3)
    args = parser.parse_args()

    torch.set_num_threads(4)
    spec = json.loads(args.spec.read_text())
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_dir = args.model_dir.resolve()
    cli = args.buddy_cli.resolve()
    prefix = [args.emulator] if args.emulator else []
    args.cli = [*prefix, cli]
    args.trace = [*prefix, cli.with_name("mms-synthesis-test")]
    args.rax_pack = args.rax_pack or cli.with_name("rax-pack")
    args.timeout = 10800 if args.emulator else 900
    reference = VitsModel.from_pretrained(
        args.local_model, local_files_only=True, dtype=torch.float32
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(
        args.local_model, local_files_only=True
    )
    corpus = json.loads(
        (Path(__file__).parent / "validation_texts.json").read_text()
    )
    samples = (
        [
            {"id": f"custom-{i}", "text": text}
            for i, text in enumerate(args.text)
        ]
        if args.text
        else corpus["samples"]
    )
    frames = int(spec["max_seq_len"])
    rate = int(reference.config.sampling_rate)
    package_dir = output / "relocated"
    package_dir.mkdir(exist_ok=True)
    package = package_dir / "mms.rax"
    shutil.copy2(model_dir / "mms.rax", package)
    env = dict(os.environ, BUDDY_RAX_PAYLOAD_DIR=str(output / "payload"))
    env.pop("LD_LIBRARY_PATH", None)

    speech = check_text_inputs(
        reference, tokenizer, samples, spec, package, args, env
    )

    def spectrogram(sample):
        inputs = tokenizer(sample["text"], return_tensors="pt")
        synthesis = reference(**inputs)
        if not torch.isfinite(synthesis.waveform).all():
            raise AssertionError("VITS produced a non-finite waveform")
        return synthesis.spectrogram

    cases = []
    with torch.no_grad():
        for text_index, sample in enumerate(samples):
            torch.manual_seed(text_index)
            full_latents = spectrogram(sample)
            # Short custom speech is valid. Use a full transcript for
            # the separate fixed-length vocoder check when needed.
            if args.text and full_latents.shape[-1] < frames:
                sample = corpus["samples"][0]
                full_latents = spectrogram(sample)
            if full_latents.shape[-1] < frames:
                raise ValueError(
                    "text is too short for the requested latent window"
                )
            last_start = full_latents.shape[-1] - frames
            for start in sorted({0, last_start // 2, last_start}):
                name = f"text{text_index}_frame{start}"
                window = full_latents[:, :, start : start + frames].contiguous()
                expected = reference.decoder(window, None).squeeze().numpy()
                actual_latents = window.numpy().copy()
                raw = subprocess.run(
                    [*args.trace, package],
                    input=actual_latents.tobytes(),
                    stdout=subprocess.PIPE,
                    env=env,
                    check=True,
                    timeout=args.timeout,
                )
                actual = np.frombuffer(raw.stdout, dtype=np.float32)
                if (
                    actual.shape != expected.shape
                    or not np.isfinite(actual).all()
                ):
                    raise AssertionError(f"{name}: invalid compiled waveform")
                np.testing.assert_allclose(
                    actual, expected, atol=args.atol, rtol=args.rtol
                )
                latent_file = output / f"{name}.f32"
                actual_latents.tofile(latent_file)
                last_latents = actual_latents
                result = cli_run(args, package, latent_file, env)
                (output / f"{name}.cli.log").write_text(
                    result.stdout + result.stderr
                )
                if result.returncode:
                    raise RuntimeError(
                        f"{name}: buddy-cli failed: {result.stderr}"
                    )
                summary = json.loads(result.stdout)
                assert summary["n_samples"] == actual.size
                np.testing.assert_allclose(
                    summary["first"], actual[:8], atol=1e-6, rtol=1e-5
                )
                for key, value in (
                    ("min", actual.min()),
                    ("max", actual.max()),
                    ("mean", actual.astype(np.float64).mean()),
                    (
                        "rms",
                        np.sqrt(np.mean(actual.astype(np.float64) ** 2)),
                    ),
                ):
                    np.testing.assert_allclose(
                        summary[key], value, atol=1e-6, rtol=1e-5
                    )
                error = actual.astype(np.float64) - expected
                cases.append(
                    {
                        "name": name,
                        "transcript_id": sample["id"],
                        "text": sample["text"],
                        "samples": actual.size,
                        "max_abs_error": float(np.max(np.abs(error))),
                        "rmse": float(np.sqrt(np.mean(error**2))),
                    }
                )
                expected.tofile(output / f"{name}.reference.f32")
                sf.write(
                    output / f"{name}.reference.wav",
                    expected,
                    rate,
                    subtype="FLOAT",
                )
                sf.write(
                    output / f"{name}.compiled.wav",
                    actual,
                    rate,
                    subtype="FLOAT",
                )
                print(json.dumps(cases[-1]), flush=True)

    # Invalid inputs are derived from the real model's latents.
    invalid_cases = {
        "truncated": last_latents.ravel()[:-1],
        "extra_sample": np.append(
            last_latents.ravel(), last_latents.ravel()[-1]
        ),
    }
    for label, value in (("nan", np.nan), ("infinity", np.inf)):
        invalid = last_latents.copy()
        invalid.flat[0] = value
        invalid_cases[label] = invalid
    for label, invalid in invalid_cases.items():
        path = output / f"invalid_{label}.f32"
        invalid.astype(np.float32).tofile(path)
        result = cli_run(args, package, path, env)
        if result.returncode != 1 or "MMSRunner:" not in result.stderr:
            raise AssertionError(
                f"invalid {label} was not rejected cleanly: {result}"
            )

    bad_weights = output / "truncated-weights.data"
    shutil.copyfile(model_dir / spec["weight_file"], bad_weights)
    with bad_weights.open("r+b") as stream:
        stream.truncate(
            bad_weights.stat().st_size - np.dtype(np.float32).itemsize
        )
    bad_weight_result = subprocess.run(
        [
            *args.cli,
            "--runner-so",
            str(model_dir / "mms_runner.so"),
            "--model-so",
            str(model_dir / spec["so_name"]),
            "--weights",
            str(bad_weights),
            "--prompt",
            str(latent_file),
            "--no-stats",
        ],
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        timeout=30,
        env=env,
    )
    if (
        bad_weight_result.returncode != 1
        or "weight file size does not match params_size"
        not in bad_weight_result.stderr
    ):
        raise AssertionError(
            f"truncated weights were not rejected: {bad_weight_result}"
        )

    invalid_manifests = check_invalid_manifests(
        args, model_dir, output, latent_file, env, spec
    )

    weights = {}
    for name in (spec["weight_file"], "text.data", "vocab.json"):
        with (model_dir / name).open("rb") as file:
            weights[name] = hashlib.file_digest(file, "sha256").hexdigest()
    report = {
        "model_id": spec["model_id"],
        "spec_revision": spec.get("model_revision"),
        "export_sha256": weights,
        "dataset": "custom" if args.text else corpus["dataset"],
        "dataset_split": None if args.text else corpus["split"],
        "max_seq_len": frames,
        "max_tokens": spec["max_tokens"],
        "sampling_rate": rate,
        "torch": torch.__version__,
        "atol": args.atol,
        "rtol": args.rtol,
        "cases": cases,
        "speech": speech,
        "invalid_inputs_rejected": list(invalid_cases),
        "truncated_weights_rejected": True,
        "invalid_manifests_rejected": invalid_manifests,
        "relocated_package": "passed",
    }
    (output / "accuracy.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"PASS: {len(speech)} text inputs, {len(cases)} windows, relocated CLI package, "
        f"{len(invalid_cases)} invalid inputs, truncated weights and "
        f"{len(invalid_manifests)} invalid manifests"
    )


if __name__ == "__main__":
    main()
