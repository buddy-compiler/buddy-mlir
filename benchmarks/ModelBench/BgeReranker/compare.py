"""Compare an FP32 BGE RAX and Transformers on identical query/document pairs."""

import argparse
import json
import os
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--rax", type=Path, required=True)
    p.add_argument("--buddy-cli", type=Path, required=True)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--runs", type=int, default=3)
    args = p.parse_args()
    if (
        min(args.runs, args.threads, args.batch_size) < 1
        or args.warmup < 0
        or args.length < 4
    ):
        p.error("Check runs, threads, batch size, warmup, and length")
    batch = args.batch_size
    pairs = [
        [
            "Where is Paris?",
            ("Paris is in France. " if i % 2 == 0 else "An apple is a fruit. ")
            * args.length,
        ]
        for i in range(batch)
    ]
    repetitions = args.warmup + args.runs
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(args.threads),
        OPENBLAS_NUM_THREADS=str(args.threads),
    )
    with tempfile.TemporaryDirectory() as tmp:
        prompts = Path(tmp) / "pairs.jsonl"
        prompts.write_text(
            "".join(json.dumps(pair) + "\n" for pair in pairs) * repetitions
        )
        proc = subprocess.run(
            [args.buddy_cli, "--model", args.rax, "--prompt-file", prompts],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
    scores = list(map(float, proc.stdout.splitlines()))
    times = re.findall(
        r"pairs=(\d+) tokens=(\d+) forward_ms=([\d.e+-]+) pair_scoring_ms=([\d.e+-]+)",
        proc.stderr,
    )
    if len(times) != repetitions or len(scores) != repetitions * batch:
        raise ValueError(
            "RAX output count differs from the requested batch configuration"
        )
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir
    ).eval()
    forward_times = []
    scoring_times = []
    with torch.inference_mode():
        for _ in range(repetitions):
            start = time.perf_counter()
            inputs = tokenizer(
                [q for q, _ in pairs],
                [d for _, d in pairs],
                padding="max_length",
                truncation=True,
                max_length=args.length,
                return_tensors="pt",
            )
            ready = time.perf_counter()
            expected = model(**inputs).logits.flatten().tolist()
            end = time.perf_counter()
            forward_times.append(1000 * (end - ready))
            scoring_times.append(1000 * (end - start))
    tokens = int(inputs.attention_mask.sum())
    if any(int(n) != batch or int(t) != tokens for n, t, _, _ in times):
        raise ValueError("Effective token count or batch size differs")
    errors = [abs(x - y) for x, y in zip(scores, expected * repetitions)]
    if not all(err <= 0.001 for err in errors):
        raise ValueError(f"FP32 relevance-score check failed: {max(errors)}")

    def metrics(forward, scoring):
        f = statistics.median(forward[args.warmup :])
        s = statistics.median(scoring[args.warmup :])
        return {
            "forward_ms": f,
            "scoring_ms": s,
            "pairs_s": 1000 * batch / s,
            "tokens_s": 1000 * tokens / s,
        }

    print(
        json.dumps(
            {
                "length": args.length,
                "batch": batch,
                "threads": args.threads,
                "precision": "FP32",
                "warmup": args.warmup,
                "runs": args.runs,
                "max_abs_error": max(errors),
                "rax": metrics(
                    [float(x[2]) for x in times], [float(x[3]) for x in times]
                ),
                "transformers": metrics(forward_times, scoring_times),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
