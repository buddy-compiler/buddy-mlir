#!/usr/bin/env python3
"""Run native PyTorch CPU smoke checks for the macOS ARM64 compatibility CI."""

import argparse
import json
import platform
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    result = {
        "scope": "Native PyTorch CPU/AOT eager smoke; separate from Buddy and MPS",
        "system": platform.system(),
        "machine": platform.machine(),
        "macos_version": platform.mac_ver()[0],
        "python": sys.version,
        "torch": None,
        "checks": [],
        "passed": False,
    }
    try:
        if result["system"] != "Darwin" or result["machine"] != "arm64":
            raise RuntimeError("This check requires native macOS ARM64")
        if int(result["macos_version"].split(".")[0]) < 14:
            raise RuntimeError(
                "Current PyTorch ARM64 wheels require macOS 14 or newer"
            )

        import torch

        result["torch"] = str(torch.__version__)
        a = torch.arange(12, dtype=torch.float64).reshape(3, 4)
        b = torch.arange(20, dtype=torch.float64).reshape(4, 5)
        expected = torch.tensor(
            [
                [
                    sum((4 * i + k) * (5 * k + j) for k in range(4))
                    for j in range(5)
                ]
                for i in range(3)
            ],
            dtype=torch.float64,
        )
        torch.testing.assert_close(a @ b, expected, rtol=0, atol=0)
        result["checks"].append(
            "float64 matmul matches independent integer sums"
        )

        values = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float32)
        compiled = torch.compile(
            lambda x: torch.relu(2 * x + 1),
            backend="aot_eager",
            fullgraph=True,
        )
        torch.testing.assert_close(
            compiled(values), torch.tensor([0.0, 1.0, 7.0]), rtol=0, atol=0
        )
        result["checks"].append("TorchDynamo/AOT eager affine + ReLU")

        x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        (x * x).sum().backward()
        torch.testing.assert_close(
            x.grad, torch.tensor([2.0, 4.0, 6.0]), rtol=0, atol=0
        )
        result["checks"].append("autograd square gradient")
        result["passed"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
