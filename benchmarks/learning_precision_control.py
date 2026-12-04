"""Verify the accurate backward on the original Cartesian relation benchmark.

Example: python benchmarks/learning_precision_control.py --n 2048 --output control.json
This is a correctness control, not a timed benchmark. It materializes N squared pairs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def main() -> None:
    """Compare native and accurate FP32 gradients with the analytical FP64 reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True, help="Individuals per Cartesian domain.")
    parser.add_argument(
        "--output", type=Path, required=True, help="JSON results, including gradients."
    )
    parser.add_argument("--threads", type=int, default=4, help="Torch and NumPy CPU thread count.")
    args = parser.parse_args()
    if args.n < 1 or args.threads < 1:
        parser.error("--n and --threads must be positive")

    # Configure both numerical runtimes before importing either of them.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    os.environ["LTN_BACKEND"] = "torch"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    checkout = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(checkout))

    import numpy as np
    import torch
    from learning_precision_ops import linear
    from performance_precision import check_finite_differences, data, errors, reference

    import ltn

    assert Path(ltn.__file__).resolve().is_relative_to(checkout), ltn.__file__
    ltn.set_backend("torch")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    finite_differences = check_finite_differences()
    x, y, initial_weight, initial_bias = data(args.n)
    expected_sat, expected_weight_gradient, expected_bias_gradient = reference(
        x, y, initial_weight, initial_bias
    )
    features = torch.cat(
        (
            torch.from_numpy(x).repeat_interleave(args.n, dim=0),
            torch.from_numpy(y).repeat(args.n, 1),
        ),
        dim=1,
    )
    exists = ltn.fuzzy_ops.Aggreg_pMean(p=6, stable=True)
    forall = ltn.fuzzy_ops.Aggreg_pMeanError(p=2, stable=True)

    def evaluate(accurate: bool) -> tuple[dict[str, Any], torch.Tensor]:
        weight = torch.tensor(initial_weight, requires_grad=True)
        bias = torch.tensor(initial_bias, requires_grad=True)
        logits = linear(features, weight, bias, accurate=accurate)
        probabilities = torch.sigmoid(logits).reshape(args.n, args.n)
        sat = forall(exists(probabilities, axis=1), axis=0)
        weight_gradient, bias_gradient = torch.autograd.grad(1.0 - sat, (weight, bias))
        value = sat.detach().item()
        return {
            "satisfaction": value,
            "reference_satisfaction": expected_sat,
            "satisfaction_abs_error": abs(value - expected_sat),
            "satisfaction_tolerance_passed": bool(
                np.isclose(value, expected_sat, rtol=3e-4, atol=3e-6)
            ),
            "weight_gradient": errors(weight_gradient.numpy(), expected_weight_gradient),
            "bias_gradient": errors(bias_gradient.numpy(), expected_bias_gradient),
        }, logits.detach()

    native, native_logits = evaluate(False)
    accurate, accurate_logits = evaluate(True)
    checks = {
        "identical_native_forward": torch.equal(native_logits, accurate_logits),
        "identical_satisfaction": native["satisfaction"] == accurate["satisfaction"],
        "accurate_weight_gradient": accurate["weight_gradient"][
            "original_benchmark_tolerance_passed"
        ],
        "accurate_bias_gradient": accurate["bias_gradient"]["original_benchmark_tolerance_passed"],
        "accurate_satisfaction": accurate["satisfaction_tolerance_passed"],
    }
    report = {
        "kind": "original_relation_positive_control",
        "n": args.n,
        "pairs": args.n**2,
        "seed": 20261202,
        "formula": "forall x: exists y: sigmoid([x,y] @ weight + bias)",
        "operators": {"exists_p": 6, "forall_p": 2, "stable": True, "eps": 1e-4},
        "dtype": "float32",
        "reference_dtype": "float64",
        "accurate_pair_chunk_rows": 65536,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "ltn_checkout": str(checkout),
        "tolerance": {"rtol": 3e-4, "atol": 3e-6},
        "initial_weight": initial_weight.tolist(),
        "initial_bias": initial_bias.tolist(),
        "finite_differences": finite_differences,
        "variants": {"native": native, "accurate": accurate},
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    # Native FP32 error is observational: hardware/libraries may accumulate it differently.
    if not all(checks.values()):
        raise AssertionError(f"Accurate backward positive control failed: {checks}")


if __name__ == "__main__":
    main()
