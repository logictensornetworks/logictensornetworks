"""Check the large relation benchmark against independent float64 derivatives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def data(n: int, d: int = 8) -> tuple[np.ndarray, ...]:
    """Reproduce the benchmark's float32 inputs before evaluating them in float64."""
    rng = np.random.default_rng(20261202)
    weight = rng.normal(0.0, 1.0 / np.sqrt(2 * d), (2 * d, 1)).astype(np.float32)
    bias = rng.normal(0.0, 0.02, 1).astype(np.float32)
    x = rng.normal(size=(n, d)).astype(np.float32)
    y = rng.normal(size=(n, d)).astype(np.float32)
    return x, y, weight, bias


def typed_data(n: int, labels: int) -> tuple[np.ndarray, ...]:
    """Reproduce performance_kb's float32 typed domains and linear grounding."""

    def vectors(size: int, offset: int = 0) -> np.ndarray:
        positions = np.arange(offset, offset + size * 8, dtype=np.float32).reshape(size, 8)
        return np.sin((positions + 1.0) * np.float32(0.17)).astype(np.float32)

    weight = np.linspace(-0.35, 0.35, 16, dtype=np.float32).reshape(16, 1)
    bias = np.array([0.07], dtype=np.float32)
    return vectors(n), vectors(labels, offset=n * 8), weight, bias


def reference(
    x: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    chunk_rows: int = 64,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return satisfaction and analytical loss gradients, using bounded row chunks.

    The loss is sqrt(mean((1-a*E)**2)), where E is the sixth power mean of
    a*sigmoid(x*Wx+y*Wy+b)+eps, eps=1e-4 and a=1-eps. Parameters and data are
    cast to float64; the derivative is calculated directly without autograd.
    """
    x, y, weight, bias = [np.asarray(value, dtype=np.float64) for value in (x, y, weight, bias)]
    n, d = x.shape
    m = y.shape[0]
    assert weight.shape == (2 * d, 1) and bias.shape == (1,)
    assert n > 0 and m > 0 and chunk_rows > 0
    eps, a = 1e-4, 1.0 - 1e-4
    left = x @ weight[:d, 0] + bias[0]
    right = y @ weight[d:, 0]

    def probabilities(start: int, end: int) -> np.ndarray:
        logits = left[start:end, None] + right[None, :]
        return np.exp(-np.logaddexp(0.0, -logits))

    exists = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        stable = a * probabilities(start, end) + eps
        exists[start:end] = np.mean(stable**6, axis=1) ** (1.0 / 6.0)
    residual = 1.0 - a * exists
    loss = np.sqrt(np.mean(residual**2))
    assert loss > 0
    loss_to_exists = -a * residual / (n * loss)

    gradient_x = np.zeros(d, dtype=np.float64)
    gradient_y = np.zeros(d, dtype=np.float64)
    gradient_bias = np.float64(0.0)
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        q = probabilities(start, end)
        stable = a * q + eps
        exists_to_q = (a / m) * stable**5 * exists[start:end, None] ** -5
        loss_to_logits = loss_to_exists[start:end, None] * exists_to_q * q * (1.0 - q)
        left_sum = loss_to_logits.sum(axis=1)
        right_sum = loss_to_logits.sum(axis=0)
        gradient_x += x[start:end].T @ left_sum
        gradient_y += y.T @ right_sum
        gradient_bias += left_sum.sum()
    return (
        float(1.0 - loss),
        np.concatenate((gradient_x, gradient_y))[:, None],
        np.array([gradient_bias]),
    )


def check_finite_differences(truth_scale: float = 1.0) -> dict[str, Any]:
    """Validate every analytical parameter derivative on a small rectangular domain."""

    def aggregate(sat: float) -> float:
        # Grounding.sat wraps its single axiom in stable Aggreg_pMeanError(p=2).
        # For sat in [0,1], 1-sqrt((1-a*sat)**2) = a*sat and its derivative is a.
        return sat if truth_scale == 1.0 else 1.0 - np.sqrt((1.0 - truth_scale * sat) ** 2)

    x, y, weight, bias = data(9)
    y = y[:7]
    weight, bias = weight.astype(np.float64), bias.astype(np.float64)
    _, analytic_weight, analytic_bias = reference(x, y, weight, bias, chunk_rows=3)
    analytic_weight *= truth_scale
    analytic_bias *= truth_scale
    step = 1e-5
    numerical_weight = np.empty_like(weight)
    for index in range(weight.size):
        plus, minus = weight.copy(), weight.copy()
        plus[index, 0] += step
        minus[index, 0] -= step
        sat_plus = aggregate(reference(x, y, plus, bias, chunk_rows=3)[0])
        sat_minus = aggregate(reference(x, y, minus, bias, chunk_rows=3)[0])
        numerical_weight[index, 0] = -(sat_plus - sat_minus) / (2 * step)
    numerical_bias = np.array(
        [
            -(
                aggregate(reference(x, y, weight, bias + step)[0])
                - aggregate(reference(x, y, weight, bias - step)[0])
            )
            / (2 * step)
        ]
    )
    np.testing.assert_allclose(analytic_weight, numerical_weight, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(analytic_bias, numerical_bias, rtol=1e-7, atol=1e-9)
    return {
        "passed": True,
        "domain_shape": [len(x), len(y)],
        "central_difference_step": step,
        "weight_max_abs_error": float(np.max(np.abs(analytic_weight - numerical_weight))),
        "bias_abs_error": float(np.abs(analytic_bias - numerical_bias)[0]),
    }


def errors(actual: np.ndarray, expected: np.ndarray) -> dict[str, Any]:
    """Report full component errors and relative errors without weakening benchmark checks."""
    actual = np.asarray(actual, dtype=np.float64)
    assert actual.shape == expected.shape
    difference = actual - expected
    largest = np.unravel_index(np.abs(difference).argmax(), difference.shape)
    return {
        "actual": actual.reshape(-1).tolist(),
        "reference": expected.reshape(-1).tolist(),
        "absolute_error": np.abs(difference).reshape(-1).tolist(),
        "max_abs_error": float(np.max(np.abs(difference))),
        "l2_relative_error": float(np.linalg.norm(difference) / np.linalg.norm(expected)),
        "largest_error_index": [int(index) for index in largest],
        "largest_component_relative_error": float(abs(difference[largest] / expected[largest])),
        "original_benchmark_tolerance_passed": bool(
            np.allclose(actual, expected, rtol=3e-4, atol=3e-6)
        ),
    }


def matmul_probe(
    x: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    chunk_rows: int = 64,
    truth_scale: float = 1.0,
) -> dict[str, Any]:
    """Isolate native float32 matrix accumulation with identical analytical upstream gradients.

    This diagnostic deliberately materializes the Cartesian feature matrix. It compares
    one large matrix product with a sum of smaller products; it is not a bounded-memory
    implementation of quantification. The float64 derivative intermediates use row chunks.
    """
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    xd, yd, wd, bd = [np.asarray(value, dtype=np.float64) for value in (x, y, weight, bias)]
    n, d = xd.shape
    m = yd.shape[0]
    assert n > 0 and m > 0 and chunk_rows > 0
    a = 1.0 - 1e-4
    left = xd @ wd[:d] + bd
    right = (yd @ wd[d:]).T

    def probabilities(start: int, end: int) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(left[start:end] + right)))

    exists = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        stable = a * probabilities(start, end) + 1e-4
        exists[start:end] = np.mean(stable**6, axis=1) ** (1.0 / 6.0)
    loss = np.sqrt(np.mean((1.0 - a * exists) ** 2))
    loss_to_exists = -truth_scale * a * (1.0 - a * exists) / (n * loss)

    features = torch.empty((n * m, 2 * d), dtype=torch.float32, device="cpu")
    upstream = torch.empty((n * m, 1), dtype=torch.float32, device="cpu")
    tx = torch.from_numpy(np.asarray(x, dtype=np.float32))
    ty = torch.from_numpy(np.asarray(y, dtype=np.float32))
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        q = probabilities(start, end)
        stable = a * q + 1e-4
        derivative = (
            loss_to_exists[start:end, None]
            * (a / m)
            * stable**5
            * exists[start:end, None] ** -5
            * q
            * (1.0 - q)
        )
        # Each exact analytical upstream derivative is rounded to float32 just once.
        upstream[start * m : end * m] = torch.from_numpy(
            derivative.astype(np.float32).reshape(-1, 1)
        )
        features[start * m : end * m] = torch.cat(
            (tx[start:end].repeat_interleave(m, dim=0), ty.repeat(end - start, 1)), dim=1
        )

    full = features.T @ upstream
    chunked = torch.zeros_like(full)
    for start in range(0, n * m, chunk_rows * m):
        end = min(start + chunk_rows * m, n * m)
        chunked += features[start:end].T @ upstream[start:end]
    expected = truth_scale * reference(x, y, weight, bias, chunk_rows)[1]
    return {
        "torch_version": torch.__version__,
        "intra_op_threads": torch.get_num_threads(),
        "inter_op_threads": torch.get_num_interop_threads(),
        "domain_shape": [n, m],
        "feature_matrix_shape": [n * m, 2 * d],
        "chunk_rows": chunk_rows,
        "upstream": "analytical float64 dL/dlogit rounded once to float32",
        "float32_full": errors(full.numpy(), expected),
        "float32_chunked": errors(chunked.numpy(), expected),
    }


def main() -> None:
    """Write a JSON comparison for saved relation benchmark checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--kind", choices=("relations", "typed"), default="relations")
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--labels", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--chunk-rows", type=int, default=64)
    parser.add_argument("--matmul-probe", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.kind == "typed":
        x, y, original_weight, original_bias = typed_data(args.n, args.labels)
        case = f"typed_{args.n}x{args.labels}"
        # Grounding.sat aggregates the one axiom again; the native relation case does not.
        truth_scale = 1.0 - 1e-4
    else:
        x, y, original_weight, original_bias = data(args.n)
        case = f"relations_{args.n}"
        truth_scale = 1.0
    finite_differences = check_finite_differences(truth_scale)
    records = [
        json.loads(line) for line in (args.results / "results.jsonl").read_text().splitlines()
    ]
    report = {
        "case": case,
        "repeat": args.repeat,
        "dtype": "float64",
        "chunk_rows": args.chunk_rows,
        "finite_differences": finite_differences,
        "variants": {},
    }
    if args.kind == "typed":
        report.update(kind="typed", labels=args.labels, singleton_aggregation_scale=truth_scale)
    for variant in ("previous_tf", "new_tf", "new_torch"):
        path = args.results / "checkpoints" / f"{case}__{variant}__{args.repeat}.npz"
        with np.load(path) as checkpoint:
            np.testing.assert_array_equal(checkpoint["initial_0"], original_weight)
            np.testing.assert_array_equal(checkpoint["initial_1"], original_bias)
            sat, weight_gradient, bias_gradient = reference(
                x, y, checkpoint["initial_0"], checkpoint["initial_1"], args.chunk_rows
            )
            sat *= truth_scale
            weight_gradient *= truth_scale
            bias_gradient *= truth_scale
            record = next(
                record
                for record in records
                if record["case"]["id"] == case
                and record["variant"] == variant
                and record["repeat"] == args.repeat
            )
            report["variants"][variant] = {
                "initial_sat": record["initial_sat"],
                "reference_sat": sat,
                "sat_abs_error": abs(record["initial_sat"] - sat),
                "weight_gradient": errors(checkpoint["gradient_0"], weight_gradient),
                "bias_gradient": errors(checkpoint["gradient_1"], bias_gradient),
            }
    if args.matmul_probe:
        report["matmul_probe"] = matmul_probe(
            x, y, original_weight, original_bias, args.chunk_rows, truth_scale
        )
        full = np.asarray(report["matmul_probe"]["float32_full"]["actual"])
        saved = np.asarray(report["variants"]["new_torch"]["weight_gradient"]["actual"])
        report["matmul_probe"]["full_to_saved_torch_gradient_max_abs_error"] = float(
            np.max(np.abs(full - saved))
        )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
