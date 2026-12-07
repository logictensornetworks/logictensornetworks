"""Isolate TensorFlow matrix accumulation with identical Cartesian inputs."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def compare(actual: np.ndarray, expected: np.ndarray) -> dict:
    """Compare all components using the unchanged symmetric benchmark tolerance."""
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    difference = np.abs(actual - expected)
    index = np.unravel_index(difference.argmax(), difference.shape)
    return {
        "max_abs_error": float(difference[index]),
        "largest_error_index": [int(i) for i in index],
        "absolute_errors": difference.reshape(-1).tolist(),
        "l2_relative_error": float(np.linalg.norm(actual - expected) / np.linalg.norm(expected)),
        "original_tolerance_passed": bool(
            np.all(difference <= 3e-6 + 3e-4 * np.maximum(np.abs(actual), np.abs(expected)))
        ),
    }


def prepare_inputs(data: tuple, chunk_rows: int) -> tuple:
    """Round analytical upstream derivatives once, then form a float64 matrix reference."""
    x, y, weight, bias = data
    xd, yd, wd, bd = [np.asarray(value, dtype=np.float64) for value in data]
    n, d = x.shape
    m = len(y)
    a, eps = 1.0 - 1e-4, 1e-4
    left = xd @ wd[:d, 0] + bd[0]
    right = yd @ wd[d:, 0]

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
    loss_to_exists = -a * residual / (n * loss)

    features = np.empty((n * m, 2 * d), dtype=np.float32)
    upstream = np.empty((n * m, 1), dtype=np.float32)
    rounded_reference = np.zeros((2 * d, 1), dtype=np.float64)
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        rows = slice(start * m, end * m)
        q = probabilities(start, end)
        stable = a * q + eps
        derivative = (
            loss_to_exists[start:end, None]
            * (a / m)
            * stable**5
            * exists[start:end, None] ** -5
            * q
            * (1.0 - q)
        )
        upstream[rows] = derivative.astype(np.float32).reshape(-1, 1)
        features[rows, :d] = np.repeat(x[start:end], m, axis=0)
        features[rows, d:] = np.tile(y, (end - start, 1))
        rounded_reference += features[rows].astype(np.float64).T @ upstream[rows].astype(np.float64)
    return features, upstream, rounded_reference


def run(args: argparse.Namespace, report: dict) -> None:
    """Execute only native matrix products after constructing the independent references."""
    sys.path.insert(0, str(args.repo_root / "benchmarks"))
    import tensorflow as tf
    from performance_precision import check_finite_differences, data, reference

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    tf.config.set_soft_device_placement(False)
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    report.update(
        tensorflow_version=tf.__version__,
        numpy_version=np.__version__,
        python_version=sys.version,
        physical_gpus=[str(gpu) for gpu in gpus],
        tensorflow_build=tf.sysconfig.get_build_info(),
        tf32_enabled=tf.config.experimental.tensor_float_32_execution_enabled(),
        soft_device_placement=tf.config.get_soft_device_placement(),
        intra_op_threads=tf.config.threading.get_intra_op_parallelism_threads(),
        inter_op_threads=tf.config.threading.get_inter_op_parallelism_threads(),
    )
    if not gpus:
        raise RuntimeError("This diagnostic requires an actual TensorFlow GPU.")
    report["finite_differences"] = check_finite_differences()
    inputs = data(args.n)
    sat, expected, expected_bias = reference(*inputs, chunk_rows=args.chunk_rows)
    features, upstream, rounded_reference = prepare_inputs(inputs, args.chunk_rows)
    report.update(
        domain_shape=[len(inputs[0]), len(inputs[1])],
        feature_matrix_shape=list(features.shape),
        input_bytes=features.nbytes + upstream.nbytes,
        reference_satisfaction=sat,
        reference_weight_gradient=expected.tolist(),
        reference_bias_gradient=expected_bias.tolist(),
        rounded_upstream_float64_reference=rounded_reference.tolist(),
        rounded_reference_vs_analytical=compare(rounded_reference, expected),
        upstream="Analytical float64 dL/dlogit, rounded once to float32",
        variants={},
    )

    variants = (
        ("cpu_float32_full", "/CPU:0", tf.float32, False),
        ("gpu_float32_full", "/GPU:0", tf.float32, False),
        ("cpu_float64_full", "/CPU:0", tf.float64, False),
        ("cpu_float32_chunked", "/CPU:0", tf.float32, True),
    )
    for name, device, dtype, chunked in variants:
        started = time.perf_counter()
        with tf.device(device):
            # Convert identical float32 arrays, then cast only for the float64 control.
            native_features = tf.cast(tf.constant(features), dtype)
            native_upstream = tf.cast(tf.constant(upstream), dtype)
            if chunked:
                result = tf.zeros((features.shape[1], 1), dtype=dtype)
                rows_per_chunk = args.chunk_rows * len(inputs[1])
                for start in range(0, len(features), rows_per_chunk):
                    end = min(start + rows_per_chunk, len(features))
                    result = result + tf.matmul(
                        native_features[start:end], native_upstream[start:end], transpose_a=True
                    )
            else:
                result = tf.matmul(native_features, native_upstream, transpose_a=True)
            actual = result.numpy()
            devices = {
                "features": native_features.device,
                "upstream": native_upstream.device,
                "result": result.device,
            }
        if not all(
            location.endswith("device:" + device.lstrip("/")) for location in devices.values()
        ):
            raise AssertionError(f"Unexpected device placement for {name}: {devices}")
        if not np.isfinite(actual).all():
            raise FloatingPointError(f"Nonfinite matrix product for {name}")
        report["variants"][name] = {
            "actual": actual.tolist(),
            "dtype": result.dtype.name,
            "devices": devices,
            "wall_seconds_including_transfer": time.perf_counter() - started,
            "vs_analytical_reference": compare(actual, expected),
            "vs_rounded_upstream_reference": compare(actual, rounded_reference),
        }
        del native_features, native_upstream, result
        gc.collect()
    report["status"] = "ok"


def main() -> None:
    """Write detailed JSON and print only a compact diagnostic summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--chunk-rows", type=int, default=64)
    args = parser.parse_args()
    if args.n < 1 or args.chunk_rows < 1:
        parser.error("--n and --chunk-rows must be positive")
    started = time.perf_counter()
    report = {
        "status": "running",
        "repo_root": str(args.repo_root.resolve()),
        "n": args.n,
        "chunk_rows": args.chunk_rows,
        "environment": {
            name: os.environ.get(name)
            for name in (
                "TF_ENABLE_ONEDNN_OPTS",
                "CUDA_VISIBLE_DEVICES",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "TF_DETERMINISTIC_OPS",
            )
        },
        "rtol": 3e-4,
        "atol": 3e-6,
        "scope": "Native matrix products only; no LTN evaluation or autograd",
    }
    try:
        run(args, report)
    except Exception as error:
        report.update(status="error", error=str(error), traceback=traceback.format_exc())
    report["total_wall_seconds"] = time.perf_counter() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output),
                "error": report.get("error"),
                "seconds": report["total_wall_seconds"],
                "variants": {
                    name: {
                        "analytical_max_abs_error": row["vs_analytical_reference"]["max_abs_error"],
                        "rounded_upstream_max_abs_error": row["vs_rounded_upstream_reference"][
                            "max_abs_error"
                        ],
                        "device": row["devices"]["result"],
                    }
                    for name, row in report.get("variants", {}).items()
                },
            },
            separators=(",", ":"),
        )
    )
    if report["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
