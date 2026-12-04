"""Additional post-training gradient checks at saved native-model parameters.

This observational diagnostic was specified after the main experiment started.
It evaluates one deterministic next training batch without updating any parameter,
changing the stopping rule, or selecting a model. It is not a measurement of the
largest gradient discrepancy encountered throughout training.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any


def _identity(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def load_completed_results(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Require the complete successful matrix before returning its native final models."""
    metadata = json.loads((directory / "metadata.json").read_text())
    jobs = metadata["jobs"]
    expected = {_identity(config): config for config in jobs}
    if not jobs or len(expected) != len(jobs):
        raise ValueError("Metadata must contain a nonempty matrix without duplicate jobs.")
    records = {}
    for line in (directory / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = _identity(row["config"])
        if key in records:
            raise ValueError(f"Duplicate completed job: {key}")
        records[key] = row
    if records.keys() != expected.keys():
        raise ValueError(
            "Wait for the complete main matrix: "
            f"{len(expected.keys() - records.keys())} missing jobs, "
            f"{len(records.keys() - expected.keys())} unexpected jobs."
        )
    failed = [key for key, row in records.items() if row["status"] != "ok"]
    if failed:
        raise ValueError(f"The matrix contains {len(failed)} unsuccessful jobs.")
    native = [records[key] for key, config in expected.items() if config["mode"] == "native"]
    if not native:
        raise ValueError("The completed matrix contains no native models.")
    native.sort(key=lambda row: (row["config"]["domain_size"], row["config"]["seed"]))
    return metadata, native


def main() -> None:
    """Compare native and accurate gradients at every saved native final model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.output.exists():
        parser.error("Use a new output file; previous diagnostics are never overwritten.")

    # Refuse incomplete runs before loading a numerical runtime or reconstructing the data.
    metadata, records = load_completed_results(args.results)
    root = Path(__file__).resolve().parents[1]
    hashes = {}
    for name in ("learning_precision_task.py", "learning_precision_ops.py"):
        hashes[name] = hashlib.sha256((root / "benchmarks" / name).read_bytes()).hexdigest()
        if hashes[name] != metadata["benchmark_sha256"][name]:
            raise ValueError(f"{name} differs from the implementation used during training.")
    hashes[Path(__file__).name] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    os.environ["LTN_BACKEND"] = "torch"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(root))

    import numpy as np
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    import ltn
    from benchmarks.learning_precision_task import (
        Relation,
        build_batch,
        cartesian_features,
        make_data,
        objective,
    )

    assert Path(ltn.__file__).resolve().is_relative_to(root), ltn.__file__
    ltn.set_backend("torch")
    data = make_data(seed=20261204)
    dataset_hash = hashlib.sha256(data["train"].tobytes()).hexdigest()

    def gradients(
        config: dict[str, Any], batch: dict[str, Any], weight: Any, bias: Any, accurate: bool
    ) -> tuple[dict[str, Any], list[Any], Any]:
        model = Relation(seed=config["seed"], accurate=accurate)
        if model.weight.shape != weight.shape or model.bias.shape != bias.shape:
            raise ValueError(f"Unexpected saved parameter shapes for {config}")
        with torch.no_grad():
            model.weight.copy_(weight)
            model.bias.copy_(bias)
        predictions = []

        def capture(module: Any, inputs: Any, output: Any) -> None:
            predictions.append(output.detach())

        hook = model.register_forward_hook(capture)
        try:
            values = objective(model, batch)
        finally:
            hook.remove()
        derivatives = torch.autograd.grad(values["loss"], (model.weight, model.bias))
        flat = np.concatenate([value.detach().numpy().reshape(-1) for value in derivatives])
        assert flat.shape == (17,) and np.isfinite(flat).all()
        assert torch.equal(model.weight, weight) and torch.equal(model.bias, bias)
        scalars = {name: value.detach().item() for name, value in values.items()}
        assert all(np.isfinite(value) for value in scalars.values())
        return scalars | {"gradient": flat.tolist()}, predictions, flat.astype(np.float64)

    results = []
    previous_size, cached_features = None, None

    for record in records:
        config = record["config"]
        if record["dataset_sha256"] != dataset_hash:
            raise ValueError(f"Dataset mismatch for {config}")
        size = config["domain_size"]
        if size != previous_size:
            cached_features = None
            gc.collect()
            if size == len(data["train"]):
                cached_features = cartesian_features(data["train"])
            previous_size = size
        batch = build_batch(
            data,
            seed=config["seed"],
            step=config["steps"],
            domain_size=size,
            supervised_batch=256,
            cartesian_features=cached_features,
        )
        weight = torch.tensor(record["final_weight"], dtype=torch.float32)
        bias = torch.tensor(record["final_bias"], dtype=torch.float32)
        if not (torch.isfinite(weight).all() and torch.isfinite(bias).all()):
            raise ValueError(f"Nonfinite saved parameters for {config}")

        native, native_predictions, native_gradient = gradients(config, batch, weight, bias, False)
        accurate, accurate_predictions, accurate_gradient = gradients(
            config, batch, weight, bias, True
        )
        assert len(native_predictions) == len(accurate_predictions) == 4
        assert all(
            torch.equal(left, right)
            for left, right in zip(native_predictions, accurate_predictions, strict=True)
        ), f"Forward predictions changed for {config}"
        assert all(
            native[name] == accurate[name] for name in ("loss", "sat", "label_sat", "rule_sat")
        )
        difference = native_gradient - accurate_gradient
        difference_norm = float(np.linalg.norm(difference))
        reference_norm = float(np.linalg.norm(accurate_gradient))
        result = {
            "config": config,
            "diagnostic_batch_step": config["steps"],
            "final_weight": weight.tolist(),
            "final_bias": bias.tolist(),
            "native": native,
            "accurate": accurate,
            "gradient_max_abs_difference": float(np.max(np.abs(difference))),
            "gradient_relative_l2_difference": difference_norm / reference_norm
            if reference_norm
            else (0.0 if difference_norm == 0 else None),
            "native_gradient_l2_norm": float(np.linalg.norm(native_gradient)),
            "accurate_gradient_l2_norm": reference_norm,
            "identical_float32_forward": True,
            "parameters_unchanged": True,
        }
        results.append(result)
        print(
            json.dumps(
                {
                    "event": "diagnostic",
                    "domain_size": size,
                    "seed": config["seed"],
                    "gradient_max_abs_difference": result["gradient_max_abs_difference"],
                    "gradient_relative_l2_difference": result["gradient_relative_l2_difference"],
                },
                allow_nan=False,
            ),
            flush=True,
        )
        del batch, native_predictions, accurate_predictions

    report = {
        "diagnostic": "additional_post_training_same_parameter_gradient_comparison",
        "interpretation": (
            "One deterministic next training batch per saved native final model. "
            "This additional observational diagnostic does not update parameters or change "
            "training, stopping, or model selection; it does not measure the historical "
            "maximum gradient discrepancy during training."
        ),
        "results_directory": str(args.results.resolve()),
        "training_source_sha": metadata["source_sha"],
        "diagnostic_file_sha256": hashes,
        "dataset_sha256": dataset_hash,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "intra_op_threads": torch.get_num_threads(),
        "inter_op_threads": torch.get_num_interop_threads(),
        "completed_matrix_jobs": len(metadata["jobs"]),
        "native_models": len(records),
        "parameter_order": "flattened weight [16,1], then bias [1]",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
