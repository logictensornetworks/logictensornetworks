"""Run paired NeSy learning experiments with native or accurate gradient accumulation."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from performance import emit, revision, rss_mib


def evaluation_data(data: dict, split: str) -> tuple[Any, Any, Any]:
    """Use fixed held-out pairs and triples, independent of training seeds and precision."""
    import numpy as np

    features = data[split]
    pairs = features[data[f"{split}_pair_indices"]].reshape(-1, 2 * features.shape[1])
    rng = np.random.default_rng(20261204 + (1 if split == "test" else 0))
    indices = rng.integers(len(features), size=(65536, 3))
    return pairs, data[f"{split}_labels"], features[indices]


def worker(args: argparse.Namespace) -> None:
    """Train one seeded arm; the test split is evaluated only after final training."""
    os.environ["LTN_BACKEND"] = "torch"
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import numpy as np
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    from learning_precision_metrics import evaluate_parameters
    from learning_precision_task import (
        Relation,
        build_batch,
        cartesian_features,
        make_data,
        objective,
    )

    config = json.loads(args.config)
    emit("build", config=config)
    started = time.perf_counter()
    data = make_data(seed=20261204)
    validation = evaluation_data(data, "validation")
    model = Relation(seed=config["seed"], accurate=config["mode"] == "accurate")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    def parameters() -> tuple[Any, Any]:
        return model.weight.detach().cpu().numpy().copy(), model.bias.detach().cpu().numpy().copy()

    def evaluate(split: tuple[Any, Any, Any]) -> dict:
        return evaluate_parameters(*parameters(), *split)

    initial_weight, initial_bias = parameters()
    curve = [{"step": 0, "validation": evaluate(validation)}]
    cached_features = None
    if config["domain_size"] == len(data["train"]):
        cached_features = cartesian_features(data["train"])
    gc.collect()
    training_started = time.perf_counter()
    first_gradient = None
    block_rss = []
    for step in range(config["steps"]):
        batch = build_batch(
            data,
            seed=config["seed"],
            step=step,
            domain_size=config["domain_size"],
            supervised_batch=256,
            cartesian_features=cached_features,
        )
        optimizer.zero_grad(set_to_none=True)
        values = objective(model, batch)
        values["loss"].backward()
        gradients = [parameter.grad for parameter in model.parameters()]
        assert all(value is not None and torch.isfinite(value).all() for value in gradients)
        if step == 0:
            first_gradient = [value.detach().numpy().reshape(-1).tolist() for value in gradients]
        optimizer.step()
        if (step + 1) % 50 == 0 or step + 1 == config["steps"]:
            row = {
                "step": step + 1,
                "train_loss": float(values["loss"].detach()),
                "train_supervised_sat": float(values["label_sat"].detach()),
                "train_logic_sat": float(values["rule_sat"].detach()),
                "validation": evaluate(validation),
            }
            curve.append(row)
            block_rss.append(rss_mib())
            emit("checkpoint", **row, elapsed_s=time.perf_counter() - training_started)
        del values, batch
    train_s = time.perf_counter() - training_started
    weight, bias = parameters()
    assert np.isfinite(weight).all() and np.isfinite(bias).all()
    evaluation_split = "validation" if config["profile"] == "pilot" else "test"
    final_metrics = evaluate(evaluation_data(data, evaluation_split))
    result = {
        "status": "ok",
        "config": config,
        "source_sha": revision(root),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "initial_weight": initial_weight.tolist(),
        "initial_bias": initial_bias.tolist(),
        "final_weight": weight.tolist(),
        "final_bias": bias.tolist(),
        "first_gradient": first_gradient,
        "evaluation_split": evaluation_split,
        "final_metrics": final_metrics,
        "curve": curve,
        "train_s": train_s,
        "wall_s": time.perf_counter() - started,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "block_rss_mib": block_rss,
        "dataset_sha256": hashlib.sha256(data["train"].tobytes()).hexdigest(),
    }
    emit("result", **result)


def paired_predictions(results: list[dict], output: Path) -> None:
    """Compare decisions at a common float64 evaluator, without using test labels to tune."""
    os.environ["LTN_BACKEND"] = "torch"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    from learning_precision_metrics import predict_probabilities
    from learning_precision_task import make_data

    data = make_data(seed=20261204)
    groups: dict[tuple, dict] = {}
    for row in results:
        if row["status"] == "ok":
            config = row["config"]
            groups.setdefault((config["domain_size"], config["seed"]), {})[config["mode"]] = row
    pairs = []
    for (n, seed), arms in sorted(groups.items()):
        if set(arms) != {"native", "accurate"}:
            continue
        left, right = arms["native"], arms["accurate"]
        assert left["initial_weight"] == right["initial_weight"]
        assert left["initial_bias"] == right["initial_bias"]
        assert left["dataset_sha256"] == right["dataset_sha256"]
        features, _, _ = evaluation_data(data, left["evaluation_split"])
        a, b = (
            predict_probabilities(arm["final_weight"], arm["final_bias"], features)
            for arm in (left, right)
        )
        gradient_a, gradient_b = (
            np.concatenate([np.asarray(part) for part in arm["first_gradient"]])
            for arm in (left, right)
        )
        pairs.append(
            {
                "regime": f"n{n}",
                "domain_size": n,
                "seed": seed,
                "decision_disagreement_rate": float(np.mean((a >= 0.5) != (b >= 0.5))),
                "probability_mae": float(np.mean(np.abs(a - b))),
                "probability_max_abs_error": float(np.max(np.abs(a - b))),
                "initial_gradient_max_abs_difference": float(
                    np.max(np.abs(gradient_a - gradient_b))
                ),
                "initial_gradient_relative_l2_difference": float(
                    np.linalg.norm(gradient_a - gradient_b) / np.linalg.norm(gradient_b)
                ),
            }
        )
    (output / "paired_predictions.json").write_text(json.dumps(pairs, indent=2) + "\n")


def run(args: argparse.Namespace) -> None:
    """Run a fixed shuffled matrix in isolated bounded processes, retaining failures."""
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            "Use a fresh output directory; previous experiments are never overwritten."
        )
    (output / "logs").mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    sizes = [int(value) for value in args.sizes.split(",")]
    seeds = [int(value) for value in args.seeds.split(",")]
    jobs = [
        {
            "profile": args.profile,
            "regime": f"n{n}",
            "domain_size": n,
            "seed": seed,
            "mode": mode,
            "steps": args.steps,
            "optimizer": "Adam(lr=0.01)",
        }
        for n in sizes
        for seed in seeds
        for mode in ("native", "accurate")
    ]
    assert all(0 < n <= 4096 for n in sizes) and args.steps > 0 and args.threads > 0
    assert len(sizes) == len(set(sizes)) and len(seeds) == len(set(seeds))
    random.Random(20261204).shuffle(jobs)
    environment = dict(
        os.environ,
        LTN_BACKEND="torch",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS=str(args.threads),
        MKL_NUM_THREADS=str(args.threads),
        OPENBLAS_NUM_THREADS=str(args.threads),
        MPLCONFIGDIR="/tmp/ltn-precision-mpl",
        PYTHONHASHSEED="0",
    )
    metadata = {
        "source_sha": revision(root),
        "benchmark_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).parent.glob("learning_precision*.py"))
        },
        "profile": args.profile,
        "jobs": jobs,
        "threads": args.threads,
        "timeout_s": args.timeout,
        "rss_limit_gib": args.rss_limit_gib,
        "cpu_quota": Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
        "memory_limit_bytes": Path("/sys/fs/cgroup/memory.max").read_text().strip(),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    results = []
    for index, config in enumerate(jobs, 1):
        name = f"n{config['domain_size']}__seed{config['seed']}__{config['mode']}"
        emit("start", ordinal=index, total=len(jobs), name=name)
        stdout_path, stderr_path = (
            output / "logs" / f"{name}.jsonl",
            output / "logs" / f"{name}.stderr",
        )
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "worker",
            "--config",
            json.dumps(config),
            "--threads",
            str(args.threads),
        ]
        started, peak, failure = time.monotonic(), 0.0, None
        with stdout_path.open("w") as stdout, stderr_path.open("w") as stderr:
            process = subprocess.Popen(
                command,
                stdout=stdout,
                stderr=stderr,
                env=environment,
                cwd=root,
                start_new_session=True,
            )
            while process.poll() is None:
                peak = max(peak, rss_mib(process.pid))
                if peak > args.rss_limit_gib * 1024:
                    failure = "memory_limit"
                if time.monotonic() - started > args.timeout:
                    failure = "timeout"
                if failure:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    break
                time.sleep(0.1)
        events = [
            json.loads(line)
            for line in stdout_path.read_text().splitlines()
            if line.startswith("{")
        ]
        result = next((event for event in reversed(events) if event["event"] == "result"), {})
        if failure or process.returncode != 0 or not result:
            result = {
                "status": failure or "error",
                "config": config,
                "last_stage": events[-1]["event"] if events else "startup",
                "stderr": stderr_path.read_text()[-3000:],
            }
        result.update(returncode=process.returncode, supervisor_peak_rss_mib=peak)
        results.append(result)
        with (output / "results.jsonl").open("a") as stream:
            stream.write(json.dumps(result, allow_nan=False) + "\n")
        emit("finished", name=name, status=result["status"], elapsed_s=time.monotonic() - started)
    paired_predictions(results, output)
    emit("complete", runs=len(results), successful=sum(row["status"] == "ok" for row in results))
    if any(row["status"] != "ok" for row in results):
        raise SystemExit(1)


def main() -> None:
    """Dispatch one training worker or the paired experiment matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    matrix = sub.add_parser("run")
    matrix.add_argument("--output", required=True)
    matrix.add_argument("--profile", choices=("pilot", "main"), default="main")
    matrix.add_argument("--sizes", default="128,2048,4096")
    matrix.add_argument("--seeds", default="11,23,37,53,71")
    matrix.add_argument("--steps", type=int, default=400)
    matrix.add_argument("--threads", type=int, default=4)
    matrix.add_argument("--timeout", type=float, default=1200)
    matrix.add_argument("--rss-limit-gib", type=float, default=8)
    process = sub.add_parser("worker")
    process.add_argument("--config", required=True)
    process.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    (run if args.command == "run" else worker)(args)


if __name__ == "__main__":
    main()
