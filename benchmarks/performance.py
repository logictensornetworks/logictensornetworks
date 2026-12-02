"""Run isolated, bounded CPU comparisons of pre-refactor LTN and its two backends."""

from __future__ import annotations

import argparse
import gc
import json
import math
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


def emit(event: str, **values: Any) -> None:
    """Write a machine-readable progress event, including before expensive phases."""
    print(json.dumps({"event": event, **values}, allow_nan=False), flush=True)


def rss_mib(pid: int | None = None) -> float:
    """Read resident memory from Linux procfs without adding a sampler dependency."""
    try:
        for line in Path(f"/proc/{pid or os.getpid()}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except (FileNotFoundError, ProcessLookupError):
        pass
    return 0.0


def revision(checkout: Path) -> str:
    """Resolve the actual source revision used by a worker."""
    return subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()


def worker(args: argparse.Namespace) -> None:
    """Build one workload and measure its cold step and warmed training blocks."""
    started = time.perf_counter()
    checkout = Path(args.checkout).resolve()
    sys.path.insert(0, str(checkout))
    case = json.loads(args.case)
    emit("import", case=case, backend=args.backend, checkout=str(checkout))
    import numpy as np

    import ltn

    assert Path(ltn.__file__).resolve().is_relative_to(checkout), ltn.__file__
    if hasattr(ltn, "set_backend"):
        ltn.set_backend(args.backend)
    if args.backend == "tensorflow":
        import tensorflow as native

        native.config.threading.set_intra_op_parallelism_threads(args.threads)
        native.config.threading.set_inter_op_parallelism_threads(1)
        native.keras.utils.set_random_seed(20261202)
        array = lambda value: value.numpy()
        scalar = lambda value: float(value)
        assign = lambda parameter, value: parameter.assign(value)
    else:
        import torch as native

        native.set_num_threads(args.threads)
        native.set_num_interop_threads(1)
        native.manual_seed(20261202)
        array = lambda value: value.detach().cpu().numpy()
        scalar = lambda value: float(value.detach())

        def assign(parameter: Any, value: Any) -> None:
            with native.no_grad():
                parameter.copy_(native.as_tensor(value))

    import_s = time.perf_counter() - started
    import_rss = rss_mib()
    emit("build", import_s=import_s, import_rss_mib=import_rss)
    if case["kind"] in ("neural", "relations"):
        from performance_native import build
    else:
        from performance_kb import build
    build_started = time.perf_counter()
    workload = build(ltn, native, args.backend, case)
    build_s = time.perf_counter() - build_started
    evaluate, parameters = workload["evaluate"], workload["parameters"]
    emit("correctness", build_s=build_s, details=workload["details"])
    if args.backend == "tensorflow":
        with native.GradientTape() as tape:
            initial_sat = evaluate(tape=tape, training=True)
            loss = 1.0 - initial_sat
        params = parameters()
        gradients = tape.gradient(loss, params)
        optimizer = native.keras.optimizers.SGD(learning_rate=case.get("lr", 0.05))
        optimizer.build(params)
    else:
        initial_sat = evaluate(training=True)
        params = parameters()
        gradients = native.autograd.grad(1.0 - initial_sat, params)
        optimizer = native.optim.SGD(params, lr=case.get("lr", 0.05), momentum=0)
    initial_value = scalar(initial_sat)
    assert math.isfinite(initial_value) and 0 <= initial_value <= 1, initial_value
    checkpoint = {}
    initial_parameters = []
    for index, (parameter, gradient) in enumerate(zip(params, gradients, strict=True)):
        assert gradient is not None, f"Disconnected parameter {index}"
        value, derivative = array(parameter).copy(), array(gradient).copy()
        assert np.isfinite(derivative).all(), f"Nonfinite gradient {index}"
        checkpoint[f"initial_{index}"] = value
        checkpoint[f"gradient_{index}"] = derivative
        initial_parameters.append(value)
    assert any(np.any(array(gradient) != 0) for gradient in gradients), "All gradients vanished"
    if args.backend == "tensorflow":
        optimizer.apply_gradients(zip(gradients, params, strict=True))
    else:
        for parameter, gradient in zip(params, gradients, strict=True):
            parameter.grad = gradient
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    for index, parameter in enumerate(params):
        checkpoint[f"one_update_{index}"] = array(parameter).copy()

    def reset() -> None:
        for parameter, value in zip(params, initial_parameters, strict=True):
            assign(parameter, value)

    def eager_step() -> Any:
        if args.backend == "tensorflow":
            with native.GradientTape() as tape:
                sat = evaluate(tape=tape, training=True)
                loss = 1.0 - sat
            grads = tape.gradient(loss, params)
            optimizer.apply_gradients(zip(grads, params, strict=True))
            return sat
        optimizer.zero_grad(set_to_none=True)
        sat = evaluate(training=True)
        (1.0 - sat).backward(inputs=params)
        optimizer.step()
        return sat.detach()

    mode = case.get("mode", "default")
    public_training = "grounding" in workload and mode == "default"
    step = eager_step
    if args.backend == "tensorflow" and mode == "default" and not public_training:
        step = native.function(eager_step, autograph=False, jit_compile=False)

    def run_block(count: int) -> float:
        if public_training:
            return workload["grounding"].train(count, optimizer=optimizer, reuse_graph=True)
        for _ in range(count):
            value = step()
        return scalar(value)

    reset()
    emit("cold_step", initial_sat=initial_value)
    tick = time.perf_counter()
    run_block(1)
    cold_step_s = time.perf_counter() - tick
    run_block(case.get("warmup", 2))
    reset()
    gc.collect()
    warm_rss = rss_mib()
    emit("measure", cold_step_s=cold_step_s, warm_rss_mib=warm_rss)
    block_steps = case["block_steps"]
    samples, memory_samples, satisfaction_samples = [], [], []
    for block in range(case.get("blocks", 3)):
        tick = time.perf_counter()
        previous_value = run_block(block_steps)
        seconds = time.perf_counter() - tick
        assert math.isfinite(previous_value), previous_value
        samples.append(seconds)
        memory_samples.append(rss_mib())
        satisfaction_samples.append(previous_value)
        emit(
            "block",
            index=block,
            seconds=seconds,
            rss_mib=memory_samples[-1],
            last_pre_update_sat=previous_value,
        )
    final_value = scalar(evaluate(training=False))
    assert math.isfinite(final_value) and 0 <= final_value <= 1, final_value
    assert final_value >= initial_value - 2e-5, (initial_value, final_value)
    for index, parameter in enumerate(params):
        checkpoint[f"final_{index}"] = array(parameter).copy()
        assert np.isfinite(checkpoint[f"final_{index}"]).all()
    np.savez_compressed(args.checkpoint, **checkpoint)
    step_ms = [seconds * 1000 / block_steps for seconds in samples]
    trained_steps = block_steps * len(samples)
    graph_nodes = None
    graph_step = getattr(workload.get("grounding"), "_kept_step", (None,))[0]
    if args.backend == "tensorflow" and mode == "default":
        graph_step = graph_step or step
        graph_nodes = len(graph_step.get_concrete_function().graph.as_graph_def().node)
    emit(
        "result",
        status="ok",
        case=case,
        backend=args.backend,
        source_sha=revision(checkout),
        source_path=str(checkout),
        framework_version=native.__version__,
        numpy_version=np.__version__,
        python_version=platform.python_version(),
        execution=(
            "tf.function" if args.backend == "tensorflow" and mode == "default" else "eager"
        ),
        public_training=public_training,
        import_s=import_s,
        build_s=build_s,
        cold_step_s=cold_step_s,
        step_ms_median=float(np.median(step_ms)),
        step_ms_min=min(step_ms),
        step_ms_max=max(step_ms),
        block_s=samples,
        block_last_pre_update_sat=satisfaction_samples,
        trained_steps=trained_steps,
        train_s=sum(samples),
        units_per_step=workload["units"],
        units_per_second=workload["units"] * trained_steps / sum(samples),
        initial_sat=initial_value,
        final_sat=final_value,
        parameter_count=sum(value.size for value in initial_parameters),
        import_rss_mib=import_rss,
        warm_rss_mib=warm_rss,
        block_rss_mib=memory_samples,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        graph_nodes=graph_nodes,
        details=workload["details"],
        wall_s=time.perf_counter() - started,
    )


def cases(profile: str) -> list[dict]:
    """Return fixed workloads; stress runs use fewer steps, not altered semantics."""
    if profile == "pilot":
        return [
            {"id": "neural_1024", "kind": "neural", "n": 1024, "block_steps": 5},
            {"id": "relations_128", "kind": "relations", "n": 128, "block_steps": 3},
            {
                "id": "masked_128_1pct",
                "kind": "relations",
                "n": 128,
                "density": 0.01,
                "block_steps": 3,
            },
            {"id": "kb_32", "kind": "kb_facts", "n": 16, "rules": 32, "block_steps": 2},
            {"id": "typed_32x8", "kind": "typed", "n": 32, "labels": 8, "block_steps": 2},
            {"id": "transitive_16", "kind": "transitive", "n": 16, "block_steps": 2},
        ]
    if profile == "main":
        result = [
            {"id": f"neural_{n}", "kind": "neural", "n": n, "block_steps": steps}
            for n, steps in ((32, 100), (1024, 50), (8192, 30), (65536, 10))
        ]
        result += [
            {"id": f"relations_{n}", "kind": "relations", "n": n, "block_steps": steps}
            for n, steps in ((128, 30), (512, 20), (2048, 5))
        ]
        result += [
            {
                "id": f"masked_1024_{int(density * 100)}pct",
                "kind": "relations",
                "n": 1024,
                "density": density,
                "block_steps": 5,
            }
            for density in (0.01, 0.5)
        ]
        result += [
            {
                "id": "diagonal_65536",
                "kind": "relations",
                "n": 65536,
                "diagonal": True,
                "block_steps": 30,
            },
            {"id": "kb_128", "kind": "kb_facts", "n": 128, "rules": 128, "block_steps": 5},
            {"id": "kb_1024", "kind": "kb_facts", "n": 128, "rules": 1024, "block_steps": 2},
            {"id": "typed_2048x64", "kind": "typed", "n": 2048, "labels": 64, "block_steps": 5},
            {"id": "transitive_64", "kind": "transitive", "n": 64, "block_steps": 10},
        ]
        result += [{**case, "id": case["id"] + "_eager", "mode": "eager"} for case in result[:3]]
        return result
    if profile == "stress":
        return [
            {
                "id": "neural_8192_long",
                "kind": "neural",
                "n": 8192,
                "block_steps": 2000,
                "blocks": 5,
            },
            {"id": "relations_4096", "kind": "relations", "n": 4096, "block_steps": 3},
            {
                "id": "masked_2048_1pct",
                "kind": "relations",
                "n": 2048,
                "density": 0.01,
                "block_steps": 3,
            },
            {"id": "kb_4096", "kind": "kb_facts", "n": 128, "rules": 4096, "block_steps": 1},
            {
                "id": "kb_1024_long",
                "kind": "kb_facts",
                "n": 128,
                "rules": 1024,
                "block_steps": 200,
                "blocks": 5,
            },
            {"id": "typed_8192x64", "kind": "typed", "n": 8192, "labels": 64, "block_steps": 3},
            {"id": "transitive_256", "kind": "transitive", "n": 256, "block_steps": 3},
        ]
    if profile == "reference":
        return [
            case
            for case in cases("main")
            if case["id"] in ("neural_1024", "relations_512", "kb_128", "kb_1024")
        ]
    raise ValueError(profile)


def compare(reference: Path, candidate: Path) -> dict:
    """Check complete gradients and weights, not only scalar satisfaction."""
    import numpy as np

    checks = {}
    with np.load(reference) as left, np.load(candidate) as right:
        assert left.files == right.files, (left.files, right.files)
        for prefix in ("initial", "gradient", "one_update", "final"):
            errors, passed = [], True
            for name in left.files:
                if not name.startswith(prefix + "_"):
                    continue
                a, b = left[name], right[name]
                errors.append(float(np.max(np.abs(a - b))))
                passed &= a.shape == b.shape and np.allclose(a, b, rtol=3e-4, atol=3e-6)
            checks[prefix] = {"passed": bool(passed), "max_abs_error": max(errors, default=0)}
    return checks


def run(args: argparse.Namespace) -> None:
    """Serialize independent subprocesses, recording bounded failures and parity checks."""
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory; old checkpoints must not enter comparisons.")
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    variants = [
        ("previous_tf", args.baseline, "tensorflow"),
        ("new_tf", args.current, "tensorflow"),
        ("new_torch", args.current, "torch"),
    ]
    if args.legacy:
        variants.insert(0, ("previous_master_tf", args.legacy, "tensorflow"))
    selected = cases(args.profile)
    if args.only:
        selected = [case for case in selected if case["id"] in args.only.split(",")]
        if not selected:
            raise ValueError("No matching cases")
    environment = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS=str(args.threads),
        MKL_NUM_THREADS=str(args.threads),
        OPENBLAS_NUM_THREADS=str(args.threads),
        TF_NUM_INTRAOP_THREADS=str(args.threads),
        TF_NUM_INTEROP_THREADS="1",
        TF_CPP_MIN_LOG_LEVEL="3",
        MPLCONFIGDIR="/tmp/ltn-perf-mpl",
        PYTHONHASHSEED="0",
    )
    metadata = {
        "profile": args.profile,
        "threads": args.threads,
        "repeats": args.repeats,
        "timeout_s": args.timeout,
        "rss_limit_mib": args.rss_limit_gib * 1024,
        "platform": platform.platform(),
        "cpu_quota": Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
        "memory_limit_bytes": Path("/sys/fs/cgroup/memory.max").read_text().strip(),
        "variants": [
            {"name": name, "checkout": path, "backend": backend, "sha": revision(Path(path))}
            for name, path, backend in variants
        ],
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    jobs = [
        (case, repeat, variant)
        for case in selected
        for repeat in range(args.repeats)
        for variant in variants
        if not (variant[0] == "previous_master_tf" and case["kind"] == "typed")
    ]
    random.Random(20261202).shuffle(jobs)
    results = []
    for ordinal, (case, repeat, (name, checkout, backend)) in enumerate(jobs, 1):
        identifier = f"{case['id']}__{name}__{repeat}"
        emit("start", ordinal=ordinal, total=len(jobs), id=identifier)
        stdout_path, stderr_path = logs / f"{identifier}.jsonl", logs / f"{identifier}.stderr"
        checkpoint = checkpoints / f"{identifier}.npz"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "worker",
            "--checkout",
            checkout,
            "--backend",
            backend,
            "--threads",
            str(args.threads),
            "--case",
            json.dumps(case),
            "--checkpoint",
            str(checkpoint),
        ]
        tick = time.monotonic()
        maximum, failure = 0.0, None
        with stdout_path.open("w") as stdout, stderr_path.open("w") as stderr:
            process = subprocess.Popen(
                command,
                stdout=stdout,
                stderr=stderr,
                env={**environment, "LTN_BACKEND": backend},
                start_new_session=True,
                cwd=checkout,
            )
            while process.poll() is None:
                maximum = max(maximum, rss_mib(process.pid))
                if maximum > args.rss_limit_gib * 1024:
                    failure = "memory_limit"
                if time.monotonic() - tick > args.timeout:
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
        result.update(
            id=identifier,
            variant=name,
            repeat=repeat,
            case=case,
            supervisor_peak_rss_mib=maximum,
            process_wall_s=time.monotonic() - tick,
            returncode=process.returncode,
        )
        if failure or process.returncode != 0:
            result.update(
                status=failure or "error",
                last_stage=events[-1]["event"] if events else "startup",
                error=stderr_path.read_text()[-3000:],
            )
        results.append(result)
        with (output / "results.jsonl").open("a") as stream:
            stream.write(json.dumps(result, allow_nan=False) + "\n")
        emit(
            "finished",
            id=identifier,
            status=result["status"],
            step_ms=result.get("step_ms_median"),
            cold_s=result.get("cold_step_s"),
            peak_mib=result.get("peak_rss_mib", maximum),
            last_stage=result.get("last_stage"),
        )
    parity = []
    for case in selected:
        for repeat in range(args.repeats):
            reference = checkpoints / f"{case['id']}__previous_tf__{repeat}.npz"
            if not reference.exists():
                continue
            for name, _, _ in variants:
                candidate = checkpoints / f"{case['id']}__{name}__{repeat}.npz"
                if name == "previous_tf" or not candidate.exists():
                    continue
                parity.append(
                    {
                        "case": case["id"],
                        "repeat": repeat,
                        "variant": name,
                        "checks": compare(reference, candidate),
                    }
                )
    (output / "parity.json").write_text(json.dumps(parity, indent=2) + "\n")
    emit(
        "complete",
        runs=len(results),
        successful=sum(result["status"] == "ok" for result in results),
        parity_failures=sum(
            not check["passed"] for row in parity for check in row["checks"].values()
        ),
    )


def main() -> None:
    """Dispatch a benchmark matrix or one isolated worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--baseline", required=True)
    run_parser.add_argument("--current", required=True)
    run_parser.add_argument("--legacy")
    run_parser.add_argument("--output", required=True)
    run_parser.add_argument(
        "--profile", choices=("pilot", "main", "stress", "reference"), default="main"
    )
    run_parser.add_argument("--only")
    run_parser.add_argument("--repeats", type=int, default=3)
    run_parser.add_argument("--threads", type=int, default=4)
    run_parser.add_argument("--timeout", type=float, default=240)
    run_parser.add_argument("--rss-limit-gib", type=float, default=8)
    worker_parser = sub.add_parser("worker")
    worker_parser.add_argument("--checkout", required=True)
    worker_parser.add_argument("--backend", choices=("tensorflow", "torch"), required=True)
    worker_parser.add_argument("--threads", type=int, default=4)
    worker_parser.add_argument("--case", required=True)
    worker_parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    (worker if args.command == "worker" else run)(args)


if __name__ == "__main__":
    main()
