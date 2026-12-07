"""Run bounded CPU, Apple GPU or NVIDIA CUDA checks and package results for review.

Uses only the standard library in the supervisor. Each framework/device/case
runs in a separate process, including when imports or GPU detection fail.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import random
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any


def matrix(
    profile: str,
    backends: tuple[str, ...],
    devices: tuple[str, ...],
    repeats: int,
    tf_placement: str = "strict",
    *,
    accelerator: str = "apple",
    tf32: str = "disabled",
) -> list[dict[str, Any]]:
    """Return matched cases, with bounded smoke checks before larger workloads."""
    if profile == "smoke":
        cases = [
            {"id": "checks", "kind": "checks"},
            {"id": "neural64", "kind": "neural", "n": 64, "width": 16, "hidden": 1},
            {"id": "relations16", "kind": "relations", "n": 16},
            {"id": "facts8", "kind": "kb_facts", "n": 8, "rules": 8},
        ]
        steps = 3
    elif profile == "standard":
        cases = [
            {"id": "neural8192", "kind": "neural", "n": 8192},
            {"id": "relations512", "kind": "relations", "n": 512},
            {"id": "relations2048", "kind": "relations", "n": 2048},
            {"id": "masked512", "kind": "relations", "n": 512, "density": 0.01},
            {"id": "diagonal65536", "kind": "relations", "n": 65536, "diagonal": True},
            {"id": "facts128", "kind": "kb_facts", "n": 128, "rules": 128},
            {"id": "facts1024", "kind": "kb_facts", "n": 128, "rules": 1024},
            {"id": "typed2048", "kind": "typed", "n": 2048, "labels": 64},
            {"id": "transitive64", "kind": "transitive", "n": 64},
        ]
        steps = 20
    else:
        raise ValueError(f"Unknown profile: {profile}")
    jobs = [
        {
            "backend": backend,
            "device": device,
            "case": case,
            "steps": steps,
            "repeat": repeat,
            "tf_placement": tf_placement,
            "accelerator": accelerator,
            "tf32": tf32,
        }
        for repeat in range(repeats)
        for case in cases
        for backend in backends
        for device in devices
    ]
    random.Random(20261204).shuffle(jobs)
    return jobs


def target_label(job: dict[str, Any]) -> str:
    """Distinguish CUDA, Apple, and mixed TensorFlow execution."""
    backend, device = job["backend"], job["device"]
    if device == "cpu":
        return backend + "-cpu"
    if backend == "torch":
        return "torch-cuda" if job.get("accelerator", "apple") == "cuda" else "torch-mps"
    family = "cuda" if job.get("accelerator", "apple") == "cuda" else "metal"
    return "tensorflow-" + family + "-" + job.get("tf_placement", "strict")


def prepare_output(output: Path) -> None:
    """Refuse to reuse results or replace an existing ZIP archive."""
    if output.exists() or output.with_name(output.name + ".zip").exists():
        raise FileExistsError(f"Use a new results directory: {output}")
    output.mkdir(parents=True)


def make_archive(output: Path) -> Path:
    """Package only regular files within this run's fresh output directory."""
    archive = output.with_name(output.name + ".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file() and not path.is_symlink():
                bundle.write(path, path.relative_to(output.parent))
    return archive


def run_process(command: list[str], root: Path, environment: dict, log: Any, timeout: float) -> int:
    """Bound a worker and terminate its process group on timeout or user interruption."""
    process = subprocess.Popen(
        command,
        cwd=root,
        env=environment,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=os.name == "posix",
    )
    try:
        return process.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
            process.wait(timeout=5)
        except (subprocess.TimeoutExpired, ProcessLookupError):
            pass
        finally:
            # The worker can exit on SIGTERM while a descendant ignores it.
            # Reaping only the direct child must not leave that group running.
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                elif process.poll() is None:
                    process.kill()
            except ProcessLookupError:
                pass
            process.wait()
        raise


def read_worker_result(destination: Path, exit_code: int) -> dict[str, Any]:
    """Retain a native crash's exit status even if its reserved result file is empty."""
    try:
        record = json.loads(destination.read_text())
        if not isinstance(record, dict) or record.get("status") not in ("ok", "error"):
            raise ValueError("Invalid worker result schema")
    except (OSError, ValueError) as error:
        record = {"status": "error", "error": f"Cannot read worker result: {error}"}
    record["exit_code"] = exit_code
    if exit_code != 0 and record.get("status") == "ok":
        record.update(status="error", error="Worker exited unsuccessfully")
    return record


def _numbers(value: Any) -> tuple[Any, list[float]]:
    if isinstance(value, list):
        children = [_numbers(child) for child in value]
        return [shape for shape, _ in children], [v for _, values in children for v in values]
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("Expected numerical arrays or scalars")
    return None, [float(value)]


def compare_pair(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Compare complete matched checkpoints without hiding missing or failed workers."""
    targets = {
        side + "_execution_target": record.get("execution_target")
        or (target_label(record["job"]) if "job" in record else "unspecified")
        for side, record in (("left", left), ("right", right))
    }
    if left.get("status") != "ok" or right.get("status") != "ok":
        return {"status": "unavailable", "reason": "At least one worker did not succeed", **targets}
    fields = {}
    for field in (
        "initial_parameters",
        "initial_gradients",
        "one_update_parameters",
        "final_parameters",
        "initial_sat",
        "one_update_sat",
        "final_sat",
    ):
        try:
            a_shape, a = _numbers(left[field])
            b_shape, b = _numbers(right[field])
            if a_shape != b_shape or not a or not all(math.isfinite(v) for v in a + b):
                raise ValueError("Shape mismatch, empty array or nonfinite values")
            differences = [abs(x - y) for x, y in zip(a, b, strict=True)]
            # Symmetric tolerance avoids selecting either framework as ground truth.
            passed = all(
                abs(x - y) <= 3e-6 + 3e-4 * max(abs(x), abs(y)) for x, y in zip(a, b, strict=True)
            )
            fields[field] = {"passed": passed, "max_abs_difference": max(differences)}
        except (KeyError, TypeError, ValueError) as error:
            fields[field] = {"passed": False, "error": str(error)}
    return {
        **targets,
        "status": "ok" if all(row["passed"] for row in fields.values()) else "mismatch",
        "rtol": 3e-4,
        "atol": 3e-6,
        "fields": fields,
    }


def _capture(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _metadata(
    root: Path, args: argparse.Namespace, jobs: list[dict], worker_environment: dict
) -> dict:
    interpreters = {
        backend: str(getattr(args, backend + "_python").expanduser().absolute())
        for backend in args.backends
    }
    package_probe = (
        "import importlib.metadata as m,json; "
        "print(json.dumps({d.metadata['Name']: d.version for d in m.distributions()}, "
        "sort_keys=True))"
    )
    files = (
        "benchmarks/accelerators.py",
        "benchmarks/accelerator_worker.py",
        "benchmarks/accelerator_checks.py",
        "benchmarks/performance_native.py",
        "benchmarks/performance_kb.py",
    )
    return {
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_sha": _capture(["git", "-C", str(root), "rev-parse", "HEAD"]),
        "source_dirty": bool(_capture(["git", "-C", str(root), "status", "--porcelain"])),
        "source_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in files
            if (root / name).exists()
        },
        "system": platform.system(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "linux_cpu_info": _capture(["lscpu"]) if sys.platform.startswith("linux") else None,
        "macos": platform.mac_ver()[0],
        "python": sys.version,
        "cpu_model": _capture(["sysctl", "-n", "machdep.cpu.brand_string"])
        if sys.platform == "darwin"
        else None,
        "memory_bytes": _capture(["sysctl", "-n", "hw.memsize"])
        if sys.platform == "darwin"
        else None,
        "profile": args.profile,
        "tf_placement": args.tf_placement,
        "accelerator": args.accelerator,
        "tf32": args.tf32,
        "worker_environment": {
            key: worker_environment.get(key)
            for key in (
                "TF_ENABLE_ONEDNN_OPTS",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS",
                "TF_NUM_INTEROP_THREADS",
            )
        },
        "interpreters": interpreters,
        "installed_packages": {
            backend: _capture([python, "-c", package_probe])
            for backend, python in interpreters.items()
        },
        "nvidia_smi": _capture(["nvidia-smi"]) if args.accelerator == "cuda" else None,
        "timeout_per_worker_s": args.timeout,
        "jobs": jobs,
        "execution": "eager; both frameworks run serially in fresh processes",
        "scope": (
            "NVIDIA CUDA validation; not a held-out learning study"
            if args.accelerator == "cuda"
            else "Apple GPU validation; not CUDA coverage or a held-out learning study"
        ),
    }


def _comparisons(records: list[dict]) -> list[dict]:
    indexed = {
        (r["job"]["case"]["id"], r["job"]["repeat"], r["job"]["backend"], r["job"]["device"]): r
        for r in records
        if r["job"]["case"]["kind"] != "checks"
    }
    pairs = []
    for case, repeat in sorted({key[:2] for key in indexed}):
        for a, b in (
            (("torch", "cpu"), ("torch", "gpu")),
            (("tensorflow", "cpu"), ("tensorflow", "gpu")),
            (("tensorflow", "cpu"), ("torch", "cpu")),
            (("tensorflow", "gpu"), ("torch", "gpu")),
        ):
            left, right = indexed.get((case, repeat, *a)), indexed.get((case, repeat, *b))
            if left is not None and right is not None:
                pairs.append(
                    {
                        "case": case,
                        "repeat": repeat,
                        "comparison": target_label(left["job"])
                        + " vs "
                        + target_label(right["job"]),
                        **compare_pair(left, right),
                    }
                )
    return pairs


def main() -> int:
    """Run the requested matrix and always package completed/error records for sharing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "standard"), default="smoke")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--backends", nargs="+", choices=("torch", "tensorflow"), default=["torch", "tensorflow"]
    )
    parser.add_argument("--devices", nargs="+", choices=("cpu", "gpu"), default=["cpu", "gpu"])
    parser.add_argument("--accelerator", choices=("apple", "cuda"), default="apple")
    parser.add_argument(
        "--tf32",
        choices=("disabled", "default"),
        default="disabled",
        help="Disable CUDA TF32 for controlled float32 comparisons, or preserve framework defaults",
    )
    for backend in ("tensorflow", "torch"):
        parser.add_argument(
            "--" + backend + "-python",
            type=Path,
            default=Path(sys.executable),
            help="Python interpreter for this backend's isolated environment",
        )
    parser.add_argument(
        "--tf-placement",
        choices=("strict", "mixed"),
        default="strict",
        help="Mixed explicitly permits TensorFlow CPU kernels while verifying GPU model matmuls",
    )
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    repeats = args.repeats if args.repeats is not None else (1 if args.profile == "smoke" else 2)
    if repeats < 1 or args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error("Repeats and timeout must be positive")
    if len(set(args.backends)) != len(args.backends) or len(set(args.devices)) != len(args.devices):
        parser.error("Duplicate backends or devices are not allowed")
    output = args.output.resolve()
    prepare_output(output)
    root = Path(__file__).resolve().parents[1]
    jobs = matrix(
        args.profile,
        tuple(args.backends),
        tuple(args.devices),
        repeats,
        args.tf_placement,
        accelerator=args.accelerator,
        tf32=args.tf32,
    )
    environment = {
        **os.environ,
        "PYTORCH_ENABLE_MPS_FALLBACK": "0",
        "PYTORCH_MPS_FAST_MATH": "0",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "TF_CPP_MIN_LOG_LEVEL": "2",
    }
    metadata = _metadata(root, args, jobs, environment)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    worker = root / "benchmarks" / "accelerator_worker.py"
    records = []
    interrupted = False
    try:
        for index, job in enumerate(jobs):
            stem = f"{index:03d}-{job['backend']}-{job['device']}-{job['case']['id']}"
            destination = output / (stem + ".json")
            command = [
                metadata["interpreters"][job["backend"]],
                str(worker),
                "--backend",
                job["backend"],
                "--device",
                job["device"],
                "--case",
                json.dumps(job["case"]),
                "--steps",
                str(job["steps"]),
                "--output",
                str(destination),
                "--tf-placement",
                job["tf_placement"],
                "--accelerator",
                job["accelerator"],
                "--tf32",
                job["tf32"],
            ]
            print(f"[{index + 1}/{len(jobs)}] {stem}", flush=True)
            started = time.perf_counter()
            try:
                with (output / (stem + ".log")).open("w") as log:
                    exit_code = run_process(
                        command,
                        root,
                        {**environment, "LTN_BACKEND": job["backend"]},
                        log,
                        args.timeout,
                    )
                record = read_worker_result(destination, exit_code)
            except subprocess.TimeoutExpired:
                record = {"status": "timeout", "error": f"Exceeded {args.timeout}s"}
            except (OSError, ValueError) as error:
                record = {"status": "error", "error": str(error)}
            except KeyboardInterrupt:
                interrupted = True
                record = {"status": "interrupted", "error": "Interrupted by user"}
            record.update(job=job, process_elapsed_s=time.perf_counter() - started)
            record.setdefault("execution_target", target_label(job))
            records.append(record)
            with (output / "results.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            print(f"  {record['status']}", flush=True)
            if interrupted:
                break
    finally:
        comparisons = _comparisons(records)
        success = (
            len(records) == len(jobs)
            and all(r.get("status") == "ok" for r in records)
            and all(r["status"] == "ok" for r in comparisons)
        )
        summary = {
            "status": "ok" if success else "needs_review",
            "expected_workers": len(jobs),
            "completed_workers": len(records),
            "successful_workers": sum(r.get("status") == "ok" for r in records),
            "not_run_jobs": jobs[len(records) :],
            "comparisons": comparisons,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        archive = make_archive(output)
        print(f"\nResult: {summary['status']}\nUpload this file: {archive}", flush=True)
    return 130 if interrupted else (0 if success else 1)


if __name__ == "__main__":
    raise SystemExit(main())
