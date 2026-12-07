"""Result packaging must preserve failures and reject misleading comparisons."""

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from contextlib import suppress
from pathlib import Path
from unittest.mock import patch

from benchmarks.accelerators import (
    compare_pair,
    main,
    make_archive,
    matrix,
    prepare_output,
    read_worker_result,
    run_process,
    target_label,
)


def record() -> dict:
    """Return a complete small worker result for comparisons."""
    return {
        "status": "ok",
        "initial_parameters": [[[0.2], [0.4]], [0.1]],
        "initial_gradients": [[[0.03], [0.01]], [0.02]],
        "one_update_parameters": [[[0.2015], [0.4005]], [0.101]],
        "final_parameters": [[[0.21], [0.41]], [0.11]],
        "initial_sat": 0.6,
        "one_update_sat": 0.61,
        "final_sat": 0.7,
    }


class TestAcceleratorResults(unittest.TestCase):
    def test_successful_workers_with_numerical_mismatch_fail_and_archive_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"

            def complete(command, root, environment, log, timeout):
                result = record()
                case = json.loads(command[command.index("--case") + 1])
                backend = command[command.index("--backend") + 1]
                device = command[command.index("--device") + 1]
                if case["id"] == "relations16" and (backend, device) == ("tensorflow", "cpu"):
                    result["initial_gradients"][0][0][0] += 0.01
                destination = Path(command[command.index("--output") + 1])
                destination.write_text(json.dumps(result))
                return 0

            with (
                patch.object(sys, "argv", ["accelerators.py", "--output", str(output)]),
                patch("benchmarks.accelerators._capture", return_value=None),
                patch("benchmarks.accelerators.run_process", complete),
            ):
                self.assertEqual(main(), 1)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["status"], "needs_review")
            self.assertEqual(summary["expected_workers"], 16)
            self.assertEqual(summary["completed_workers"], 16)
            self.assertEqual(summary["successful_workers"], 16)
            self.assertEqual(summary["not_run_jobs"], [])
            self.assertEqual(len(summary["comparisons"]), 12)
            mismatches = [row for row in summary["comparisons"] if row["status"] == "mismatch"]
            self.assertEqual(len(mismatches), 2)
            self.assertEqual({row["case"] for row in mismatches}, {"relations16"})
            for mismatch in mismatches:
                self.assertFalse(mismatch["fields"]["initial_gradients"]["passed"])
                self.assertGreater(
                    mismatch["fields"]["initial_gradients"]["max_abs_difference"], 0.009
                )
            with zipfile.ZipFile(output.with_suffix(".zip")) as bundle:
                self.assertIsNone(bundle.testzip())
                self.assertEqual(json.loads(bundle.read("run/summary.json")), summary)
                rows = [json.loads(line) for line in bundle.read("run/results.jsonl").splitlines()]
                self.assertEqual(len(rows), 16)
                self.assertTrue(all(row["status"] == "ok" for row in rows))
                changed = next(
                    row
                    for row in rows
                    if row["job"]["case"]["id"] == "relations16"
                    and row["job"]["backend"] == "tensorflow"
                    and row["job"]["device"] == "cpu"
                )
                self.assertAlmostEqual(changed["initial_gradients"][0][0][0], 0.04)

    def test_midmatrix_interrupt_preserves_completed_current_and_not_run_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            destinations = []

            def interrupted(command, root, environment, log, timeout):
                destination = Path(command[command.index("--output") + 1])
                destinations.append(destination)
                if len(destinations) == 3:
                    destination.touch()
                    log.write('{"stage": "timed_train"}\n')
                    raise KeyboardInterrupt
                destination.write_text(json.dumps(record()))
                return 0

            with (
                patch.object(sys, "argv", ["accelerators.py", "--output", str(output)]),
                patch("benchmarks.accelerators._capture", return_value=None),
                patch("benchmarks.accelerators.run_process", interrupted),
            ):
                self.assertEqual(main(), 130)
            metadata = json.loads((output / "metadata.json").read_text())
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["status"], "needs_review")
            self.assertEqual(summary["expected_workers"], 16)
            self.assertEqual(summary["completed_workers"], 3)
            self.assertEqual(summary["successful_workers"], 2)
            self.assertEqual(summary["not_run_jobs"], metadata["jobs"][3:])
            self.assertEqual(len(destinations), 3)
            with zipfile.ZipFile(output.with_suffix(".zip")) as bundle:
                self.assertIsNone(bundle.testzip())
                self.assertEqual(json.loads(bundle.read("run/summary.json")), summary)
                self.assertEqual(json.loads(bundle.read("run/metadata.json")), metadata)
                rows = [json.loads(line) for line in bundle.read("run/results.jsonl").splitlines()]
                self.assertEqual([row["status"] for row in rows], ["ok", "ok", "interrupted"])
                self.assertEqual([row["job"] for row in rows], metadata["jobs"][:3])
                self.assertEqual(rows[-1]["error"], "Interrupted by user")
                for destination in destinations[:2]:
                    self.assertEqual(json.loads(bundle.read("run/" + destination.name)), record())
                self.assertEqual(bundle.read("run/" + destinations[-1].name), b"")
                self.assertIn(
                    b"timed_train", bundle.read("run/" + destinations[-1].with_suffix(".log").name)
                )

    def test_metadata_records_actual_worker_controls_without_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            controls = {
                "TF_ENABLE_ONEDNN_OPTS": "0",
                "OMP_NUM_THREADS": "99",
                "OPENBLAS_NUM_THREADS": "17",
                "MKL_NUM_THREADS": "29",
                "TF_NUM_INTRAOP_THREADS": "2",
                "TF_NUM_INTEROP_THREADS": "3",
            }
            expected = {
                **controls,
                "OMP_NUM_THREADS": "4",
                "OPENBLAS_NUM_THREADS": "4",
                "MKL_NUM_THREADS": "4",
            }

            def unavailable(command, root, environment, log, timeout):
                for key, value in expected.items():
                    self.assertEqual(environment[key], value)
                raise FileNotFoundError("Interpreter unavailable")

            arguments = [
                "accelerators.py",
                "--output",
                str(output),
                "--backends",
                "torch",
                "--devices",
                "cpu",
            ]
            with (
                patch.dict(
                    os.environ, {**controls, "RUNPOD_API_KEY": "sentinel-secret-must-not-appear"}
                ),
                patch.object(sys, "argv", arguments),
                patch("benchmarks.accelerators._capture", return_value=None),
                patch("benchmarks.accelerators.run_process", unavailable),
            ):
                self.assertEqual(main(), 1)
            metadata_text = (output / "metadata.json").read_text()
            metadata = json.loads(metadata_text)
            self.assertEqual(metadata["worker_environment"], expected)
            self.assertNotIn("RUNPOD_API_KEY", metadata_text)
            self.assertNotIn("sentinel-secret-must-not-appear", metadata_text)

    def test_cuda_jobs_have_distinct_targets_and_preserve_the_same_cases(self) -> None:
        apple = matrix("standard", ("tensorflow", "torch"), ("cpu", "gpu"), 2)
        cuda = matrix(
            "standard",
            ("tensorflow", "torch"),
            ("cpu", "gpu"),
            2,
            accelerator="cuda",
            tf32="disabled",
        )
        self.assertEqual(len(cuda), 72)
        self.assertEqual([job["case"] for job in apple], [job["case"] for job in cuda])
        self.assertTrue(all(job["accelerator"] == "cuda" for job in cuda))
        self.assertTrue(all(job["tf32"] == "disabled" for job in cuda))
        self.assertEqual(
            {target_label(job) for job in cuda},
            {"tensorflow-cpu", "tensorflow-cuda-strict", "torch-cpu", "torch-cuda"},
        )
        self.assertEqual(
            target_label(
                {
                    "backend": "tensorflow",
                    "device": "gpu",
                    "accelerator": "cuda",
                    "tf_placement": "mixed",
                }
            ),
            "tensorflow-cuda-mixed",
        )

    def test_cuda_cli_selects_each_framework_interpreter_and_preserves_failures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            interpreters = {
                backend: str(Path(temporary) / backend / "bin/python")
                for backend in ("tensorflow", "torch")
            }
            selected = set()

            def unavailable(command, root, environment, log, timeout):
                backend = command[command.index("--backend") + 1]
                self.assertEqual(command[0], interpreters[backend])
                self.assertEqual(command[command.index("--accelerator") + 1], "cuda")
                self.assertEqual(command[command.index("--tf32") + 1], "disabled")
                selected.add(backend)
                raise FileNotFoundError("Interpreter unavailable")

            arguments = [
                "accelerators.py",
                "--output",
                str(output),
                "--accelerator",
                "cuda",
                "--tensorflow-python",
                interpreters["tensorflow"],
                "--torch-python",
                interpreters["torch"],
                "--devices",
                "gpu",
            ]
            with (
                patch.object(sys, "argv", arguments),
                patch("benchmarks.accelerators.run_process", unavailable),
            ):
                self.assertEqual(main(), 1)
            self.assertEqual(selected, {"tensorflow", "torch"})
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["accelerator"], "cuda")
            self.assertEqual(metadata["tf32"], "disabled")
            self.assertEqual(metadata["interpreters"], interpreters)
            results = [
                json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(results), 8)
            self.assertTrue(all(row["status"] == "error" for row in results))
            self.assertEqual(
                {row["execution_target"] for row in results},
                {"tensorflow-cuda-strict", "torch-cuda"},
            )
            with zipfile.ZipFile(output.with_suffix(".zip")) as bundle:
                self.assertIsNone(bundle.testzip())

    def test_mixed_placement_has_explicit_labels_and_strict_remains_default(self) -> None:
        default = matrix("smoke", ("tensorflow", "torch"), ("cpu", "gpu"), 1)
        self.assertTrue(all(job["tf_placement"] == "strict" for job in default))
        mixed = matrix("smoke", ("tensorflow", "torch"), ("cpu", "gpu"), 1, "mixed")
        self.assertEqual(
            {target_label(job) for job in mixed},
            {"tensorflow-metal-mixed", "tensorflow-cpu", "torch-mps", "torch-cpu"},
        )
        left, right = record(), record()
        left["execution_target"], right["execution_target"] = (
            "tensorflow-cpu",
            "tensorflow-metal-mixed",
        )
        result = compare_pair(left, right)
        self.assertEqual(result["right_execution_target"], "tensorflow-metal-mixed")
        self.assertEqual(result["status"], "ok")

    def test_cli_records_and_passes_mixed_policy_without_hiding_missing_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"

            def unavailable(command, root, environment, log, timeout):
                self.assertEqual(command[command.index("--tf-placement") + 1], "mixed")
                destination = Path(command[command.index("--output") + 1])
                destination.write_text(json.dumps({"status": "error", "error": "GPU unavailable"}))
                return 1

            arguments = [
                "accelerators.py",
                "--output",
                str(output),
                "--tf-placement",
                "mixed",
                "--backends",
                "tensorflow",
                "--devices",
                "gpu",
            ]
            with (
                patch.object(sys, "argv", arguments),
                patch("benchmarks.accelerators.run_process", unavailable),
            ):
                self.assertEqual(main(), 1)
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["tf_placement"], "mixed")
            results = [
                json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()
            ]
            self.assertTrue(
                all(row["execution_target"] == "tensorflow-metal-mixed" for row in results)
            )
            self.assertTrue(all(row["status"] == "error" for row in results))

    def test_aborted_worker_keeps_exit_code_when_reserved_json_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            path.touch()
            result = read_worker_result(path, -6)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["exit_code"], -6)
        self.assertIn("result", result["error"])

    def test_timeout_terminates_worker_and_preserves_log(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log_path = Path(temporary) / "worker.log"
            with log_path.open("w") as log, self.assertRaises(subprocess.TimeoutExpired):
                run_process(
                    [
                        sys.executable,
                        "-c",
                        "import time; print('started', flush=True); time.sleep(30)",
                    ],
                    Path(temporary),
                    dict(os.environ),
                    log,
                    0.5,
                )
            self.assertIn("started", log_path.read_text())

    @unittest.skipUnless(os.name == "posix", "POSIX process-group cleanup")
    def test_timeout_kills_descendant_even_when_worker_exits_on_sigterm(self) -> None:
        child = """
import signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
signal.alarm(10)
while True:
    with Path(sys.argv[1]).open('a') as stream:
        stream.write('.')
    time.sleep(0.02)
"""
        parent = (
            "import subprocess, sys, time; "
            f"subprocess.Popen([sys.executable, '-c', {child!r}, sys.argv[1]]); "
            "time.sleep(30)"
        )
        launched = []
        original_popen = subprocess.Popen

        def start(*args, **kwargs):
            process = original_popen(*args, **kwargs)
            launched.append(process)
            return process

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            heartbeat = root / "heartbeat"
            try:
                with (
                    patch("benchmarks.accelerators.subprocess.Popen", start),
                    (root / "worker.log").open("w") as log,
                    self.assertRaises(subprocess.TimeoutExpired),
                ):
                    run_process(
                        [sys.executable, "-c", parent, str(heartbeat)],
                        root,
                        dict(os.environ),
                        log,
                        1.0,
                    )
                self.assertTrue(heartbeat.exists(), "Child did not become ready before timeout")
                size = heartbeat.stat().st_size
                time.sleep(0.2)
                self.assertEqual(heartbeat.stat().st_size, size, "Descendant survived timeout")
            finally:
                # Clean up the process group even against the unfixed implementation.
                for process in launched:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)

    def test_identical_results_pass_and_gradient_mismatch_is_retained(self) -> None:
        left, right = record(), record()
        self.assertEqual(compare_pair(left, right)["status"], "ok")
        right["initial_gradients"][0][0][0] += 0.01
        result = compare_pair(left, right)
        self.assertEqual(result["status"], "mismatch")
        self.assertFalse(result["fields"]["initial_gradients"]["passed"])
        self.assertGreater(result["fields"]["initial_gradients"]["max_abs_difference"], 0.009)

    def test_shape_nonfinite_missing_and_failed_results_cannot_pass(self) -> None:
        right = record()
        right["initial_parameters"] = [0.2, 0.4, 0.1]
        self.assertEqual(compare_pair(record(), right)["status"], "mismatch")
        right = record()
        right["final_sat"] = math.nan
        self.assertEqual(compare_pair(record(), right)["status"], "mismatch")
        right = record()
        del right["final_parameters"]
        self.assertEqual(compare_pair(record(), right)["status"], "mismatch")
        self.assertEqual(compare_pair(record(), {"status": "error"})["status"], "unavailable")

    def test_archive_preserves_failures_without_adjacent_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "run"
            prepare_output(output)
            (output / "result.json").write_text(json.dumps({"status": "error"}))
            (output / "worker.log").write_text("No Apple GPU is available\n")
            (root / "private.txt").write_text("must not be packaged")
            archive = make_archive(output)
            with zipfile.ZipFile(archive) as bundle:
                self.assertEqual(set(bundle.namelist()), {"run/result.json", "run/worker.log"})
                self.assertIn(b'"error"', bundle.read("run/result.json"))
            with self.assertRaises(FileExistsError):
                prepare_output(output)
            self.assertTrue((root / "private.txt").exists())

    def test_smoke_covers_both_backends_and_devices_without_large_jobs(self) -> None:
        jobs = matrix("smoke", ("torch", "tensorflow"), ("cpu", "gpu"), 1)
        self.assertEqual(len(jobs), 16)
        self.assertEqual(
            {job["case"]["kind"] for job in jobs}, {"checks", "neural", "relations", "kb_facts"}
        )
        self.assertEqual({job["device"] for job in jobs}, {"cpu", "gpu"})
        self.assertTrue(all(job["steps"] == 3 for job in jobs))
