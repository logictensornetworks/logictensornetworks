"""CPU dry runs and failure handling for the isolated Apple GPU worker."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from benchmarks import accelerator_worker

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "benchmarks" / "accelerator_worker.py"


class AcceleratorWorkerTests(unittest.TestCase):
    """Exercise real native training and preserve evidence when a worker fails."""

    def run_worker(
        self,
        directory: str,
        backend: str,
        case: dict,
        *,
        device: str = "cpu",
        steps: int = 1,
        tf_placement: str | None = None,
    ) -> tuple[subprocess.CompletedProcess, Path]:
        """Run the CLI in a fresh interpreter, with bounded CPU resources."""
        output = Path(directory) / "result.json"
        result = subprocess.run(
            [
                sys.executable,
                str(WORKER),
                "--backend",
                backend,
                "--device",
                device,
                "--case",
                json.dumps(case),
                "--output",
                str(output),
                "--steps",
                str(steps),
                *(["--tf-placement", tf_placement] if tf_placement is not None else []),
            ],
            cwd=ROOT,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "TF_NUM_INTRAOP_THREADS": "1",
                "TF_NUM_INTEROP_THREADS": "1",
                "TF_CPP_MIN_LOG_LEVEL": "3",
            },
            capture_output=True,
            text=True,
            timeout=90,
        )
        return result, output

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_torch_one_step_is_reset_and_matches_sgd(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result, output = self.run_worker(
                directory, "torch", {"kind": "neural", "n": 8, "d": 2, "width": 4, "hidden": 1}
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            record = json.loads(output.read_text())
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["tf_placement"], "strict")
        self.assertEqual(record["execution_target"], "torch-cpu")
        self.assertTrue(all(record["checks"].values()))
        # Only the initial two-layer forward is observed, never subsequent training.
        self.assertEqual(record["placement"]["model_matmuls"], ["cpu", "cpu"])
        self.assertTrue(all(device == "cpu" for device in record["placement"]["parameters"]))
        self.assertEqual(record["placement"]["initial_output"], "cpu")
        self.assertTrue(all(device == "cpu" for device in record["placement"]["initial_gradients"]))
        for initial, gradient, updated, final in zip(
            record["initial_parameters"],
            record["initial_gradients"],
            record["one_update_parameters"],
            record["final_parameters"],
            strict=True,
        ):
            expected = np.asarray(initial) - 0.05 * np.asarray(gradient)
            np.testing.assert_allclose(updated, expected, rtol=1e-6, atol=1e-7)
            # Cold-call and warmup updates must not leak into the measured trajectory.
            np.testing.assert_array_equal(updated, final)
        self.assertGreater(record["final_sat"], record["initial_sat"])
        self.assertGreater(record["timing"]["first_training_step_s"], 0)
        self.assertGreater(record["timing"]["warm_training_s"], 0)

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("tensorflow", "lark")),
        "TensorFlow and the parser extra are required",
    )
    def test_tensorflow_cpu_typed_grounding_trains(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result, output = self.run_worker(
                directory,
                "tensorflow",
                {"kind": "typed", "n": 3, "labels": 2},
                steps=2,
                tf_placement="mixed",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            record = json.loads(output.read_text())
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["tf_placement"], "mixed")
        self.assertEqual(record["tensorflow_placement_policy"], "strict")
        self.assertEqual(record["execution_target"], "tensorflow-cpu")
        self.assertFalse(record["device_info"]["soft_device_placement"])
        self.assertEqual(len(record["placement"]["model_matmuls"]), 1)
        self.assertTrue(all(record["checks"].values()))
        self.assertTrue(all("CPU:0" in value for value in record["placement"]["parameters"]))
        self.assertIn("CPU:0", record["placement"]["final_output"])
        self.assertGreater(record["final_sat"], record["initial_sat"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    @unittest.skipIf(platform.system() == "Darwin", "This tests a host without Apple GPU support")
    def test_gpu_request_fails_without_silently_using_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result, output = self.run_worker(
                directory, "torch", {"kind": "relations", "n": 2}, device="gpu"
            )
            self.assertNotEqual(result.returncode, 0)
            record = json.loads(output.read_text())
        self.assertEqual(record["status"], "error")
        self.assertIn("Apple", record["error"])
        self.assertIn("traceback", record)

    def test_existing_output_is_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            output.write_text("previous evidence\n")
            result, _ = self.run_worker(directory, "torch", {"kind": "neural", "n": 2})
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(output.read_text(), "previous evidence\n")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_invalid_numeric_input_still_writes_valid_error_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result, output = self.run_worker(
                directory, "torch", {"kind": "relations", "n": 2, "lr": float("nan")}
            )
            self.assertNotEqual(result.returncode, 0)
            record = json.loads(output.read_text())
        self.assertEqual(record["status"], "error")
        self.assertIn("finite and positive", record["error"])
        self.assertIsNone(record["case"]["lr"])

    def test_mixed_allows_host_results_but_requires_every_model_matmul_on_gpu(self) -> None:
        gpu, cpu = "/device:GPU:0", "/device:CPU:0"
        observed = {
            "parameters": [gpu],
            "initial_output": cpu,
            "initial_gradients": [cpu],
            "model_matmuls": [gpu],
        }
        strict = accelerator_worker._placement_checks(observed, "tensorflow", "/GPU:0")
        self.assertFalse(strict["output_placement"])
        self.assertFalse(strict["gradient_placement"])
        mixed = accelerator_worker._placement_checks(observed, "tensorflow", "/GPU:0", "mixed")
        self.assertTrue(all(mixed.values()))
        for values in ([], [cpu], [gpu, cpu]):
            with self.subTest(matmuls=values):
                checks = accelerator_worker._placement_checks(
                    {**observed, "model_matmuls": values}, "tensorflow", "/GPU:0", "mixed"
                )
                self.assertFalse(checks["model_matmul_placement"])
        checks = accelerator_worker._placement_checks(
            {**observed, "parameters": [cpu]}, "tensorflow", "/GPU:0", "mixed"
        )
        self.assertFalse(checks["parameter_placement"])
        checks = accelerator_worker._placement_checks(
            {
                "parameters": ["mps:0"],
                "initial_output": "cpu",
                "initial_gradients": ["cpu"],
                "model_matmuls": ["mps:0"],
            },
            "torch",
            "mps",
            "mixed",
        )
        self.assertFalse(checks["output_placement"])
        self.assertFalse(checks["gradient_placement"])

    def test_soft_placement_is_opt_in_and_cannot_hide_a_missing_gpu(self) -> None:
        native = SimpleNamespace(
            config=Mock(),
            keras=SimpleNamespace(mixed_precision=Mock(), utils=Mock()),
        )
        physical = SimpleNamespace(name="/physical_device:GPU:0")
        native.config.list_physical_devices.return_value = [physical]
        with (
            patch.dict(os.environ),
            patch.dict(sys.modules, {"tensorflow": native}),
            patch.object(platform, "system", return_value="Darwin"),
            patch.object(importlib.metadata, "version", return_value="test"),
        ):
            accelerator_worker._configure("tensorflow", "gpu")
            native.config.set_soft_device_placement.assert_called_with(False)
            accelerator_worker._configure("tensorflow", "gpu", "mixed")
            native.config.set_soft_device_placement.assert_called_with(True)
            accelerator_worker._configure("tensorflow", "cpu", "mixed")
            native.config.set_soft_device_placement.assert_called_with(False)
            native.config.set_visible_devices.assert_called_with([], "GPU")
            native.config.list_physical_devices.return_value = []
            with self.assertRaisesRegex(RuntimeError, "No available TensorFlow Apple GPU"):
                accelerator_worker._configure("tensorflow", "gpu", "mixed")


if __name__ == "__main__":
    unittest.main()
