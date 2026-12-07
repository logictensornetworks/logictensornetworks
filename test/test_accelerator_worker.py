"""CPU dry runs and failure handling for the isolated accelerator worker."""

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
        accelerator: str | None = None,
        tf32: str | None = None,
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
                *(["--accelerator", accelerator] if accelerator is not None else []),
                *(["--tf32", tf32] if tf32 is not None else []),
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
        self.assertEqual(record["accelerator"], "apple")
        self.assertEqual(record["tf32"], "disabled")
        self.assertFalse(record["precision"]["applicable"])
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
                accelerator="cuda",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            record = json.loads(output.read_text())
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["tf_placement"], "mixed")
        self.assertEqual(record["tensorflow_placement_policy"], "strict")
        self.assertEqual(record["execution_target"], "tensorflow-cpu")
        self.assertEqual(record["accelerator"], "cuda")
        self.assertFalse(record["precision"]["applicable"])
        self.assertFalse(record["device_info"]["soft_device_placement"])
        self.assertEqual(len(record["placement"]["model_matmuls"]), 1)
        self.assertTrue(all(record["checks"].values()))
        self.assertTrue(all("CPU:0" in value for value in record["placement"]["parameters"]))
        self.assertIn("CPU:0", record["placement"]["final_output"])
        threading = record["threading_configuration"]
        self.assertIn("0 means automatic/default", threading["interpretation"])
        for name in ("intra_op_threads", "inter_op_threads"):
            self.assertIsInstance(threading[name], int)
            self.assertGreaterEqual(threading[name], 0)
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

    def test_torch_cuda_requires_native_support_and_controls_both_precision_api_families(
        self,
    ) -> None:
        for modern in (False, True):
            with self.subTest(modern=modern):
                matmul = SimpleNamespace(
                    **({"fp32_precision": "tf32"} if modern else {"allow_tf32": True})
                )
                cudnn = SimpleNamespace(
                    version=lambda: 91002,
                    **(
                        {
                            "fp32_precision": "tf32",
                            "conv": SimpleNamespace(fp32_precision="tf32"),
                            "rnn": SimpleNamespace(fp32_precision="tf32"),
                        }
                        if modern
                        else {"allow_tf32": True}
                    ),
                )
                native = SimpleNamespace(
                    cuda=Mock(),
                    backends=SimpleNamespace(
                        cuda=SimpleNamespace(matmul=matmul), cudnn=cudnn, fp32_precision="ieee"
                    ),
                    version=SimpleNamespace(cuda="12.8"),
                    set_num_threads=Mock(),
                    set_num_interop_threads=Mock(),
                    set_default_dtype=Mock(),
                    manual_seed=Mock(),
                    float32="float32",
                )
                native.cuda.is_available.return_value = True
                native.cuda.get_device_properties.return_value = SimpleNamespace(
                    name="NVIDIA test GPU", major=8, minor=9, total_memory=24 * 1024**3
                )
                with patch.dict(os.environ), patch.dict(sys.modules, {"torch": native}):
                    os.environ["NVIDIA_TF32_OVERRIDE"] = "1"
                    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "1"
                    _, device, info = accelerator_worker._configure(
                        "torch", "gpu", accelerator="cuda", tf32="default"
                    )
                    self.assertEqual(device, "cuda:0")
                    self.assertEqual(info["cuda_version"], "12.8")
                    self.assertEqual(info["device_details"]["name"], "NVIDIA test GPU")
                    if modern:
                        self.assertEqual(info["precision"]["global_fp32_precision"], "ieee")
                    self.assertEqual(os.environ["NVIDIA_TF32_OVERRIDE"], "1")
                    self.assertEqual(
                        getattr(matmul, "fp32_precision" if modern else "allow_tf32"),
                        "tf32" if modern else True,
                    )
                    _, _, info = accelerator_worker._configure("torch", "gpu", accelerator="cuda")
                    self.assertEqual(os.environ["NVIDIA_TF32_OVERRIDE"], "0")
                    self.assertEqual(os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"], "0")
                    self.assertTrue(info["precision"]["applicable"])
                    if modern:
                        self.assertEqual(matmul.fp32_precision, "ieee")
                        self.assertEqual(cudnn.fp32_precision, "ieee")
                        self.assertEqual(cudnn.conv.fp32_precision, "ieee")
                        self.assertEqual(cudnn.rnn.fp32_precision, "ieee")
                        self.assertEqual(info["precision"]["matmul_fp32_precision"], "ieee")
                    else:
                        self.assertIs(matmul.allow_tf32, False)
                        self.assertIs(cudnn.allow_tf32, False)
                        self.assertIs(info["precision"]["matmul_allow_tf32"], False)
                    native.cuda.is_available.return_value = False
                    with self.assertRaisesRegex(RuntimeError, "CUDA"):
                        accelerator_worker._configure("torch", "gpu", accelerator="cuda")
                    native.cuda.is_available.return_value = True
                    native.version.cuda = None
                    with self.assertRaisesRegex(RuntimeError, "built with CUDA"):
                        accelerator_worker._configure("torch", "gpu", accelerator="cuda")

    def test_tensorflow_cuda_requires_cuda_build_and_gpu_and_records_precision(self) -> None:
        native = SimpleNamespace(
            config=Mock(),
            test=Mock(),
            sysconfig=Mock(),
            keras=SimpleNamespace(mixed_precision=Mock(), utils=Mock()),
        )
        physical = SimpleNamespace(name="/physical_device:GPU:0")
        native.config.list_physical_devices.return_value = [physical]
        native.test.is_built_with_cuda.return_value = True
        native.sysconfig.get_build_info.return_value = {
            "cuda_version": "12.5",
            "cudnn_version": "9",
        }
        native.config.experimental.get_device_details.return_value = {
            "device_name": "NVIDIA test GPU",
            "compute_capability": (8, 9),
        }
        native.config.experimental.tensor_float_32_execution_enabled.return_value = False
        with patch.dict(os.environ), patch.dict(sys.modules, {"tensorflow": native}):
            _, device, info = accelerator_worker._configure("tensorflow", "gpu", accelerator="cuda")
            self.assertEqual(device, "/GPU:0")
            native.config.set_soft_device_placement.assert_called_with(False)
            native.config.experimental.enable_tensor_float_32_execution.assert_called_once_with(
                False
            )
            self.assertFalse(info["precision"]["tf32_execution_enabled"])
            self.assertEqual(info["build_info"]["cuda_version"], "12.5")
            self.assertEqual(info["device_details"]["device_name"], "NVIDIA test GPU")
            native.config.experimental.enable_tensor_float_32_execution.reset_mock()
            accelerator_worker._configure("tensorflow", "gpu", accelerator="cuda", tf32="default")
            native.config.experimental.enable_tensor_float_32_execution.assert_not_called()
            native.test.is_built_with_cuda.return_value = False
            with self.assertRaisesRegex(RuntimeError, "built with CUDA"):
                accelerator_worker._configure("tensorflow", "gpu", accelerator="cuda")
            native.test.is_built_with_cuda.return_value = True
            native.config.list_physical_devices.return_value = []
            with self.assertRaisesRegex(RuntimeError, "CUDA GPU"):
                accelerator_worker._configure("tensorflow", "gpu", "mixed", accelerator="cuda")

    def test_cuda_synchronization_and_peak_memory_use_selected_device(self) -> None:
        native = SimpleNamespace(cuda=Mock())
        native.cuda.memory_allocated.return_value = 10
        native.cuda.max_memory_allocated.return_value = 20
        native.cuda.memory_reserved.return_value = 30
        native.cuda.max_memory_reserved.return_value = 40
        accelerator_worker._synchronize(native, "torch", "cuda:0", [])
        native.cuda.synchronize.assert_called_once_with("cuda:0")
        reset = accelerator_worker._reset_peak_memory(native, "torch", "cuda:0", "cuda")
        native.cuda.reset_peak_memory_stats.assert_called_once_with("cuda:0")
        self.assertTrue(reset["peak_stats_reset"])
        memory = accelerator_worker._memory(native, "torch", "cuda:0")
        self.assertEqual(memory["peak_allocated_bytes"], 20)
        self.assertEqual(memory["peak_reserved_bytes"], 40)
        native.cuda.reset_peak_memory_stats.reset_mock()
        accelerator_worker._reset_peak_memory(native, "torch", "cpu", "cuda")
        native.cuda.reset_peak_memory_stats.assert_not_called()
        tensorflow = SimpleNamespace(config=Mock())
        tensorflow.config.experimental.get_memory_info.return_value = {"current": 10, "peak": 20}
        reset = accelerator_worker._reset_peak_memory(tensorflow, "tensorflow", "/GPU:0", "cuda")
        tensorflow.config.experimental.reset_memory_stats.assert_called_once_with("GPU:0")
        self.assertTrue(reset["peak_stats_reset"])
        self.assertEqual(accelerator_worker._memory(tensorflow, "tensorflow", "/GPU:0")["peak"], 20)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_cuda_lane_cpu_dry_run_keeps_cpu_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result, output = self.run_worker(
                directory, "torch", {"kind": "relations", "n": 2}, accelerator="cuda"
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            record = json.loads(output.read_text())
        self.assertEqual(record["execution_target"], "torch-cpu")
        self.assertFalse(record["precision"]["applicable"])
        self.assertEqual(record["placement"]["parameters"], ["cpu", "cpu"])
        self.assertTrue(record["device_info"]["cuda_hidden_for_cpu"])
        self.assertGreater(record["final_sat"], record["initial_sat"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_worker_records_configured_environment_without_unrelated_secrets(self) -> None:
        for inherited_mkl in (None, "2"):
            with (
                self.subTest(inherited_mkl=inherited_mkl),
                patch.dict(
                    os.environ,
                    {"TF_ENABLE_ONEDNN_OPTS": "0", "LTN_TEST_SECRET": "must-not-appear"},
                ),
                tempfile.TemporaryDirectory() as directory,
            ):
                if inherited_mkl is None:
                    os.environ.pop("MKL_NUM_THREADS", None)
                else:
                    os.environ["MKL_NUM_THREADS"] = inherited_mkl
                result, output = self.run_worker(
                    directory, "torch", {"kind": "relations", "n": 2}, accelerator="cuda"
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                contents = output.read_text()
                record = json.loads(contents)
                self.assertEqual(
                    record["execution_environment"],
                    {
                        "TF_ENABLE_ONEDNN_OPTS": "0",
                        "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": inherited_mkl or "4",
                        "TF_NUM_INTRAOP_THREADS": "1",
                        "TF_NUM_INTEROP_THREADS": "1",
                    },
                )
                self.assertEqual(record["threading_configuration"]["intra_op_threads"], 1)
                self.assertEqual(record["threading_configuration"]["inter_op_threads"], 1)
                self.assertNotIn("LTN_TEST_SECRET", contents)
                self.assertNotIn("must-not-appear", contents)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_training_rejects_all_zero_gradients_but_accepts_some_zero_parameters(self) -> None:
        code = r"""
import sys
from unittest.mock import patch
import numpy as np
import torch
import ltn
from benchmarks.accelerator_worker import _training

sys.path.insert(0, "benchmarks")
original = torch.autograd.grad
for all_zero in (True, False):
    record = {"tf_placement": "strict", "accelerator": "cuda"}
    def gradients(loss, parameters):
        actual = original(loss, parameters)
        return [torch.zeros_like(value) if all_zero or index == 0 else value
                for index, value in enumerate(actual)]
    with patch.object(torch.autograd, "grad", side_effect=gradients):
        try:
            _training(ltn, torch, "torch", "cpu", {"kind": "relations", "n": 2}, 2, record)
        except AssertionError as error:
            assert all_zero, record
            assert record["checks"]["nonzero_model_gradients"] is False, record
            assert "nonzero_model_gradients" in str(error), error
        else:
            assert not all_zero, "A workload with entirely zero gradients was accepted"
            assert record["checks"]["nonzero_model_gradients"] is True, record
            assert not np.any(record["initial_gradients"][0]), record
            assert np.any(record["initial_gradients"][1]), record
            assert all(record["checks"].values()), record
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env={**os.environ, "LTN_BACKEND": "torch", "OMP_NUM_THREADS": "1"},
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_native_cuda_training_when_available(self) -> None:
        checked = False
        for backend in ("torch", "tensorflow"):
            if not importlib.util.find_spec(backend):
                continue
            expression = (
                "bool(native.version.cuda and native.cuda.is_available())"
                if backend == "torch"
                else (
                    "native.test.is_built_with_cuda() "
                    "and bool(native.config.list_physical_devices('GPU'))"
                )
            )
            probe = subprocess.run(
                [sys.executable, "-c", f"import {backend} as native; print({expression})"],
                capture_output=True,
                text=True,
                timeout=45,
                env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"},
            )
            self.assertEqual(probe.returncode, 0, probe.stdout + probe.stderr)
            if probe.stdout.strip().splitlines()[-1] != "True":
                continue
            checked = True
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as directory:
                result, output = self.run_worker(
                    directory,
                    backend,
                    {"kind": "neural", "n": 8, "d": 2, "width": 4, "hidden": 1},
                    device="gpu",
                    accelerator="cuda",
                )
                record = json.loads(output.read_text())
                self.assertEqual(result.returncode, 0, str(record) + result.stderr)
                self.assertEqual(
                    record["execution_target"],
                    "torch-cuda" if backend == "torch" else "tensorflow-cuda-strict",
                )
                self.assertTrue(all(record["checks"].values()))
                self.assertTrue(record["precision"]["applicable"])
                self.assertTrue(record["memory"]["peak_stats_reset"])
                self.assertEqual(record["memory"]["measurement_scope"], "timed_training")
                self.assertGreater(record["final_sat"], record["initial_sat"])
        if not checked:
            self.skipTest("No installed backend has an available native CUDA GPU")


if __name__ == "__main__":
    unittest.main()
