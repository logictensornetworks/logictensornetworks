"""Accelerator diagnostics have a CPU oracle and isolate individual failures."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import textwrap
import unittest


class TestAcceleratorChecks(unittest.TestCase):
    def run_backend(self, backend: str, code: str) -> None:
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            cwd=pathlib.Path(__file__).resolve().parents[1],
            env={**os.environ, "LTN_BACKEND": backend, "TF_CPP_MIN_LOG_LEVEL": "3"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 77:
            self.skipTest(result.stdout.strip())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_cpu_behavior_checks_on_available_backends(self) -> None:
        checked = False
        for backend in ("tensorflow", "torch"):
            if not importlib.util.find_spec(backend) or not importlib.util.find_spec("lark"):
                continue
            checked = True
            with self.subTest(backend=backend):
                self.run_backend(
                    backend,
                    f"""
                    import json
                    import ltn
                    import {backend} as native
                    from benchmarks.accelerator_checks import run_checks
                    device = {'"cpu"' if backend == "torch" else '"/CPU:0"'}
                    with native.device(device):
                        checks = run_checks(ltn,native,{backend!r},device)
                    assert len(checks) == 5, checks
                    assert all(check["status"] == "ok" for check in checks), checks
                    assert len(set(check["name"] for check in checks)) == len(checks)
                    assert all(check["details"]["requested_device"] == device for check in checks)
                    for check in checks:
                        details = check["details"]
                        assert details["allow_host_results"] is False, details
                        if check["name"] == "masked_quantification_empty_gradient":
                            assert details["model_matmuls"] is None, details
                            assert details["source_devices"], details
                        else:
                            assert details["model_matmuls"], details
                        assert details["gradient_norm"] > 0, details
                        assert details["devices"], details
                    from benchmarks.performance_native import build as build_native
                    from benchmarks.performance_kb import build as build_kb
                    for build, case in (
                        (build_native, {{"kind":"neural","n":4,"d":2,"width":3,"hidden":1}}),
                        (build_kb, {{"kind":"kb_facts","n":2,"rules":2}}),
                    ):
                        with native.device(device):
                            workload = build(ltn,native,{backend!r},case)
                            observed = []
                            workload["set_matmul_observer"](observed.append)
                            first = workload["evaluate"]()
                            assert len(observed) == 2, observed
                            workload["set_matmul_observer"](None)
                            second = workload["evaluate"]()
                            assert len(observed) == 2, "Observer remained active after disablement"
                            if {backend!r} == "torch":
                                native.testing.assert_close(first,second)
                            else:
                                native.debugging.assert_equal(first,second)
                    json.dumps(checks,allow_nan=False)
                """,
                )
        if not checked:
            self.skipTest("Install a native backend and ltn[parser] for these checks")

    def test_host_results_are_allowed_only_for_explicit_tensorflow_gpu_mixed_mode(self) -> None:
        from benchmarks.accelerator_checks import _result_device_matches

        self.assertFalse(_result_device_matches("/device:CPU:0", "tensorflow", "/GPU:0"))
        self.assertTrue(_result_device_matches("/device:CPU:0", "tensorflow", "/GPU:0", "mixed"))
        self.assertFalse(_result_device_matches("cpu", "torch", "mps", "mixed"))
        self.assertFalse(_result_device_matches("/device:GPU:0", "tensorflow", "/CPU:0", "mixed"))

    def test_cuda_placement_requires_the_requested_device_index(self) -> None:
        from benchmarks.accelerator_checks import _device_matches, _result_device_matches

        self.assertTrue(_device_matches("cuda:0", "torch", "cuda:0"))
        self.assertTrue(_device_matches("cuda:1", "torch", "cuda:1"))
        self.assertFalse(_device_matches("cuda:1", "torch", "cuda:0"))
        self.assertFalse(_device_matches("cuda:0", "torch", "cuda:1"))
        self.assertFalse(_result_device_matches("cuda:1", "torch", "cuda:0", "mixed"))
        self.assertFalse(_result_device_matches("cpu", "torch", "cuda:0", "mixed"))
        # CPU and MPS tensors may omit their sole device's index in the native spelling.
        self.assertTrue(_device_matches("cpu", "torch", "cpu:0"))
        self.assertTrue(_device_matches("mps:0", "torch", "mps"))
        self.assertFalse(_device_matches("/device:GPU:1", "tensorflow", "/GPU:0"))

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("lark"),
        "PyTorch and the parser extra are needed",
    )
    def test_source_and_matmul_misplacement_fail_before_host_verification(self) -> None:
        self.run_backend(
            "torch",
            """
            from unittest.mock import patch
            import torch
            import ltn
            from benchmarks.accelerator_checks import run_checks

            # Meta is a placement sentinel: no accelerator execution is claimed.
            for stage in ("source", "matmul"):
                owner = torch if stage == "source" else torch.Tensor
                attribute = "tensor" if stage == "source" else "__matmul__"
                original = getattr(owner, attribute)
                calls = 0
                def misplaced(*args, **kwargs):
                    global calls
                    result = original(*args, **kwargs)
                    calls += 1
                    return result.to("meta") if calls == 1 else result
                with patch.object(owner, attribute, misplaced):
                    checks = run_checks(ltn, torch, "torch", "cpu")
                failed = [check for check in checks if check["status"] == "error"]
                assert len(failed) == 1, checks
                assert failed[0]["name"] == "native_cartesian_diagonal_gradients"
                assert "Expected execution on cpu, observed meta" in failed[0]["error"]
                if stage == "matmul":
                    assert failed[0]["details"]["source_devices"] == ["cpu", "cpu"]
                    assert failed[0]["details"]["model_matmuls"] == ["meta"]
                assert all(check["status"] == "ok" for check in checks[1:]), checks
            """,
        )

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("lark"),
        "PyTorch and the parser extra are needed",
    )
    def test_real_cuda_literals_masks_and_model_gradients(self) -> None:
        self.run_backend(
            "torch",
            """
            import json
            import sys
            import torch
            import ltn
            from benchmarks.accelerator_checks import run_checks

            if not torch.cuda.is_available():
                print("No CUDA accelerator is available")
                sys.exit(77)
            # A nondefault GPU is useful when present: every source and operation must follow it.
            device = f"cuda:{torch.cuda.device_count() - 1}"
            with torch.device(device):
                checks = run_checks(ltn, torch, "torch", device)
            assert len(checks) == 5, checks
            assert all(check["status"] == "ok" for check in checks), checks
            for check in checks:
                details = check["details"]
                assert details["requested_device"] == device
                assert details["allow_host_results"] is False
                assert details["gradient_norm"] > 0
                assert details["devices"] and set(details["devices"]) == {device}
                if check["name"].startswith("parser_"):
                    assert details["literal_device"] == "cpu"
                    assert details["default_context_cleared"] is True
                    for key in ("domain_device", "model_device", "explicit_predicate_device",
                                "result_device"):
                        assert details[key] == device, details
                else:
                    assert details["source_devices"]
                    assert set(details["source_devices"]) == {device}
                if check["name"] == "masked_quantification_empty_gradient":
                    assert details["empty_gradient"] == 0.
                    assert details["model_matmuls"] is None
                else:
                    assert details["model_matmuls"]
                    assert set(details["model_matmuls"]) == {device}
            json.dumps(checks, allow_nan=False)
            """,
        )

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("lark"),
        "PyTorch and the parser extra are needed",
    )
    def test_one_failure_is_recorded_without_skipping_remaining_checks(self) -> None:
        self.run_backend(
            "torch",
            """
            from unittest.mock import patch
            import torch
            import ltn
            from benchmarks.accelerator_checks import run_checks
            error = RuntimeError("injected failure")
            with patch.object(ltn.Predicate,"FromLogits",side_effect=error):
                checks = run_checks(ltn,torch,"torch","cpu")
            failed = [check for check in checks if check["status"] == "error"]
            assert len(failed) == 1, checks
            assert failed[0]["name"] == "from_logits_class_indexing"
            assert "RuntimeError: injected failure" in failed[0]["error"]
            assert all(check["status"] == "ok" for check in checks[-2:]), checks
        """,
        )

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("lark"),
        "PyTorch and the parser extra are needed",
    )
    def test_literal_checks_reject_disconnected_model_gradients(self) -> None:
        self.run_backend(
            "torch",
            """
            from unittest.mock import patch
            import torch
            import ltn
            from ltn.parser import Grounding
            from benchmarks.accelerator_checks import run_checks
            original = Grounding.sat
            def detached(self, *args, **kwargs):
                return original(self, *args, **kwargs).detach()
            with patch.object(Grounding, "sat", detached):
                checks = run_checks(ltn, torch, "torch", "cpu")
            failed = [check for check in checks if check["status"] == "error"]
            assert {check["name"] for check in failed} == {
                "parser_true_literal_explicit_device", "parser_false_literal_explicit_device"
            }, checks
            assert all("grad" in check["error"] for check in failed), failed
            assert all(check["status"] == "ok" for check in checks[:3]), checks
            """,
        )

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("lark"),
        "PyTorch and the parser extra are needed",
    )
    def test_literal_probe_clears_outer_default_device_context(self) -> None:
        self.run_backend(
            "torch",
            """
            import torch
            import ltn
            from benchmarks.accelerator_checks import run_checks
            # Meta is a placement-context sentinel, not a claim of accelerator execution.
            with torch.device("meta"):
                checks = run_checks(ltn,torch,"torch","cpu")
            literals = [check for check in checks if check["name"].startswith("parser_")]
            assert len(literals) == 2
            for check in literals:
                assert check["status"] == "ok", check
                assert check["details"]["literal_device"] == "cpu"
                assert check["details"]["explicit_predicate_device"] == "cpu"
                assert check["details"]["default_context_cleared"] is True
        """,
        )
