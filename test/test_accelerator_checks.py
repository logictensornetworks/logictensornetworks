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
