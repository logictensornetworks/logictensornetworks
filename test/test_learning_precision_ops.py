"""The benchmark's accurate linear backward preserves the model being compared."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import textwrap
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install torch for precision experiments")
class TestLearningPrecisionOps(unittest.TestCase):
    def run_torch(self, program: str) -> None:
        """Run native Torch checks without selecting or importing an LTN backend."""
        root = pathlib.Path(__file__).resolve().parents[1]
        prefix = f"""
            import sys
            import numpy as np
            import torch
            sys.path.insert(0, {str(root / "benchmarks")!r})
            from learning_precision_ops import linear
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            torch.manual_seed(66)
        """
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                textwrap.dedent(prefix)
                + textwrap.dedent(program)
                + '\nassert "ltn" not in sys.modules\n',
            ],
            cwd=root,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_float32_forward_is_exactly_native(self) -> None:
        self.run_torch("""
            x = torch.randn(17, 5)
            weight = torch.randn(5, 1, requires_grad=True)
            bias = torch.randn(1, requires_grad=True)
            expected = x @ weight + bias
            for kwargs in ({}, {"accurate": False}, {"accurate": True, "chunk_rows": 3}):
                result = linear(x, weight, bias, **kwargs)
                assert result.dtype == expected.dtype == torch.float32
                assert result.device == expected.device
                assert torch.equal(result, expected)
        """)

    def test_float64_gradcheck_including_inputs(self) -> None:
        self.run_torch("""
            values = (
                torch.randn(7, 3, dtype=torch.float64, requires_grad=True),
                torch.randn(3, 1, dtype=torch.float64, requires_grad=True),
                torch.randn(1, dtype=torch.float64, requires_grad=True),
            )
            assert torch.autograd.gradcheck(
                lambda *args: linear(*args, accurate=True, chunk_rows=3), values,
                eps=1e-6, atol=1e-7, rtol=1e-5)
        """)

    def test_large_parameter_gradients_match_float64_reference(self) -> None:
        self.run_torch("""
            rng = np.random.default_rng(66)
            rows = 131101  # Two full 65536-row chunks and a nonempty final chunk.
            features = rng.normal(size=(rows, 4)).astype(np.float32)
            features *= np.array([1., 1e-3, 8., 64.], dtype=np.float32)
            upstream = rng.normal(0., 1e-6, size=(rows, 1)).astype(np.float32)
            expected_weight = features.astype(np.float64).T @ upstream.astype(np.float64)
            expected_bias = upstream.astype(np.float64).sum(axis=0)
            x = torch.from_numpy(features)  # Frozen features are the benchmark's main path.
            for chunk_rows in (65536, 10007):
                weight = torch.randn(4, 1, requires_grad=True)
                bias = torch.randn(1, requires_grad=True)
                result = linear(x, weight, bias, accurate=True, chunk_rows=chunk_rows)
                weight_grad, bias_grad = torch.autograd.grad(
                    result, (weight, bias), grad_outputs=torch.from_numpy(upstream))
                torch.testing.assert_close(weight_grad, torch.tensor(expected_weight).float(),
                                           rtol=3e-7, atol=1e-12)
                torch.testing.assert_close(bias_grad, torch.tensor(expected_bias).float(),
                                           rtol=3e-7, atol=1e-12)
                assert torch.isfinite(weight_grad).all() and torch.isfinite(bias_grad).all()
        """)

    def test_input_gradient_keeps_native_float32_matmul(self) -> None:
        self.run_torch("""
            x = torch.randn(19, 4, requires_grad=True)
            weight = torch.randn(4, 1, requires_grad=True)
            bias = torch.randn(1, requires_grad=True)
            upstream = torch.randn(19, 1)
            actual, = torch.autograd.grad(
                linear(x, weight, bias, accurate=True, chunk_rows=8), x,
                grad_outputs=upstream)
            assert torch.equal(actual, upstream @ weight.T)
        """)

    def test_native_and_accurate_sgd_steps_remain_finite(self) -> None:
        self.run_torch("""
            x = torch.randn(257, 3)
            target = x @ torch.tensor([[.3], [-.7], [.2]]) + .15
            outcomes = []
            for accurate in (False, True):
                weight = torch.nn.Parameter(torch.zeros(3, 1))
                bias = torch.nn.Parameter(torch.zeros(1))
                optimizer = torch.optim.SGD([weight, bias], lr=.05)
                initial = ((linear(x, weight, bias, accurate=accurate)-target)**2).mean().item()
                for _ in range(12):
                    optimizer.zero_grad(set_to_none=True)
                    prediction = linear(x, weight, bias, accurate=accurate, chunk_rows=64)
                    loss = ((prediction-target)**2).mean()
                    loss.backward()
                    assert torch.isfinite(weight.grad).all() and torch.isfinite(bias.grad).all()
                    optimizer.step()
                final = ((linear(x, weight, bias, accurate=accurate)-target)**2).mean().item()
                assert final < initial and torch.isfinite(weight).all()
                outcomes.append((weight.detach(), bias.detach(), final))
            for native, accurate in zip(outcomes[0], outcomes[1]):
                torch.testing.assert_close(native, accurate, rtol=2e-6, atol=1e-7)
        """)

    def test_accurate_chunks_must_be_positive(self) -> None:
        self.run_torch("""
            for chunk_rows in (0, -1):
                try:
                    linear(torch.ones(3, 2), torch.ones(2, 1), torch.zeros(1),
                           accurate=True, chunk_rows=chunk_rows)
                except ValueError as error:
                    assert "chunk_rows" in str(error)
                else:
                    raise AssertionError("An accurate backward requires positive chunk_rows")
        """)
