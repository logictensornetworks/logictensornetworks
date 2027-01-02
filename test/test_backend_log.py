"""log-LTN (`ltn.log`) gives the same truth values and gradients on both backends."""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import unittest
from decimal import Decimal

import numpy as np

from ltn import get_backend, ops
from ltn.log.fuzzy_ops import Aggreg_LogMeanExp, Or_LogMeanExp

LOGITS_WEIGHTS = [[0.5, -1.0, 2.0], [1.5, 0.3, -0.7]]
INDIVIDUALS = [[0.1, 0.2], [0.3, 0.7], [-1.0, 2.0]]

PROGRAM = r"""
import json
import sys

import ltn
from ltn.log import fuzzy_ops

weights, individuals = json.loads(sys.argv[1])
if ltn.get_backend() == "tensorflow":
    import tensorflow as tf

    w = tf.Variable(weights)
    model = lambda x: tf.matmul(x, w)
else:
    import torch

    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(weights))

        def forward(self, x):
            return x @ self.w

    model = Linear()
    w = model.w

x = ltn.Variable("x", individuals)
c = ltn.Variable("c", [0, 1, 2])
Forall = ltn.log.Wrapper_Quantifier(fuzzy_ops.Aggreg_Mean(), "forall")
Sum = ltn.log.Wrapper_Quantifier(fuzzy_ops.Aggreg_Sum(), "forall")
Exists = ltn.log.Wrapper_Quantifier(fuzzy_ops.Aggreg_LogMeanExp(alpha=2.0), "exists")
SmoothForall = ltn.log.Wrapper_Quantifier(fuzzy_ops.Aggreg_LogMeanExp(), "forall")
And = ltn.log.Wrapper_Connective(fuzzy_ops.And_Sum())
positive = ltn.Predicate.Lambda(lambda v: v[:, 0] > 0)(x)


def formulas(P):
    return {
        "exists": Forall(x, Exists(c, P.log([x, c]))),
        "not": Sum([x, c], P.nlog([x, c])),
        # a custom aggregator with a mask that covers every quantified variable
        "masked": SmoothForall(x, P.log([x, ltn.Constant(1, trainable=False)]), mask=positive),
    }


def value_and_gradient(formula):
    if ltn.get_backend() == "tensorflow":
        with tf.GradientTape() as tape:
            value = formula().tensor
        return float(value), tape.gradient(value, w).numpy().tolist()
    value = formula().tensor
    return float(value), torch.autograd.grad(value, w)[0].numpy().tolist()


results = {}
for activation in ("sigmoid", "softmax"):
    P = ltn.log.Predicate.FromLogits(model, activation)
    for name in ("exists", "not", "masked"):
        results[f"{activation} {name}"] = value_and_gradient(lambda: formulas(P)[name])
print(json.dumps(results))
"""


def _log_mean_exp(xs, axis):
    top = xs.max(axis=axis, keepdims=True)
    return (np.log(np.mean(np.exp(xs - top), axis=axis, keepdims=True)) + top).squeeze(axis)


def _reference_values() -> dict[str, float]:
    logits = np.array(INDIVIDUALS) @ np.array(LOGITS_WEIGHTS)
    positive = np.array(INDIVIDUALS)[:, 0] > 0
    values = {}
    for activation in ("sigmoid", "softmax"):
        if activation == "sigmoid":
            truth = 1 / (1 + np.exp(-logits))
        else:
            truth = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        values[f"{activation} exists"] = np.mean(_log_mean_exp(2.0 * np.log(truth), axis=1) / 2.0)
        values[f"{activation} not"] = np.sum(np.log(1 - truth))
        values[f"{activation} masked"] = _log_mean_exp(np.log(truth[positive, 1]), axis=0)
    return values


class TestLogMeanExpAlpha(unittest.TestCase):
    def setUp(self) -> None:
        pair = (ops.constant(-0.2), ops.constant(-0.8))
        self.cases = ((Or_LogMeanExp, pair), (Aggreg_LogMeanExp, (ops.stack(pair),)))

    def test_invalid_alpha(self) -> None:
        invalid = (
            0,
            True,
            False,
            np.bool_(True),
            np.array(0.0),
            Decimal(0),
            np.inf,
            -np.inf,
            np.nan,
            1j,
            ops.constant(True),
            ops.constant([]),
            ops.constant([1.0]),
            ops.constant([1.0, 2.0]),
            ops.constant(0.0),
            ops.constant(np.inf),
            ops.constant(np.nan),
        )
        for operator, inputs in self.cases:
            for alpha in invalid:
                with self.subTest(operator=operator.__name__, alpha=alpha):
                    with self.assertRaisesRegex(ValueError, "alpha"):
                        operator(alpha=alpha)
                    with self.assertRaisesRegex(ValueError, "alpha"):
                        operator()(*inputs, alpha=alpha)

    def test_alpha_must_be_representable_in_the_input_dtype(self) -> None:
        for operator, inputs in self.cases:
            for alpha in (1e-50, 1e100):
                with self.assertRaisesRegex(ValueError, "alpha"):
                    operator(alpha)(*inputs)

    def test_positive_and_negative_alpha(self) -> None:
        for operator, inputs in self.cases:
            for alpha in (0.5, -2):
                expected = (np.logaddexp(-0.2 * alpha, -0.8 * alpha) - np.log(2)) / alpha
                for value in (alpha, Decimal(alpha), np.array(alpha), ops.constant(alpha)):
                    result = operator(alpha=value)(*inputs)
                    self.assertAlmostEqual(float(result), expected, places=6)

    def test_small_scale_on_python_and_numpy_inputs(self) -> None:
        for xs in ([-0.2, -0.8], np.array([-0.2, -0.8], dtype=np.float32)):
            for alpha in (1e-10, ops.constant(1e-10)):
                self.assertAlmostEqual(float(Aggreg_LogMeanExp(alpha)(xs)), -0.5, places=6)
                self.assertAlmostEqual(float(Or_LogMeanExp(alpha)(*xs)), -0.5, places=6)

    def test_log_operators_reject_other_backend(self) -> None:
        from ltn.log.fuzzy_ops import And_Sum, Not_Std

        other = "torch" if get_backend() == "tensorflow" else "tensorflow"
        if importlib.util.find_spec(other) is None:
            self.skipTest("Both tensor frameworks are needed for mismatch checks")
        if other == "torch":
            import torch

            value = torch.tensor(-0.2)
        else:
            import tensorflow as tf

            value = tf.constant(-0.2)
        for op, args in (
            (And_Sum(), (value, value)),
            (Not_Std(), (value,)),
            (Aggreg_LogMeanExp(), (value,)),
        ):
            with self.assertRaises(TypeError):
                op(*args)

    def test_false_truths_have_finite_gradients(self) -> None:
        for power, values in ((-1.0, [-0.2, -np.inf]), (1.0, [-np.inf, -np.inf])):
            xs = ops.variable(values)
            alpha = ops.variable(power)
            if get_backend() == "tensorflow":
                import tensorflow as tf

                with tf.GradientTape() as tape:
                    result = Aggreg_LogMeanExp(alpha)(xs)
                gradients = tape.gradient(result, [xs, alpha])
            else:
                import torch

                result = Aggreg_LogMeanExp(alpha)(xs)
                gradients = torch.autograd.grad(result, [xs, alpha])
            self.assertEqual(float(ops.to_numpy(result)), -np.inf)
            for gradient in gradients:
                np.testing.assert_array_equal(ops.to_numpy(gradient), 0.0)

    def test_gradient_reaches_alpha(self) -> None:
        for operator, inputs in self.cases:
            alpha = ops.variable(1.0)
            op = operator(alpha)
            if get_backend() == "tensorflow":
                import tensorflow as tf

                with tf.GradientTape() as tape:
                    value = op(*inputs)
                gradient = tape.gradient(value, alpha)
            else:
                import torch

                (gradient,) = torch.autograd.grad(op(*inputs), alpha)
            self.assertTrue(np.isfinite(float(gradient)))
            self.assertGreater(float(gradient), 0.0)

    @unittest.skipUnless(get_backend() == "tensorflow", "TensorFlow graph mode")
    def test_graph_checks_alpha_at_each_call(self) -> None:
        import tensorflow as tf

        for operator, inputs in self.cases:

            @tf.function(input_signature=[tf.TensorSpec(None, tf.float32)])
            def evaluate(alpha: tf.Tensor) -> tf.Tensor:
                return operator()(*inputs, alpha=alpha)

            self.assertAlmostEqual(float(evaluate(tf.constant(1.0))), -0.45565923, places=6)
            for alpha in (0.0, np.inf, np.nan, [1.0], [1.0, 2.0]):
                with self.assertRaisesRegex(tf.errors.InvalidArgumentError, "alpha"):
                    evaluate(tf.constant(alpha))


class TestBackendLog(unittest.TestCase):
    def run_backend(self, backend: str) -> dict[str, list]:
        if importlib.util.find_spec(backend) is None:
            self.skipTest(f"{backend} is not installed")
        result = subprocess.run(
            [sys.executable, "-c", PROGRAM, json.dumps([LOGITS_WEIGHTS, INDIVIDUALS])],
            cwd=pathlib.Path(__file__).parents[1],
            env=dict(os.environ, LTN_BACKEND=backend, TF_CPP_MIN_LOG_LEVEL="3"),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return json.loads(result.stdout.splitlines()[-1])

    def check_values(self, backend: str) -> None:
        results = self.run_backend(backend)
        for name, expected in _reference_values().items():
            with self.subTest(formula=name):
                np.testing.assert_allclose(results[name][0], expected, rtol=1e-5)

    def test_tensorflow_values(self) -> None:
        self.check_values("tensorflow")

    def test_torch_values(self) -> None:
        self.check_values("torch")

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("tensorflow"),
        "Both tensor frameworks are needed to compare gradients",
    )
    def test_gradients_match_across_backends(self) -> None:
        tensorflow, torch = self.run_backend("tensorflow"), self.run_backend("torch")
        for name in tensorflow:
            with self.subTest(formula=name):
                np.testing.assert_allclose(tensorflow[name][1], torch[name][1], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
