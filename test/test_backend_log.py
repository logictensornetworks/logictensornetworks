"""log-LTN (`ltn.log`) gives the same truth values and gradients on both backends."""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import unittest

import numpy as np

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
