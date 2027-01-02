"""Predicate.Sigmoid/Softmax on a logits term behave the same on both backends."""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import unittest
from collections import UserDict, UserList, deque

import numpy as np

import ltn

WEIGHTS = [[0.5, -1.0, 2.0, 0.1], [1.5, 0.3, -0.7, -2.0]]
SAMPLES = [[0.1, 0.2], [0.3, 0.7], [-1.0, 2.0], [0.4, -0.5]]
LABELS = [3, 0, 2, 2]

PROGRAM = r"""
import contextlib
import json
import sys

import numpy as np

import ltn
from ltn import log

weights, samples, labels = json.loads(sys.argv[1])
if ltn.get_backend() == "tensorflow":
    import tensorflow as tf

    class Linear(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.w = tf.Variable(weights)
            self.rows = 0

        def call(self, x):
            self.rows += int(x.shape[0])
            return tf.matmul(x, self.w)

    model = Linear()
    tape = tf.GradientTape()
    array = lambda t: t.numpy().tolist()
    gradient = lambda loss: tape.gradient(loss, model.w)
    index_error = tf.errors.InvalidArgumentError
else:
    import torch

    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(weights))
            self.rows = 0

        def forward(self, x):
            self.rows += int(x.shape[0])
            return x @ self.w

    model = Linear()
    tape = None
    array = lambda t: t.detach().numpy().tolist()
    gradient = lambda loss: torch.autograd.grad(loss, model.w)[0]
    index_error = IndexError

logits = ltn.Function(model)
Softmax, Sigmoid = log.Predicate.Softmax(), log.Predicate.Sigmoid()
x = ltn.Variable("x", samples)
l = ltn.Variable("l", [0, 1, 2, 3])
y = ltn.Variable("y", labels)
ltn.diag(x, y)
results = {}
with tape or contextlib.nullcontext():
    scores = logits(x)
    results["rows"] = model.rows
    results["cartesian"] = array(Softmax([scores, l]).tensor)
    results["constant"] = array(Softmax([scores, ltn.Constant(2, trainable=False)]).tensor)
    paired = Softmax([scores, y])
    results["paired_vars"] = paired.free_vars
    results["paired"] = array(paired.tensor)
    results["sigmoid"] = array(Sigmoid([scores, l]).tensor)
    results["log"] = array(Softmax.log([scores, l]).tensor)
    results["nlog"] = array(Softmax.nlog([scores, l]).tensor)
    results["nlog_sigmoid"] = array(Sigmoid.nlog([scores, l]).tensor)
    log_label = ltn.ops.reduce_sum(Softmax.log([scores, y]).tensor)
    nlog_all = ltn.ops.reduce_sum(Softmax.nlog([scores, l]).tensor)
    loss = -(log_label + nlog_all)
results["gradient"] = array(gradient(loss))
results["rows_after"] = model.rows

one_logit = ltn.Function.Lambda(lambda t: t[:, :1])(scores)
results["single"] = array(Sigmoid(one_logit).tensor)
extreme = ltn.Variable("e", [[0.0, 0.0, 1000.0]])
results["extreme_nlog"] = array(Softmax.nlog([extreme, ltn.Variable("k", [0, 1, 2])]).tensor)
empty = logits(ltn.Variable("z", np.zeros((0, 2))))
results["empty"] = list(Softmax([empty, l]).tensor.shape)
for name, bad in [("fraction", [0.5]), ("negative", [-1]), ("too_large", [4])]:
    try:
        Softmax([scores, ltn.Variable("b", bad)])
    except index_error:
        results[name] = "raised"
results["no_parameters"] = Softmax.trainable_variables == []

index = ltn.Constant(0, trainable=False)

# A float64 fraction can round to an integer if validation first casts it to float32.
if ltn.get_backend() == "tensorflow":
    near_one = tf.constant([.9999999999], dtype=tf.float64)
    half = tf.constant([-10.], dtype=tf.float16)
    with tf.GradientTape() as tape:
        tape.watch(half)
        negated = Sigmoid.nlog(ltn.core.Term(half, ["x"])).tensor
    grad = tape.gradient(negated, half)
else:
    near_one = torch.tensor([.9999999999], dtype=torch.float64)
    half = torch.tensor([-10.], dtype=torch.float16, requires_grad=True)
    negated = Sigmoid.nlog(ltn.core.Term(half, ["x"])).tensor
    grad, = torch.autograd.grad(negated.sum(), half)
with np.testing.assert_raises(index_error):
    Softmax([scores, ltn.core.Term(near_one, [])])
np.testing.assert_allclose(array(negated), [-np.logaddexp(0., -10.)], rtol=1e-3)
np.testing.assert_allclose(array(grad), [-1 / (1 + np.exp(10.))], rtol=1e-3)

def check_dominant_logits(nlog_gradient):
    # For a near-certain winner, the alternatives split the gradient in proportion
    # to their exponentials, even if subtracting the winner would erase their gap.
    q = 1 / (1 + np.exp(-1.))
    for dtype, top, tol in [(np.float16, 4096., 1e-3), (np.float32, 1e8, 1e-6)]:
        logits = np.array([[top, 0., -1.], [top, 0., 0.]], dtype=dtype)
        value, grad = nlog_gradient(logits)
        np.testing.assert_allclose(value, [-top, -top], rtol=tol)
        np.testing.assert_allclose(grad, [[-1., q, 1 - q], [-1., .5, .5]], atol=tol)

    # A common offset must preserve the contribution of both alternatives.
    logits = np.array([[8., 0., 0.], [1e8, 1e8 - 8., 1e8 - 8.]], dtype=np.float32)
    value, grad = nlog_gradient(logits)
    p = 1 / (1 + 2 * np.exp(-8.))
    np.testing.assert_allclose(value, [-np.logaddexp(0., 8. - np.log(2.))] * 2, atol=1e-6)
    np.testing.assert_allclose(grad, [[-p, p / 2, p / 2]] * 2, atol=1e-6)

    # The sum of 65,536 equal alternatives would overflow float16.
    count = 65536
    logits = np.zeros((1, count + 1), dtype=np.float16)
    logits[0, 0] = 20.
    value, grad = nlog_gradient(logits)
    p = 1 / (1 + count * np.exp(-20.))
    np.testing.assert_allclose(value, [-np.logaddexp(0., 20. - np.log(count))], rtol=1e-3)
    np.testing.assert_allclose(grad[:, 0], [-p], rtol=1e-3)

    # With one unmasked class both the winner and a masked label have zero gradient.
    value, grad = nlog_gradient(np.array([[2., -np.inf], [-np.inf, 2.]], dtype=np.float32))
    np.testing.assert_array_equal(value, [-np.inf, 0.])
    np.testing.assert_array_equal(grad, np.zeros((2, 2)))

    value, grad = nlog_gradient(np.array([[2.]], dtype=np.float32))
    np.testing.assert_array_equal(value, [-np.inf])
    np.testing.assert_array_equal(grad, [[0.]])

if ltn.get_backend() == "tensorflow":
    @tf.function
    def nlog_gradient(values):
        with tf.GradientTape() as tape:
            tape.watch(values)
            term = ltn.core.Term(values, ["x"])
            result = Softmax.nlog([term, index], training=False).tensor
        return result, tape.gradient(result, values)

    for dtype, tol in [(tf.float16, 1e-3), (tf.float32, 1e-6), (tf.float64, 1e-12)]:
        value, grad = nlog_gradient(tf.constant([[2., -1.]], dtype))
        assert value.dtype == grad.dtype == dtype
        np.testing.assert_allclose(value, [-np.logaddexp(0., 3.)], rtol=tol)
        p = 1 / (1 + np.exp(-3.))
        np.testing.assert_allclose(grad, [[-p, p]], rtol=tol)
    check_dominant_logits(nlog_gradient)
    value, grad = nlog_gradient(tf.constant([[0., 0.], [1e8, 1e8]]))
    np.testing.assert_allclose(value, [-np.log(2.)] * 2, atol=1e-6)
    np.testing.assert_allclose(grad, [[-.5, .5]] * 2, atol=1e-6)
else:
    def nlog_gradient(logits):
        values = torch.tensor(logits, device=device, requires_grad=True)
        term = ltn.core.Term(values, ["x"])
        result = Softmax.nlog([term, index], training=False).tensor
        grad, = torch.autograd.grad(result.sum(), values)
        return result.detach().cpu(), grad.cpu()

    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    for device in devices:
        values = torch.tensor([[0., 0.], [1e8, 1e8]], device=device, requires_grad=True)
        term = ltn.core.Term(values, ["x"])
        for call, expected in [(Softmax, .5), (Softmax.log, -np.log(2.)),
                               (Softmax.nlog, -np.log(2.))]:
            value = call([term, index], training=False).tensor
            assert value.device == values.device
            np.testing.assert_allclose(value.detach().cpu(), [expected] * 2, atol=1e-6)
        grad, = torch.autograd.grad(value.sum(), values)
        np.testing.assert_allclose(grad.cpu(), [[-.5, .5]] * 2, atol=1e-6)

        check_dominant_logits(nlog_gradient)
print(json.dumps(results))
"""


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class TestLogitsCallArguments(unittest.TestCase):
    def test_weightless_predicates_reject_misplaced_expressions(self) -> None:
        scores = ltn.Variable("x", [[2.0], [-1.0]])
        index = ltn.Variable("i", [0, 0, 0])
        formula = ltn.Predicate.Sigmoid()(scores)
        for predicate in (ltn.log.Predicate.Sigmoid(), ltn.log.Predicate.Softmax()):
            for call in (predicate, predicate.log, predicate.nlog):
                for extra in (
                    index,
                    [index],
                    (index,),
                    formula,
                    {"labels": [index]},
                    {index},
                    frozenset([index]),
                    deque([index]),
                    UserList([index]),
                    UserDict({"labels": deque([index])}),
                    {index: 0},
                ):
                    with self.subTest(call=call, extra=type(extra)):
                        with self.assertRaisesRegex(TypeError, "class_index"):
                            call(scores, extra)
                        with self.assertRaisesRegex(TypeError, "class_index"):
                            call(scores, class_index=extra)
                self.assertEqual(call([scores, index], training=True).free_vars, ["x", "i"])

    def test_check_term_types_and_label_precision_in_all_modes(self) -> None:
        scores = ltn.Variable("x", [[2.0, -1.0]])
        for predicate in (ltn.log.Predicate.Sigmoid(), ltn.log.Predicate.Softmax()):
            for call in (predicate, predicate.log, predicate.nlog):
                with self.assertRaisesRegex(TypeError, "Term"):
                    call([scores.tensor, ltn.Constant(1, False)])
                with self.assertRaisesRegex(TypeError, "Term"):
                    call([scores, ltn.ops.constant(0)])
                for bad in (False, np.bool_(True), 1.0000000001):
                    with self.assertRaisesRegex(ValueError, "Class indices"):
                        call([scores, ltn.Constant(bad, False)])
        for bad in (True, 1 + 999j):
            with self.assertRaisesRegex(ValueError, "Class indices"):
                ltn.ops.select_classes(scores.tensor, [bad], batch_dims=1)

    def test_ordinary_model_containers_are_not_consumed(self) -> None:
        scores = ltn.Variable("x", [[2.0], [-1.0]])
        predicate = ltn.Predicate.Sigmoid()
        recursive = []
        recursive.append(recursive)
        stream = iter([1, 2])
        result = predicate(scores, recursive, stream, options=UserDict({"flags": {1, 2}}))
        np.testing.assert_allclose(result.tensor, predicate(scores).tensor)
        self.assertEqual(next(stream), 1)
        recursive.append(scores)
        with self.assertRaisesRegex(TypeError, "class_index"):
            predicate(scores, recursive)

    def test_weightless_predicates_ignore_model_arguments(self) -> None:
        scores = ltn.Variable("x", [[2.0, -1.0], [-1.0, 0.0]])
        inputs = [scores, ltn.Constant(0, trainable=False)]
        for predicate in (ltn.log.Predicate.Sigmoid(), ltn.log.Predicate.Softmax()):
            for call in (predicate, predicate.log, predicate.nlog):
                with self.subTest(call=call):
                    result = call(inputs, 2.0, training=True, offset=0.5)
                    self.assertEqual(result.free_vars, ["x"])
                    np.testing.assert_allclose(result.tensor, call(inputs).tensor)

    @unittest.skipUnless(importlib.util.find_spec("lark"), "lark is not installed")
    def test_weightless_predicate_in_grounding(self) -> None:
        from ltn.parser import Grounding, fol

        rule = "forall x: Sample. positive(x)"
        samples = [ltn.Constant([v], trainable=False) for v in (2.0, -1.0)]
        grounding = Grounding(fol.parse(rule), domains={"Sample": samples})
        positive = ltn.Predicate.Sigmoid()
        grounding.predicates["positive"] = positive

        x = ltn.Variable("x", [[2.0], [-1.0]])
        expected = grounding.quantifiers["!"](x, positive(x))
        sat = float(grounding.aggregator([expected]).tensor)
        truth = float(expected.tensor)
        self.assertAlmostEqual(float(grounding.sat()), sat, places=6)
        self.assertAlmostEqual(float(grounding.evaluate(rule).tensor), truth, places=6)
        self.assertAlmostEqual(grounding.train(1), sat, places=6)
        np.testing.assert_allclose(grounding.refute(rule, steps=1), (sat, truth), atol=1e-6)


class TestLogitsPredicatesOnBothBackends(unittest.TestCase):
    def run_backend(self, backend: str) -> dict:
        result = subprocess.run(
            [sys.executable, "-c", PROGRAM, json.dumps([WEIGHTS, SAMPLES, LABELS])],
            cwd=pathlib.Path(__file__).parents[1],
            env={**os.environ, "LTN_BACKEND": backend, "TF_CPP_MIN_LOG_LEVEL": "3"},
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return json.loads(result.stdout.strip().splitlines()[-1])

    def check(self, results: dict) -> None:
        z = np.array(SAMPLES) @ np.array(WEIGHTS)
        probs = softmax(z)
        rows = np.arange(len(SAMPLES))
        self.assertEqual(results["rows"], len(SAMPLES))  # once per individual, not per class
        self.assertEqual(results["rows_after"], len(SAMPLES))
        np.testing.assert_allclose(results["cartesian"], probs, atol=1e-6)
        np.testing.assert_allclose(results["constant"], probs[:, 2], atol=1e-6)
        self.assertEqual(len(results["paired_vars"]), 1)
        np.testing.assert_allclose(results["paired"], probs[rows, LABELS], atol=1e-6)
        np.testing.assert_allclose(results["sigmoid"], 1 / (1 + np.exp(-z)), atol=1e-6)
        np.testing.assert_allclose(results["log"], np.log(probs), atol=1e-5)
        np.testing.assert_allclose(results["nlog"], np.log1p(-probs), atol=1e-5)
        np.testing.assert_allclose(results["nlog_sigmoid"], -np.logaddexp(0, z), atol=1e-5)
        np.testing.assert_allclose(results["single"], 1 / (1 + np.exp(-z[:, 0])), atol=1e-6)
        np.testing.assert_allclose(
            results["extreme_nlog"], [[0.0, 0.0, np.log(2.0) - 1000.0]], atol=1e-3
        )
        # d/dW of -(sum log p_label + sum log(1 - p)), with p = softmax(x W)
        one_hot = np.eye(4)[LABELS]
        weight_on_p = 1 / (1 - probs)  # d(-log(1 - p_i))/dp_i
        d_nlog = probs * (weight_on_p - (probs * weight_on_p).sum(axis=1, keepdims=True))
        d_z = (probs - one_hot) + d_nlog
        np.testing.assert_allclose(
            results["gradient"], np.array(SAMPLES).T @ d_z, rtol=1e-4, atol=1e-5
        )
        for name in ["fraction", "negative", "too_large"]:
            self.assertEqual(results.get(name), "raised", name)
        self.assertTrue(results["no_parameters"])
        self.assertEqual(results["empty"], [0, 4])

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is not installed")
    def test_tensorflow(self) -> None:
        self.check(self.run_backend("tensorflow"))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_torch(self) -> None:
        self.check(self.run_backend("torch"))
