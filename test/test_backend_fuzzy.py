"""Fuzzy operators preserve numerical values and derivatives on both frameworks."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import unittest

PROGRAM = r"""
import importlib.util
import os
import warnings
import numpy as np
import ltn

backend = os.environ["LTN_BACKEND"]
assert ltn.get_backend() == backend
from ltn import fuzzy_ops as f

if backend == "tensorflow":
    import tensorflow as native
    tensor = lambda value: native.constant(value, dtype=native.float32)
    array = lambda value: value.numpy()
    def value_and_gradient(operator, values):
        x = native.Variable(values, dtype=native.float32)
        with native.GradientTape() as tape:
            result = operator(x)
            loss = native.reduce_sum(result)
        gradient = tape.gradient(loss, x)
        return array(result), np.zeros_like(values) if gradient is None else array(gradient)
else:
    import torch as native
    tensor = lambda value: native.tensor(value, dtype=native.float32)
    array = lambda value: value.detach().cpu().numpy()
    def value_and_gradient(operator, values):
        x = native.tensor(values, dtype=native.float32, requires_grad=True)
        result = operator(x)
        if result.requires_grad:
            result.sum().backward()
        return array(result), np.zeros_like(values) if x.grad is None else array(x.grad)

def numerical_gradient(operator, values):
    gradient = np.zeros_like(values, dtype=np.float64)
    for index in np.ndindex(values.shape):
        plus, minus = values.astype(float).copy(), values.astype(float).copy()
        plus[index] += 1e-5
        minus[index] -= 1e-5
        gradient[index] = (np.sum(operator(plus)) - np.sum(operator(minus))) / 2e-5
    return gradient

x_values = np.array([0.2, 0.65, 0.8], dtype=np.float32)
y_values = np.array([0.5, 0.15, 0.4], dtype=np.float32)
y = tensor(y_values)
binary_cases = [
    (f.And_Min(), lambda x: np.minimum(x, y_values)),
    (f.And_Prod(stable=False), lambda x: x * y_values),
    (f.And_Luk(), lambda x: np.maximum(x + y_values - 1, 0)),
    (f.Or_Max(), lambda x: np.maximum(x, y_values)),
    (f.Or_ProbSum(stable=False), lambda x: x + y_values - x * y_values),
    (f.Or_Luk(), lambda x: np.minimum(x + y_values, 1)),
    (f.Implies_KleeneDienes(), lambda x: np.maximum(1 - x, y_values)),
    (f.Implies_Godel(), lambda x: np.where(x <= y_values, 1, y_values)),
    (f.Implies_Reichenbach(stable=False), lambda x: 1 - x + x * y_values),
    (f.Implies_Goguen(stable=False), lambda x: np.where(x <= y_values, 1, y_values / x)),
    (f.Implies_Luk(), lambda x: np.minimum(1 - x + y_values, 1)),
]
for operator, reference in binary_cases:
    value, gradient = value_and_gradient(lambda x: operator(x, y), x_values)
    np.testing.assert_allclose(value, reference(x_values), atol=1e-6)
    np.testing.assert_allclose(gradient, numerical_gradient(reference, x_values), atol=2e-5)
np.testing.assert_allclose(array(f.Not_Std()(tensor(x_values))), 1 - x_values)
np.testing.assert_array_equal(array(f.Not_Godel()(tensor([0., .2, 1.]))), [1., 0., 0.])

# An empty second guard must never leak NaN gradients to any individual.
values = np.array([[0.2, 0.4, 0.8], [0.3, 0.6, 0.9]], dtype=np.float32)
mask = tensor([[1., 0., 1.], [0., 0., 0.]])
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    masked_cases = [
        (f.Aggreg_Min(), np.min),
        (f.Aggreg_Max(), np.max),
        (f.Aggreg_Mean(), np.mean),
        (f.Aggreg_pMean(p=2, stable=False), lambda x: np.mean(x ** 2) ** .5),
        (f.Aggreg_pMeanError(p=2, stable=False), lambda x: 1 - np.mean((1-x) ** 2) ** .5),
        (f.Aggreg_Prod(), np.prod),
        (f.Aggreg_LogProd(stable=False), lambda x: np.log(x).sum()),
    ]
for operator, reference in masked_cases:
    # Select the nonempty result for differentiation. Empty rows must still have zero gradients.
    value, gradient = value_and_gradient(lambda x: operator(x, axis=1, mask=mask)[:1], values)
    np.testing.assert_allclose(value, [reference(values[0, [0, 2]])], atol=1e-6)
    expected = numerical_gradient(lambda x: reference(x[0, [0, 2]]), values)
    np.testing.assert_allclose(gradient, expected, atol=2e-5)
    assert np.isfinite(gradient).all(), operator
    kept = operator(tensor(values), axis=1, keepdims=True, mask=mask)
    assert tuple(kept.shape) == (2, 1), tuple(kept.shape)

# A broadcast mask must count selected elements in every reduced dimension.
mask = tensor([[1.], [0.]])
actual = f.Aggreg_Mean()(tensor(values), axis=(0, 1), mask=mask)
np.testing.assert_allclose(array(actual), values[0].mean(), atol=1e-6)
actual = f.Aggreg_pMean(p=2)(tensor(values), axis=1, mask=tensor([[1., 0., 1.]]), p=1, stable=False)
np.testing.assert_allclose(array(actual), values[:, [0, 2]].mean(axis=1), atol=1e-6)

# Masking must happen before fractional powers too: masked boundaries have infinite derivatives.
for operator, values in (
    (f.Aggreg_pMean(p=.5, stable=False), np.array([[.2, 0.]], dtype=np.float32)),
    (f.Aggreg_pMeanError(p=.5, stable=False), np.array([[.2, 1.]], dtype=np.float32)),
):
    value, gradient = value_and_gradient(
        lambda x: operator(x, axis=1, mask=tensor([[1., 0.]])), values
    )
    np.testing.assert_allclose(value, [.2], atol=1e-6)
    np.testing.assert_allclose(gradient, [[1., 0.]], atol=1e-6)

# Utility equalities share the native wrappers and keep zero-distance gradients finite.
for equality in (ltn.utils.Pred_equal_smooth_exp, ltn.utils.Pred_equal_smooth_inv):
    point = ltn.Constant([0.2, 0.7], trainable=True)
    if backend == "tensorflow":
        with native.GradientTape() as tape:
            result = equality()([point, point]).tensor
        gradient = tape.gradient(result, point.tensor)
    else:
        result = equality()([point, point]).tensor
        gradient, = native.autograd.grad(result, point.tensor)
    np.testing.assert_allclose(array(result), 1., atol=1e-6)
    np.testing.assert_array_equal(array(gradient), [0., 0.])

if backend == "tensorflow":
    def trace_unknown_rank(model):
        # Trace on the very first call, without building the model on a sample batch.
        @native.function(input_signature=[native.TensorSpec(None, native.float32)] * 2)
        def compare(xs, ys):
            return model([xs, ys])
        return compare

# Each pair of matrices has one distance, including pairs with exactly equal entries.
matrices = np.arange(12, dtype=np.float32).reshape(3, 2, 2) / 8
targets = np.stack([matrices[0], matrices[1], np.ones((2, 2)), np.zeros((2, 2))])
right = ltn.Variable("right", targets)
# When the batch length equals the matrix row count, naive broadcasting mixes individuals.
matrix = ltn.Variable("matrix", np.zeros((1, 2, 2)))
vectors = ltn.Variable("vectors", [[0., 0.], [1., 1.]])
left = ltn.Variable("left", np.empty((2, 0)))
empty = ltn.Variable("empty", np.empty((3, 0)))
empty_matrices = ltn.Variable("empty_matrices", np.empty((3, 2, 0)))
for equality, similarity in (
    (ltn.utils.Pred_equal_smooth_exp, lambda d: np.exp(-2 * d)),
    (ltn.utils.Pred_equal_smooth_inv, lambda d: 1 / (1 + 2 * d)),
):
    predicate = equality(alpha=2)
    def compare(x):
        formula = predicate([ltn.core.Term(x, ["left"]), right])
        assert formula.free_vars == ["left", "right"]
        return formula.tensor
    def reference(x):
        return similarity(np.linalg.norm(x[:, None] - targets, axis=(-2, -1)))
    value, gradient = value_and_gradient(compare, matrices)
    np.testing.assert_allclose(value, reference(matrices), atol=1e-6)
    np.testing.assert_allclose(gradient, numerical_gradient(reference, matrices), atol=2e-5)

    expected = similarity(np.array([0., 2.]))
    np.testing.assert_allclose(array(predicate([matrix, vectors]).tensor), expected[None, :])
    np.testing.assert_allclose(array(predicate([vectors, matrix]).tensor), expected[:, None])

    # A missing feature must not turn unequal individuals into a perfect match.
    invalid = ltn.Constant([[np.nan, 1.], [2., 3.]], trainable=False)
    assert np.isnan(array(predicate([invalid, matrix]).tensor)).all()

    if backend == "tensorflow":
        compare_unknown_rank = trace_unknown_rank(equality(alpha=2).model)
        zeros = native.zeros((2, 2))
        np.testing.assert_allclose(compare_unknown_rank(zeros, native.ones_like(zeros)),
                                   similarity(np.full(2, np.sqrt(2.))), atol=1e-6)
        with np.testing.assert_raises_regex(
            native.errors.InvalidArgumentError, "empty and nonempty"
        ):
            compare_unknown_rank(native.zeros((2, 0)), native.ones((2, 1)))
        batch = native.zeros((2, 2, 2))
        for args in ((batch, vectors.tensor), (vectors.tensor, batch)):
            np.testing.assert_allclose(compare_unknown_rank(*args), expected, atol=1e-6)

if backend == "tensorflow":
    equal = ltn.utils.Pred_equal_smooth_exp()
    # Exercise broadcasting, flattening and restoring free axes with no known rank.
    @native.function(input_signature=[native.TensorSpec(None, native.float32)] * 2)
    def compare_domains(xs, ys):
        return equal([ltn.Variable("x", xs), ltn.Variable("y", ys)]).tensor

    xs = native.ones((2, 2, 2))
    with native.GradientTape() as tape:
        tape.watch(xs)
        actual = compare_domains(xs, native.zeros((3, 2)))
    np.testing.assert_allclose(actual, np.full((2, 3), np.exp(-2)), atol=1e-6)
    np.testing.assert_allclose(tape.gradient(actual, xs), np.full((2, 2, 2), -3*np.exp(-2)/2))
    np.testing.assert_allclose(compare_domains([0., 1.], [1.]), [[np.exp(-1)], [1.]])
    np.testing.assert_array_equal(compare_domains(left.tensor, empty.tensor), np.ones((2, 3)))

    @native.function(input_signature=[native.TensorSpec(None, native.float32)])
    def compare_constant(xs):
        return equal([ltn.Constant(xs, trainable=False), matrix]).tensor

    np.testing.assert_allclose(compare_constant(1.), [np.exp(-2)], atol=1e-6)

    @native.function(input_signature=[native.TensorSpec([None, None, None], native.float32)] * 2)
    def compare_dynamic(xs, ys):
        return equal([ltn.Variable("x", xs), ltn.Variable("y", ys)]).tensor

    for width in (2, 3, 0):
        actual = compare_dynamic(native.zeros((2, 2, width)), native.ones((3, 2, width)))
        np.testing.assert_allclose(actual, np.full((2, 3), np.exp(-np.sqrt(2 * width))), atol=1e-6)

    @native.function
    def compare_variable(xs):
        return equal([ltn.Variable("x", xs), matrix]).tensor

    xs = native.Variable(native.ones((2, 2, 2)))
    with native.GradientTape() as tape:
        actual = compare_variable(xs)
    np.testing.assert_allclose(actual, np.full((2, 1), np.exp(-2)), atol=1e-6)
    np.testing.assert_allclose(tape.gradient(actual, xs), np.full((2, 2, 2), -np.exp(-2)/2))
else:
    class CompareDomains(native.nn.Module):
        def __init__(self):
            super().__init__()
            self.equal = ltn.utils.Pred_equal_smooth_exp()
            self.features = ltn.Function.Lambda(lambda t: t)

        def forward(self, xs, ys):
            left = self.features(ltn.Variable("x", xs))
            return self.equal([left, ltn.Variable("y", ys)]).tensor

    # Both domains and the feature width must remain symbolic after export.
    rows, cols, width = (native.export.Dim(name) for name in ("rows", "cols", "width"))
    for strict_export in (False, True):
        compare = native.export.export(
            CompareDomains(), (native.zeros(3, 2, 4), native.ones(5, 2, 4)),
            dynamic_shapes=({0: rows, 2: width}, {0: cols, 2: width}), strict=strict_export,
        ).module()
        actual = compare(native.zeros(4, 2, 3), native.ones(2, 2, 3))
        np.testing.assert_allclose(array(actual), np.full((4, 2), np.exp(-np.sqrt(6))), atol=1e-6)

if importlib.util.find_spec("lark"):
    from ltn.parser import Grounding, tptp
    # The parser uses squared distances, so opposite matrices have truth exp(-4).
    rule = "! [X,Y] : (X = Y)"
    grounding = Grounding(tptp.parse(f"fof(t,axiom,{rule})."))
    if backend == "tensorflow":
        compare_tptp = trace_unknown_rank(grounding.predicates["="].model)
        actual = compare_tptp(native.zeros((2, 2, 2)), native.ones((2, 2)))
        np.testing.assert_allclose(actual, np.full(2, np.exp(-4)), atol=1e-6)
    data = [ltn.Constant(m, False) for m in (np.zeros((2, 2)), np.ones((2, 2)))]
    # Default forall is the stable p-mean error with p=2, with two matches and two mismatches.
    errors = 1 - (1 - f.eps) * np.array([1., np.exp(-4)])
    result = grounding.evaluate(rule, individuals=data)
    np.testing.assert_allclose(array(result.tensor), 1 - np.sqrt(np.mean(errors**2)), atol=1e-6)
    grounding.quantifiers["!"] = ltn.Wrapper_Quantifier(f.Aggreg_Mean(), "forall")
    result = grounding.evaluate(rule, individuals=data)
    np.testing.assert_allclose(array(result.tensor), (1 + np.exp(-4)) / 2)

strict = ltn.utils.Pred_equal_strict()
np.testing.assert_array_equal(array(strict([matrix, vectors]).tensor), [[1., 0.]])
np.testing.assert_array_equal(array(strict([vectors, matrix]).tensor), [[1.], [0.]])
near = ltn.Constant([0., 1e-8], trainable=False)
np.testing.assert_array_equal(array(strict([matrix, near]).tensor), [0.])
if backend == "tensorflow":
    compare_strict = trace_unknown_rank(ltn.utils.Pred_equal_strict().model)
    batch = native.zeros((2, 2, 2))
    for args in ((batch, vectors.tensor), (vectors.tensor, batch)):
        np.testing.assert_array_equal(compare_strict(*args), [1., 0.])

for predicate in (strict, ltn.utils.Pred_equal_smooth_exp(), ltn.utils.Pred_equal_smooth_inv()):
    # Empty features agree with one another, but must not erase a nonempty feature.
    np.testing.assert_array_equal(array(predicate([left, empty]).tensor), np.ones((2, 3)))
    np.testing.assert_array_equal(array(predicate([empty_matrices, left]).tensor), np.ones((3, 2)))
    for value in (1., np.nan):
        single = ltn.Constant(value, trainable=False)
        for args in ([left, single], [single, left]):
            with np.testing.assert_raises_regex(ValueError, "empty and nonempty"):
                predicate(args)

a = ltn.Variable("a", [[1., 2.], [3., 4.]])
b = ltn.Variable("b", [[1., 2.], [5., 6.]])
np.testing.assert_array_equal(array(strict([a, b]).tensor), [[1., 0.], [0., 0.]])
add = ltn.utils.Func_add()
np.testing.assert_allclose(array(add([a, b]).tensor),
                           [[[2., 4.], [6., 8.]], [[4., 6.], [8., 10.]]])

# Two vectors and two matrix rows can silently broadcast across individuals.
m = ltn.Variable("m", [[[10., 20.], [30., 40.]]])
expected = np.array([[[11., 22.], [31., 42.]], [[13., 24.], [33., 44.]]])
np.testing.assert_array_equal(array(add([m, a]).tensor), expected[None, :])
np.testing.assert_array_equal(array(add([a, m]).tensor), expected[:, None])
_, gradient = value_and_gradient(
    lambda x: add([m, ltn.core.Term(x, ["a"])]).tensor[0, 0], array(a.tensor)
)
np.testing.assert_array_equal(gradient, [[2., 2.], [0., 0.]])

# The number of vectors need not match the number of matrix rows.
three = ltn.Variable("three", [[1., 2.], [3., 4.], [5., 6.]])
sums = array(m.tensor)[:, None] + array(three.tensor)[None, :, None, :]
np.testing.assert_array_equal(array(add([m, three]).tensor), sums)
np.testing.assert_array_equal(array(add([three, m]).tensor), sums.swapaxes(0, 1))

# Broadcasting width one to width zero would silently discard the values.
singletons = ltn.Variable("singletons", [[1.], [2.]])
for args in ([left, singletons], [singletons, left]):
    with np.testing.assert_raises_regex(ValueError, "empty and nonempty"):
        add(args)
assert tuple(add([left, empty]).tensor.shape) == (2, 3, 0)
assert tuple(add([empty_matrices, left]).tensor.shape) == (3, 2, 2, 0)

if backend == "tensorflow":
    @native.function(input_signature=[native.TensorSpec(None, native.float32)] * 2)
    def add_domains(xs, ys):
        return add([ltn.Variable("x", xs), ltn.Variable("y", ys)]).tensor

    np.testing.assert_array_equal(add_domains(m.tensor, three.tensor), sums)
    assert tuple(add_domains(left.tensor, empty.tensor).shape) == (2, 3, 0)
    with np.testing.assert_raises_regex(native.errors.InvalidArgumentError, "empty and nonempty"):
        add_domains(left.tensor, singletons.tensor)

print("fuzzy operators, masked derivatives and utility equalities passed:", backend)
"""


class TestBackendFuzzy(unittest.TestCase):
    def run_backend(self, backend: str) -> None:
        if importlib.util.find_spec(backend) is None:
            self.skipTest(f"{backend} is not installed")
        environment = dict(os.environ, LTN_BACKEND=backend, TF_CPP_MIN_LOG_LEVEL="3")
        result = subprocess.run(
            [sys.executable, "-c", PROGRAM],
            cwd=pathlib.Path(__file__).parents[1],
            env=environment,
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_tensorflow_values_gradients_and_masks(self) -> None:
        self.run_backend("tensorflow")

    def test_torch_values_gradients_and_masks(self) -> None:
        self.run_backend("torch")
