"""Fuzzy operators preserve numerical values and derivatives on both frameworks."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import unittest

PROGRAM = r"""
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
    def value_and_gradient(operator, values, dtype=native.float32):
        x = native.Variable(values, dtype=dtype)
        with native.GradientTape() as tape:
            result = operator(x)
            loss = native.reduce_sum(result)
        gradient = tape.gradient(loss, x)
        return array(result), np.zeros_like(values) if gradient is None else array(gradient)
else:
    import torch as native
    tensor = lambda value: native.tensor(value, dtype=native.float32)
    array = lambda value: value.detach().cpu().numpy()
    def value_and_gradient(operator, values, dtype=native.float32):
        x = native.tensor(values, dtype=dtype, requires_grad=True)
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

# Neither the sum nor the number of selected entries must overflow float16.
size = 65536
for operator, truth in (
    (f.Aggreg_Mean(), 1.),
    (f.Aggreg_pMean(stable=False), .5),
    (f.Aggreg_pMeanError(stable=False), .5),
):
    values = np.full((2, size), truth, dtype=np.float16)
    value, gradient = value_and_gradient(
        lambda x: operator(x, axis=1, keepdims=True, mask=mask)[:1], values, native.float16
    )
    assert value.dtype == gradient.dtype == np.float16
    np.testing.assert_array_equal(value, [[truth]])
    np.testing.assert_array_equal(gradient[0], 1. / size)
    np.testing.assert_array_equal(gradient[1], 0.)

# Unmasked means also need a representable divisor, including in log space.
from ltn.log import fuzzy_ops as log_ops
for operator, sign in ((f.Aggreg_Mean(), 1), (log_ops.Aggreg_Mean(), -1)):
    values = np.repeat(np.array([[.5], [1.]], dtype=np.float16), size, axis=1) * sign
    value, gradient = value_and_gradient(
        lambda x: operator(x, axis=1, keepdims=True), values, native.float16
    )
    assert value.dtype == gradient.dtype == np.float16
    np.testing.assert_array_equal(value, values[:, :1])
    np.testing.assert_array_equal(gradient, 1. / size)

for operator in (f.Aggreg_pMean(), f.Aggreg_pMeanError()):
    actual = operator(np.array([.5, .5], dtype=np.float16))
    assert actual.dtype == native.float16
    np.testing.assert_allclose(array(actual), .5, atol=2e-4)

# Convert the gradient to float32 for NumPy, which lacks native bfloat16.
for guard in (None, tensor([1., 1., 0.])):
    x = ltn.ops.variable([1., 1., 1.], dtype=native.bfloat16)
    if backend == "tensorflow":
        with native.GradientTape() as tape:
            result = f.Aggreg_pMeanError()(x, mask=guard)
        grad = tape.gradient(result, x)
    else:
        result = f.Aggreg_pMeanError()(x, mask=guard)
        grad, = native.autograd.grad(result, x)
    assert result.dtype == grad.dtype == native.bfloat16
    expected = [1 / 3] * 3 if guard is None else [.5, .5, 0.]
    np.testing.assert_allclose(array(ltn.ops.cast(grad, native.float32)), expected, atol=.002)

# In float16, eps**2 rounds down to zero and 1-eps rounds up to one.
for operator, edge in ((f.Aggreg_pMean(), 0.), (f.Aggreg_pMeanError(), 1.)):
    for guard in (None, tensor([1., 1., 0.])):
        value, gradient = value_and_gradient(
            lambda x: operator(x, mask=guard), [edge] * 3, native.float16
        )
        expected = [1 / 3] * 3 if guard is None else [.5, .5, 0.]
        assert value.dtype == gradient.dtype == np.float16
        np.testing.assert_allclose(value, edge, atol=2e-4)
        np.testing.assert_allclose(gradient, expected, atol=2e-4)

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
strict = ltn.utils.Pred_equal_strict()
a = ltn.Variable("a", [[1., 2.], [3., 4.]])
b = ltn.Variable("b", [[1., 2.], [5., 6.]])
np.testing.assert_array_equal(array(strict([a, b]).tensor), [[1., 0.], [0., 0.]])
np.testing.assert_allclose(array(ltn.utils.Func_add()([a, b]).tensor),
                           [[[2., 4.], [6., 8.]], [[4., 6.], [8., 10.]]])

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
