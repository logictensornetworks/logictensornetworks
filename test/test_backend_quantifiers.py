"""Quantified domains, guard axes and gradients agree across the native backends."""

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
import ltn.log

backend = os.environ["LTN_BACKEND"]
assert ltn.get_backend() == backend
from ltn import fuzzy_ops as f
from ltn.core import Formula

if backend == "tensorflow":
    import tensorflow as native
    tensor = lambda value: native.constant(value, dtype=native.float32)
    array = lambda value: value.numpy()
    def custom_mean(xs, axis=None, keepdims=False):
        return native.reduce_mean(xs, axis=axis, keepdims=keepdims)
    def value_and_gradient(computation, values):
        parameter = native.Variable(values, dtype=native.float32)
        with native.GradientTape() as tape:
            result = computation(parameter)
            loss = native.reduce_sum(result)
        gradient = tape.gradient(loss, parameter)
        assert gradient is not None
        return array(result), array(gradient)
else:
    import torch as native
    tensor = lambda value: native.tensor(value, dtype=native.float32)
    array = lambda value: value.detach().cpu().numpy()
    def custom_mean(xs, axis=None, keepdims=False):
        axis = tuple(axis) if isinstance(axis, list) else axis
        return xs.mean(dim=axis, keepdim=keepdims)
    def value_and_gradient(computation, values):
        parameter = native.tensor(values, dtype=native.float32, requires_grad=True)
        result = computation(parameter)
        gradient, = native.autograd.grad(result.sum(), parameter)
        return array(result), array(gradient)

def check_formula(actual, expected, variables):
    assert actual.free_vars == variables, (actual.free_vars, variables)
    np.testing.assert_allclose(array(actual.tensor), expected, atol=2e-6)

def numerical_gradient(function, values):
    gradient = np.zeros_like(values, dtype=float)
    for index in np.ndindex(values.shape):
        plus, minus = values.astype(float).copy(), values.astype(float).copy()
        plus[index] += 1e-5
        minus[index] -= 1e-5
        gradient[index] = (np.sum(function(plus)) - np.sum(function(minus))) / 2e-5
    return gradient

x = ltn.Variable("x", [[0.], [1.]])
y = ltn.Variable("y", [[0.], [1.], [2.]])
z = ltn.Variable("z", [[0.], [1.], [2.], [3.]])
values = np.linspace(.15, .85, 24).reshape(2, 3, 4).astype(np.float32)
wff = Formula(tensor(values), ["x", "y", "z"])
selected = (np.arange(24).reshape(2, 3, 4) % 3 != 0)
selected[:, 1, :] = False  # the middle remaining y has an empty guarded domain
mask = Formula(tensor(selected.transpose(2, 0, 1)), ["z", "x", "y"])

# Reduce non-adjacent axes while the mask starts in a different variable order.
for semantics, empty in (("forall", 1.), ("exists", 0.)):
    for operator, reference in (
        (f.Aggreg_Mean(), np.mean),
        (f.Aggreg_Min(), np.min),
        (f.Aggreg_Max(), np.max),
        (custom_mean, np.mean),
    ):
        quantifier = ltn.Wrapper_Quantifier(operator, semantics)
        expected = [reference(values[:, j, :][selected[:, j, :]]) if selected[:, j, :].any()
                    else empty for j in range(3)]
        result = quantifier((x, z), wff, mask=mask)
        check_formula(result, expected, ["y"])
        kept = quantifier((x, z), wff, mask=mask, keepdims=True)
        np.testing.assert_allclose(
            array(kept.tensor), np.array(expected).reshape(3, 1, 1), atol=2e-6
        )

# The mask guards output variables only: every selected row keeps its whole z domain.
output_guard = np.array([[True, False, True], [False, True, False]])
output_mask = Formula(tensor(output_guard), ["x", "y"])
for operator in (f.Aggreg_Mean(), custom_mean):
    for semantics, empty in (("forall", 1.), ("exists", 0.)):
        quantifier = ltn.Wrapper_Quantifier(operator, semantics)
        expected = np.where(output_guard, values.mean(axis=2), empty)
        check_formula(quantifier(z, wff, mask=output_mask), expected, ["x", "y"])

# A formula variable absent from the mask still appears in the result in the right order.
row_guard = np.array([[True, False, True], [False, False, False]])
row_mask = Formula(tensor(row_guard), ["x", "y"])
for operator, reference in ((f.Aggreg_Min(), np.min), (custom_mean, np.mean)):
    quantifier = ltn.Wrapper_Quantifier(operator, "forall")
    expected = np.stack([reference(values[0, [0, 2], :], axis=0), np.ones(4)])
    check_formula(quantifier(y, wff, mask=row_mask), expected, ["x", "z"])

# A missing variable contributes one copy of the formula per individual.
empty = ltn.Variable("empty", np.empty((0, 1), dtype=np.float32))
body = Formula(tensor([.2, .5]), ["x"])
forall = ltn.Wrapper_Quantifier(f.Aggreg_Mean(), "forall")
check_formula(forall(y, body), [.2, .5], ["x"])
check_formula(forall(y, body, mask=Formula(tensor([1., 1., 1.]), ["y"])), [.2, .5], ["x"])
product = ltn.Wrapper_Quantifier(f.Aggreg_Prod(), "forall")
check_formula(product((x, y), body), (.2 * .5)**3, [])
check_formula(product((y, z), body, keepdims=True), np.array([.2, .5])[:, None, None]**12, ["x"])
guard = Formula(tensor([1., 0.]), ["x"])
check_formula(product(y, body, mask=guard), [.2**3, 1.], ["x"])
check_formula(body, [.2, .5], ["x"])
if backend == "torch":
    # Expanded views let us check a domain length that float32 cannot represent exactly.
    size = 2**24 + 1
    large = ltn.Variable("large", tensor([[0.]]).expand(size, 1))
    def first(xs, axis):
        assert xs.shape[axis[0]] == size, xs.shape
        return xs[0]
    first_value = ltn.Wrapper_Quantifier(first, "forall")
    check_formula(first_value(large, ltn.Proposition(.5, trainable=False)), .5, [])

# A retained singleton from a previous quantifier is not the new variable's axis.
kept = product(x, body, keepdims=True)
check_formula(product(y, kept), [.1**3], [])
check_formula(product(empty, kept), [1.], [])
check_formula(product(y, kept, mask=guard), [[.1**3], [1.]], ["x"])
check_formula(kept, [.1], [])
for domain, truth, derivative in ((y, [.2, .5], [1., 1.]), (empty, [1., 1.], [0., 0.])):
    actual, gradient = value_and_gradient(
        lambda data: forall(domain, Formula(data, ["x"])).tensor, [.2, .5]
    )
    np.testing.assert_allclose(actual, truth)
    np.testing.assert_allclose(gradient, derivative)
exists = ltn.log.Wrapper_Quantifier(ltn.log.fuzzy_ops.Aggreg_Max(), "exists")
closed = ltn.log.LogFormula(tensor(-.3), [])
assert isinstance(exists(y, closed), ltn.log.LogFormula)
check_formula(exists(empty, closed, mask=guard), [-np.inf, -np.inf], ["x"])

# Real zero-length quantified axes have the vacuous truth value for every builtin.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    operators = [f.Aggreg_Min(), f.Aggreg_Max(), f.Aggreg_Mean(), f.Aggreg_pMean(),
                 f.Aggreg_pMeanError(), f.Aggreg_Prod(), f.Aggreg_LogProd()]
for operator in operators:
    for semantics, truth in (("forall", 1.), ("exists", 0.)):
        quantifier = ltn.Wrapper_Quantifier(operator, semantics)
        for variables in (empty, (empty, z)):
            for keepdims in (False, True):
                def compute(weight):
                    result = quantifier(
                        variables,
                        Formula(tensor(np.empty((2, 0, 4), dtype=np.float32)) * weight,
                                ["x", "empty", "z"]),
                        keepdims=keepdims,
                    )
                    assert result.free_vars == (["x", "z"] if variables is empty else ["x"])
                    return result.tensor
                value, gradient = value_and_gradient(compute, np.array(.7, dtype=np.float32))
                shape = ((2, 1, 4) if variables is empty else (2, 1, 1)) if keepdims else (
                    (2, 4) if variables is empty else (2,)
                )
                np.testing.assert_array_equal(value, np.full(shape, truth))
                np.testing.assert_array_equal(gradient, 0.)

# An empty unquantified axis remains empty rather than becoming a scalar truth value.
for operator in (f.Aggreg_Mean(), f.Aggreg_Min(), custom_mean):
    quantifier = ltn.Wrapper_Quantifier(operator, "forall")
    result = quantifier(z, Formula(tensor(np.empty((0, 4))), ["empty", "z"]))
    assert result.free_vars == ["empty"] and tuple(result.tensor.shape) == (0,)

# Gradients reach selected entries only, with finite zeros for all-false groups.
for operator, semantics, reference, empty_value in (
    (f.Aggreg_pMean(p=3, stable=False), "exists", lambda v: np.mean(v**3)**(1/3), 0.),
    (f.Aggreg_pMeanError(p=2, stable=False), "forall", lambda v: 1-np.mean((1-v)**2)**.5, 1.),
    (custom_mean, "forall", np.mean, 1.),
):
    quantifier = ltn.Wrapper_Quantifier(operator, semantics)
    def oracle(data):
        return np.array([reference(data[:, j, :][selected[:, j, :]])
                         if selected[:, j, :].any() else empty_value for j in range(3)])
    actual, gradient = value_and_gradient(
        lambda data: quantifier((x, z), Formula(data, ["x", "y", "z"]), mask=mask).tensor,
        values,
    )
    np.testing.assert_allclose(actual, oracle(values), atol=2e-6)
    np.testing.assert_allclose(gradient, numerical_gradient(oracle, values), atol=2e-5)
    assert np.isfinite(gradient).all()
    np.testing.assert_array_equal(gradient[~selected], 0.)

# Diagonal quantification pairs rows and restores the intended variable labels afterwards.
a = ltn.Variable("a", [[.2], [.5], [.8]])
b = ltn.Variable("b", [[.7], [.3], [.1]])
predicate = ltn.Predicate.Lambda(lambda pair: (pair[0] * pair[1])[:, 0])
quantifier = ltn.Wrapper_Quantifier(f.Aggreg_Mean(), "forall")
expected = np.array([.2*.7, .5*.3, .8*.1], dtype=np.float32)
paired = predicate(ltn.diag(a, b))
np.testing.assert_allclose(array(paired.tensor), expected, atol=1e-6)
check_formula(quantifier((a, b), paired), expected.mean(), [])
check_formula(product(ltn.diag(a, b), body), [.2**3, .5**3], ["x"])
assert a.free_vars == ["a"] and b.free_vars == ["b"]
assert tuple(predicate([a, b]).tensor.shape) == (3, 3)
ltn.diag_lock(a, b)
check_formula(quantifier((a, b), predicate([a, b])), expected.mean(), [])
assert a.free_vars == ["diaglock_a_b"] and b.free_vars == ["diaglock_a_b"]
assert tuple(predicate([a, b]).tensor.shape) == (3,)

# Taking one index removes its axis; repeated/reordered indices preserve it.
check_formula(wff.take("y", 1), values[:, 1, :], ["x", "z"])
check_formula(wff.take("y", [2, 0, 2]), values[:, [2, 0, 2], :], ["x", "y", "z"])
assert wff.free_vars == ["x", "y", "z"] and tuple(wff.tensor.shape) == (2, 3, 4)
print("quantifier axes, masks, empty domains, gradients and diagonal state passed:", backend)
"""


class TestBackendQuantifiers(unittest.TestCase):
    def run_backend(self, backend: str) -> None:
        if importlib.util.find_spec(backend) is None:
            self.skipTest(f"{backend} is not installed")
        result = subprocess.run(
            [sys.executable, "-c", PROGRAM],
            cwd=pathlib.Path(__file__).parents[1],
            env={**os.environ, "LTN_BACKEND": backend, "TF_CPP_MIN_LOG_LEVEL": "3"},
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_tensorflow_quantifier_semantics(self) -> None:
        self.run_backend("tensorflow")

    def test_torch_quantifier_semantics(self) -> None:
        self.run_backend("torch")
