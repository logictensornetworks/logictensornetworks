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

# Real zero-length quantified axes have the vacuous truth value for every builtin.
empty = ltn.Variable("empty", np.empty((0, 1), dtype=np.float32))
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

# A singleton would silently broadcast to all the other rows. Reject unequal lengths
# before changing any labels, including when a later variable breaks the pairing.
single = ltn.Variable("single", [[.5]])
wide = ltn.Variable("wide", [[.1, .2], [.3, .4]])
for pair in (ltn.diag, ltn.diag_lock):
    for variables, counts in (
        ((single, y), "single: 1, y: 3"),
        ((x, y), "x: 2, y: 3"),
        ((x, wide, y), "x: 2, wide: 2, y: 3"),
    ):
        with np.testing.assert_raises_regex(ValueError, counts):
            pair(*variables)
        for var in variables:
            assert var.free_vars == [var.label] and var.locked_diag_label is None

    if backend == "tensorflow":
        def paired_sum(left: native.Tensor, right: native.Tensor) -> native.Tensor:
            a, b = ltn.Variable("a", left), ltn.Variable("b", right)
            pair(a, b)
            return a.tensor + b.tensor

        dynamic = native.TensorSpec([None, 1], native.float32)
        for jit in (False, True):
            run = native.function(paired_sum, input_signature=[dynamic, dynamic], jit_compile=jit)
            np.testing.assert_allclose(run(y.tensor, y.tensor), 2 * y.tensor)
            assert tuple(run(empty.tensor, empty.tensor).shape) == (0, 1)
            message = "equal_diagonal_lengths" if jit else "same number of individuals"
            with np.testing.assert_raises_regex(native.errors.InvalidArgumentError, message):
                run(single.tensor, y.tensor)
            np.testing.assert_allclose(run(x.tensor, x.tensor), 2 * x.tensor)

        # A captured Variable would be left paired by tracing, even if execution fails.
        @native.function(input_signature=[dynamic])
        def pair_captured(values: native.Tensor) -> native.Tensor:
            local = ltn.Variable("local", values)
            pair(single, local)
            return single.tensor + local.tensor

        with np.testing.assert_raises_regex(ValueError, "inside tf.function"):
            pair_captured(y.tensor)
        assert single.free_vars == ["single"] and single.locked_diag_label is None

        # A graph-local Variable made from the captured tensor can still be paired.
        @native.function(input_signature=[dynamic], jit_compile=True)
        def rewrap(values: native.Tensor) -> native.Tensor:
            return paired_sum(single.tensor, values)

        np.testing.assert_allclose(rewrap(single.tensor), 2 * single.tensor)
        with np.testing.assert_raises(native.errors.InvalidArgumentError):
            rewrap(y.tensor)
    else:
        # A shared symbolic row count must stay dynamic when exporting the model.
        class PairedSum(native.nn.Module):
            def forward(self, left: native.Tensor, right: native.Tensor) -> native.Tensor:
                a, b = ltn.Variable("a", left), ltn.Variable("b", right)
                pair(a, b)
                return a.tensor + b.tensor

        # Torch 2.4 rejects zero-sized symbolic inputs even for an exported plain sum.
        model = PairedSum()
        assert tuple(model(empty.tensor, empty.tensor).shape) == (0, 1)
        rows = native.export.Dim("rows")
        run = native.export.export(
            model, (y.tensor, y.tensor.clone()),
            dynamic_shapes=({0: rows}, {0: rows}), strict=False,
        ).module()
        for data in (x.tensor, single.tensor, z.tensor):
            native.testing.assert_close(run(data, data), 2 * data)
        with np.testing.assert_raises((AssertionError, RuntimeError)):
            run(single.tensor, y.tensor)

# Diagonal quantification pairs rows and restores the intended variable labels afterwards.
a = ltn.Variable("a", [[.2], [.5], [.8]])
b = ltn.Variable("b", [[.7], [.3], [.1]])
predicate = ltn.Predicate.Lambda(lambda pair: (pair[0] * pair[1])[:, 0])
quantifier = ltn.Wrapper_Quantifier(f.Aggreg_Mean(), "forall")
expected = np.array([.2*.7, .5*.3, .8*.1], dtype=np.float32)
paired = predicate(ltn.diag(a, b))
np.testing.assert_allclose(array(paired.tensor), expected, atol=1e-6)
check_formula(quantifier((a, b), paired), expected.mean(), [])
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
