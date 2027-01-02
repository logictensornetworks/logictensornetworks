"""Quantified domains, guard axes and gradients agree across the native backends."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import unittest

PROGRAM = r"""
import itertools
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

# With no binders there is nothing to reduce, even with a stabilizing reducer.
for semantics, identity in (("forall", 1.), ("exists", 0.)):
    no_binders = ltn.Wrapper_Quantifier(f.Aggreg_pMeanError(), semantics)
    truth = ltn.Proposition(.6, False)
    check_formula(no_binders([], truth), .6, [])
    check_formula(no_binders((), truth, mask=guard), [.6, identity], ["x"])
    actual, gradient = value_and_gradient(
        lambda data: no_binders([], Formula(data, ["x"]), keepdims=True).tensor, [.2, .5]
    )
    np.testing.assert_array_equal(actual, array(body.tensor))
    np.testing.assert_array_equal(gradient, [1., 1.])

# Each column selects rows of x independently, even when y appears only in the body.
columns = Formula(tensor([[1., 0., 1.], [0., 1., 1.]]), ["x"])
for operator in (f.Aggreg_Mean(), custom_mean):
    mean = ltn.Wrapper_Quantifier(operator, "forall")
    def select(data):
        answer = mean(x, Formula(data, ["x", "y"]), mask=columns)
        assert answer.free_vars == ["y"] and tuple(answer.tensor.shape) == (3, 3)
        return answer.tensor
    data = values[:, :, 0]
    actual, gradient = value_and_gradient(select, data)
    np.testing.assert_allclose(actual, np.stack([data[0], data[1], data.mean(0)], axis=1))
    np.testing.assert_array_equal(gradient, np.full_like(data, 1.5))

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

# A retained dimension can precede a live singleton domain or sit between two variables.
for axis, var in enumerate((x, y, z)):
    kept = forall(var, wff, keepdims=True)
    others = [v for v in (x, y, z) if v is not var]
    expected = values.mean(axis=axis, keepdims=True)
    np.testing.assert_allclose(array(kept.tensor), expected, atol=2e-6)
    reduced = forall(others, kept._copy())
    check_formula(reduced, [values.mean()], [])
    assert tuple(reduced.tensor.shape) == (1,)
    transposed = ltn.core.transpose_free_vars(kept, kept.free_vars[::-1])
    left, right = [i for i in range(3) if i != axis]
    np.testing.assert_allclose(array(transposed.tensor), expected.swapaxes(left, right), atol=2e-6)
    extra = Formula(tensor([0., 1.]), ["extra"])
    for expanded in (
        ltn.core.broadcast_exprs([extra, kept])[1],
        ltn.core.broadcast_wff_and_mask(kept, extra),
    ):
        reduced_extra = forall(others, expanded)
        assert tuple(reduced_extra.tensor.shape) == (2, 1)
        check_formula(reduced_extra, np.full((2, 1), values.mean()), ["extra"])
    aggregate = ltn.Wrapper_Formula_Aggregator(f.Aggreg_Mean())
    check_formula(aggregate([reduced, ltn.Proposition(.6,False)]), (values.mean()+.6)/2, [])
    check_formula(forall([*others, var], kept), [values.mean()], [])
    taken = kept.take(others[0].label, 1)
    actual = forall(others[1], taken)
    check_formula(actual, [values.mean(axis=axis)[1].mean()], [])
    logged = ltn.log.LogFormula(tensor(np.log(values)), ["x","y","z"])
    logmean = ltn.log.Wrapper_Quantifier(ltn.log.fuzzy_ops.Aggreg_Mean(), "forall")
    expressed = logmean(var, logged, keepdims=True)._copy().sat()
    check_formula(forall(others, expressed), [np.exp(np.log(values).mean(axis=axis)).mean()], [])

# A trailing column remains visible on the closed result, but holds just one truth.
column = np.array([[[.25], [.5]], [[.5], [.75]]], dtype=np.float32)
second = ltn.Variable("second", [0., 1.])
def combine(data):
    inner = forall(x, Formula(data, ["x", "second"]), keepdims=True)
    closed = forall(second, inner)
    assert tuple(closed.tensor.shape) == (1, 1)
    mixed = aggregate([closed, ltn.Proposition(.75, False)])
    assert tuple(closed.tensor.shape) == (1, 1) and not mixed.free_vars
    return mixed.tensor
actual, gradient = value_and_gradient(combine, column)
np.testing.assert_array_equal(actual, .625)
np.testing.assert_array_equal(gradient, np.full_like(column, .125))

# A 1x2 mask must select the same u rows as [0,1], irrespective of the size of v.
u = ltn.Variable("u", [0.,1.])
s = ltn.Variable("s", [1.,1.,1.])
score = ltn.Predicate.Lambda(lambda t: t[:,0])
minimum = ltn.Wrapper_Connective(f.And_Min())
for guard in (minimum(score(s),score(u)), minimum(score(u),score(s))):
    for keep in (False, True):
        selected_rows = forall(s, guard, keepdims=keep)
        for v in (x, y):
            answer = forall([u, v], score(u), mask=selected_rows)
            check_formula(answer, 1., [])
            assert tuple(answer.tensor.shape) == ()
        check_formula(forall(u, minimum(selected_rows, score(u))), [.5] if keep else .5, [])

# Evaluate all guards of length 1 through 4 in batches, including unselected rows.
for n in range(1, 5):
    data = np.linspace(.15, .85, n, dtype=np.float32)
    domain = ltn.Variable("domain", data)
    bits = np.array(list(itertools.product([False, True], repeat=n)))
    masks = Formula(tensor(bits), ["case", "domain"])
    expected = [data[row].mean() if row.any() else 1. for row in bits]
    leading = forall(s, minimum(score(s), masks), keepdims=True)
    trailing = forall(s, minimum(masks, score(s)), keepdims=True)
    for guard in (masks, leading._copy(), trailing._copy()):
        for m in range(1, 5):
            extra = ltn.Variable("extra", np.ones(m))
            result = forall([domain, extra], score(domain), mask=guard)
            check_formula(result, expected, ["case"])
            assert tuple(result.tensor.shape) == (len(bits),)

# Reusing a Cartesian result as a diagonal expression would silently keep its old axes.
logits = ltn.Variable("logits", [[8.,0.],[0.,8.]])
classify = ltn.Predicate.Softmax()
cartesian = classify([logits,u])
for prior in (cartesian, score(u)):
    with np.testing.assert_raises_regex(ValueError, "before computing"):
        forall(ltn.diag(logits,u), prior)
    assert logits.free_vars == ["logits"] and u.free_vars == ["u"]
with np.testing.assert_raises_regex(ValueError, "before computing"):
    forall(ltn.diag(logits,u), ltn.Proposition(.6, False), mask=cartesian)
check_formula(forall(ltn.diag(logits,u),classify([logits,u])), 1/(1+np.exp(-8)), [])

# Cached logits can also retain an earlier pairing after the variables are relabeled.
first_pair = ltn.diag(logits,u)
cached_scores = ltn.Function.Lambda(lambda t:t)(logits)
cached_rule = classify([cached_scores,u])
forall(first_pair,cached_rule)
with np.testing.assert_raises_regex(ValueError, "cached terms"):
    forall(ltn.diag(logits,x),classify([cached_scores,x]))
with np.testing.assert_raises_regex(ValueError, "cached terms"):
    forall(logits,cached_rule)

for pair in (ltn.diag, ltn.diag_lock):
    # A cached Cartesian axis of the unlisted partner must not silently remain free.
    a, b = ltn.Variable("i", [.2, .4]), ltn.Variable("j_1", [.4, .2])
    stale = score(b)
    pair(a, b)
    with np.testing.assert_raises_regex(ValueError, "before computing"):
        forall(a, stale)
    assert all(v.free_vars == [v.locked_diag_label or v.label] for v in (a, b))
    if pair is ltn.diag:
        pair(a, b)
    with np.testing.assert_raises_regex(ValueError, "before computing"):
        forall(a, score(a), mask=stale)
    assert all(v.free_vars == [v.locked_diag_label or v.label] for v in (a, b))

    # A single pairing may contain distinct variables with the same label.
    a, b = ltn.Variable("i", [.2, .4]), ltn.Variable("i", [.4, .2])
    pair(a, b)
    check_formula(forall([a, b], minimum(score(a), score(b))), .2, [])
    assert all(v.free_vars == [v.locked_diag_label or v.label] for v in (a, b))

    for reverse in (False,True):
        # An unused domain must not depend on which same-named group was listed last.
        left = [ltn.Variable(name, [0.,1.]) for name in ("i","j")]
        right = [ltn.Variable(name, [0.,1.,2.]) for name in ("i","j")]
        pair(*left)
        pair(*right)
        groups = right+left if reverse else left+right
        with np.testing.assert_raises_regex(ValueError, "share the label"):
            product(groups, ltn.Proposition(.5, False))
        assert all(v.free_vars == [v.locked_diag_label or v.label] for v in groups)

        # A single member can represent each axis. Their own labels need not collide.
        if pair is ltn.diag:
            pair(*left)
            pair(*right)
        representatives = [right[1], left[0]] if reverse else [left[0], right[1]]
        with np.testing.assert_raises_regex(ValueError, "share the label"):
            product(representatives, ltn.Proposition(.5, False))
        assert all(v.free_vars == [v.locked_diag_label or v.label] for v in groups)
        if pair is ltn.diag:
            pair(*left)
        check_formula(product(left[0], ltn.Proposition(.5,False)), .5**2, [])
        assert all(v.free_vars == [v.locked_diag_label or v.label] for v in left)

        # The separator in a label must not make independent pairs share an axis.
        left = [ltn.Variable(name,[0.,1.]) for name in ("a_b","c")]
        right = [ltn.Variable(name,[0.,1.,2.]) for name in ("a","b_c")]
        pair(*left)
        pair(*right)
        groups = right+left if reverse else left+right
        check_formula(product(groups,ltn.Proposition(.5,False)), .5**6, [])
with np.testing.assert_raises_regex(ValueError, "share the label"):
    product([*ltn.diag(logits,u),x,ltn.Variable("x",[.2])], ltn.Proposition(.5,False))
assert logits.free_vars == ["logits"] and u.free_vars == ["u"]

if backend == "torch" and native.backends.mps.is_available():
    gpu = ltn.Variable("gpu", native.ones((2,1),device="mps"))
    truth = ltn.Proposition(1., False)
    result = forall(gpu,truth,keepdims=True)
    assert result.tensor.device == gpu.tensor.device and truth.tensor.device.type == "cpu"
    check_formula(result,[1.],[])
    for active,expected in ((1.,.6),(0.,1.)):
        result = forall(gpu,ltn.Proposition(.6,False),mask=ltn.Proposition(active,False))
        assert result.tensor.device == gpu.tensor.device
        check_formula(result,expected,[])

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
# A temporary pairing of one member must restore its original group afterwards.
ltn.diag(a,y)
check_formula(product(y, ltn.Proposition(.5,False)), .5**3, [])
assert a.free_vars == b.free_vars == ["diaglock_a_b"] and y.free_vars == ["y"]
check_formula(product([a,b], ltn.Proposition(.5,False)), .5**3, [])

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
