"""Backend primitives preserve reduction and learning behavior at boundaries."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import unittest

SETUP = r"""
import os
import numpy as np
from ltn import ops, fuzzy_ops

backend = os.environ["LTN_BACKEND"]
if backend == "tensorflow":
    import tensorflow as native
    tensor = lambda value: native.constant(value, dtype=native.float32)
    axis_tensor = lambda value: native.constant(value, dtype=native.int32)
    array = lambda value: value.numpy()
    errors = (ValueError, IndexError, native.errors.InvalidArgumentError)
    def gradients(operator, left, right):
        x = native.Variable(left, dtype=native.float32)
        y = native.Variable(right, dtype=native.float32)
        with native.GradientTape() as tape:
            result = operator(x, y)
            total = native.reduce_sum(result)
        return array(result), [array(v) for v in tape.gradient(total, [x, y])]
else:
    import torch as native
    tensor = lambda value: native.tensor(value, dtype=native.float32)
    axis_tensor = lambda value: native.tensor(value, dtype=native.int64)
    array = lambda value: value.detach().cpu().numpy()
    errors = (ValueError, IndexError, RuntimeError)
    def gradients(operator, left, right):
        x = native.tensor(left, dtype=native.float32, requires_grad=True)
        y = native.tensor(right, dtype=native.float32, requires_grad=True)
        result = operator(x, y)
        return array(result), [array(v) for v in native.autograd.grad(result.sum(), [x, y])]
"""


TIES = r"""
# Elementwise extrema use the existing TensorFlow convention: the left operand wins ties.
for operator, value, expected_left, expected_right in (
    (ops.minimum, [.5, .2, .3], [1., 0., 1.], [0., 1., 0.]),
    (ops.maximum, [.5, .8, .3], [1., 1., 1.], [0., 0., 0.]),
):
    actual, (left, right) = gradients(operator, [.5, .8, .3], [.5, .2, .3])
    np.testing.assert_allclose(actual, value, atol=1e-7)
    np.testing.assert_array_equal(left, expected_left)
    np.testing.assert_array_equal(right, expected_right)
    # Retain forward NaN propagation while changing the tie derivative.
    for x, y in ((float("nan"), 1.), (1., float("nan"))):
        assert np.isnan(array(operator(tensor(x), tensor(y))))

# A broadcast scalar receives the sum of its selected contributions.
_, (left, right) = gradients(ops.minimum, .5, [.5, .8, .2])
np.testing.assert_array_equal(left, 2.)
np.testing.assert_array_equal(right, [0., 0., 1.])

# These primitives determine learning behavior at Lukasiewicz boundaries.
for operator, left, right, expected in (
    (fuzzy_ops.And_Luk(), .2, .8, [1., 1.]),
    (fuzzy_ops.Or_Luk(), .2, .8, [1., 1.]),
    (fuzzy_ops.Implies_Luk(), .5, .5, [-1., 1.]),
):
    _, actual = gradients(operator, left, right)
    np.testing.assert_array_equal(actual, expected)
"""


AXES = r"""
values = np.array([[1., 2., 3.], [4., 5., 6.]], dtype=np.float32)
operations = (
    (ops.reduce_sum, np.sum),
    (ops.reduce_mean, np.mean),
    (ops.reduce_min, np.min),
    (ops.reduce_max, np.max),
    (ops.reduce_prod, np.prod),
)
for operation, reference in operations:
    for axis in (axis_tensor(0), axis_tensor(-1), np.int64(0)):
        result = operation(tensor(values), axis=axis)
        expected = reference(values, axis=int(axis))
        np.testing.assert_allclose(array(result), expected)
    for axis in ([], axis_tensor([])):
        np.testing.assert_array_equal(array(operation(tensor(values), axis=axis)), values)
    np.testing.assert_array_equal(array(operation(tensor(.7), axis=None)), np.float32(.7))
    np.testing.assert_array_equal(array(operation(tensor(.7), axis=[])), np.float32(.7))

for operation, _ in operations:
    for axis in (2, -3, [0, 0]):
        try:
            operation(tensor(values), axis=axis)
        except errors:
            pass
        else:
            raise AssertionError(f"{operation.__name__} accepted invalid axis {axis}")
    for axis in (0, -1, [0], [-1]):
        try:
            operation(tensor(.7), axis=axis)
        except errors:
            pass
        else:
            raise AssertionError(f"{operation.__name__} reduced nonexistent scalar axis {axis}")

for axis in (2, -3):
    try:
        ops.gather(tensor(values), [0], axis=axis)
    except errors:
        pass
    else:
        raise AssertionError(f"gather accepted invalid axis {axis}")
"""


EMPTY_MASK = r"""
import ltn

def evaluate(weight):
    x = ltn.Variable("X", [[0.], [1.], [2.]])
    y = ltn.Variable("Y", native.zeros((0, 1)))
    values = native.zeros((0, 3)) * weight
    formula = ltn.core.Formula(values, ["Y", "X"])
    mask = ltn.core.Formula(native.zeros((0, 3), dtype=native.bool), ["Y", "X"])
    custom = ltn.Wrapper_Quantifier(
        lambda values, axis: ops.reduce_mean(values, axis=axis), semantics="forall"
    )
    inner = custom(x, formula, mask=mask)
    outer = ltn.Wrapper_Quantifier(fuzzy_ops.Aggreg_Mean(), semantics="forall")
    return outer(y, inner).tensor

if backend == "tensorflow":
    weight = native.Variable(.5)
    with native.GradientTape() as tape:
        result = evaluate(weight)
    gradient = tape.gradient(result, weight)
else:
    weight = native.tensor(.5, requires_grad=True)
    result = evaluate(weight)
    gradient, = native.autograd.grad(result, [weight])
np.testing.assert_array_equal(array(result), 1.)
assert gradient is not None, "Empty quantification must retain a zero gradient"
np.testing.assert_array_equal(array(gradient), 0.)
"""


EMPTY_AGGREGATION = r"""
import warnings
import ltn

for op in (fuzzy_ops.Aggreg_pMeanError(), fuzzy_ops.Aggreg_pMean(),
           fuzzy_ops.Aggreg_Min(), fuzzy_ops.Aggreg_Mean()):
    result = ltn.Wrapper_Formula_Aggregator(op)([])
    assert isinstance(result, ltn.core.Formula) and result.free_vars == []
    assert result.tensor.shape == () and result.tensor.dtype == native.float32
    np.testing.assert_array_equal(array(result.tensor), 1.)

for op in (ltn.log.fuzzy_ops.Aggreg_Mean(), ltn.log.fuzzy_ops.Aggreg_Sum()):
    result = ltn.log.Wrapper_Formula_Aggregator(op)([])
    assert isinstance(result, ltn.log.LogFormula) and result.free_vars == []
    assert result.tensor.shape == () and result.tensor.dtype == native.float32
    np.testing.assert_array_equal(array(result.tensor), 0.)
    np.testing.assert_array_equal(array(result.sat().tensor), 1.)

# The legacy log-product reducer accepts ordinary truths but returns log truth.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    log_product = ltn.Wrapper_Formula_Aggregator(fuzzy_ops.Aggreg_LogProd())
np.testing.assert_array_equal(array(log_product([]).tensor), 0.)
np.testing.assert_array_equal(array(log_product([], keepdims=True).tensor), [0.])

# Kept reductions must stack together when only some groups are empty.
for wrapper, value, expected in (
    (ltn, ltn.Proposition(.6, trainable=False), .8),
    (ltn.log, ltn.log.LogFormula(tensor(-.6), []), -.3),
):
    mean = wrapper.Wrapper_Formula_Aggregator(wrapper.fuzzy_ops.Aggreg_Mean())
    empty = mean([], keepdims=True)
    assert tuple(empty.tensor.shape) == (1,)
    mixed = mean([empty, mean([value], keepdims=True)])
    np.testing.assert_allclose(array(mixed.tensor), expected)
    np.testing.assert_allclose(array(mean([empty._copy(), value]).tensor), expected)

# Empty groups have no input dtype. A nonempty sibling supplies it, in either order.
for wrapper, formula, truth, expected in (
    (ltn, ltn.core.Formula, .5, .75),
    (ltn.log, ltn.log.LogFormula, -.5, -.25),
):
    mean = wrapper.Wrapper_Formula_Aggregator(wrapper.fuzzy_ops.Aggreg_Mean())
    for keep in (False, True):
        empty = mean([], keepdims=keep)
        def combine(value):
            full = mean([formula(value, [])], keepdims=keep)
            return mean([empty, full]).tensor, mean([full, empty._copy()]).tensor
        if backend == "tensorflow":
            combine = native.function(combine, autograph=False)
        for dtype in (native.float16, native.float32, native.float64):
            if backend == "tensorflow":
                value = native.constant(truth, dtype)
                with native.GradientTape() as tape:
                    tape.watch(value)
                    left, right = combine(value)
                gradient = tape.gradient(left, value)
            else:
                value = native.tensor(truth, dtype=dtype, requires_grad=True)
                left, right = combine(value)
                gradient, = native.autograd.grad(left, value)
            assert left.dtype == right.dtype == gradient.dtype == dtype
            np.testing.assert_array_equal(array(left), expected)
            np.testing.assert_array_equal(array(right), expected)
            np.testing.assert_array_equal(array(gradient), .5)
            assert empty.tensor.dtype == native.float32
            nested = mean([empty, empty._copy()], keepdims=keep)
            mixed = mean([nested, formula(value, [])]).tensor
            assert mixed.dtype == dtype
            np.testing.assert_array_equal(array(mixed), expected)

            quantify = wrapper.Wrapper_Quantifier(wrapper.fuzzy_ops.Aggreg_Mean(), "forall")
            x = ltn.Variable("x", [.3, .7])
            guard = ltn.core.Formula(tensor([1., 0.]), ["x"])
            quantified = quantify(x, empty, mask=guard)
            mixed = mean([quantified, formula(value, [])]).tensor
            assert mixed.dtype == dtype
            np.testing.assert_array_equal(array(mixed), expected)

            negate = wrapper.Wrapper_Connective(wrapper.fuzzy_ops.Not_Std())
            negated = negate(empty)
            mixed = mean([negated, formula(value, [])]).tensor
            assert mixed.dtype == dtype
            target = (float(array(negated.tensor).item()) + truth) / 2
            np.testing.assert_allclose(array(mixed), target, rtol=1e-3)

            if wrapper is ltn:
                conjunction = ltn.Wrapper_Connective(fuzzy_ops.And_Min())
            else:
                conjunction = ltn.log.Wrapper_Connective(ltn.log.fuzzy_ops.And_Sum())
            connected = conjunction(empty, formula(value, [])).tensor
            assert connected.dtype == dtype
            np.testing.assert_array_equal(array(connected), truth)

if backend == "tensorflow":
    mean = ltn.Wrapper_Formula_Aggregator(fuzzy_ops.Aggreg_Mean())
    @native.function(input_signature=[native.TensorSpec(None)], autograph=False)
    def combine_unknown(value):
        dynamic = mean([ltn.core.Formula(value, [])], keepdims=True)
        fixed = mean([ltn.Proposition(1., False)], keepdims=True)
        return mean([dynamic, fixed]).tensor, mean([dynamic, mean([], keepdims=True)]).tensor
    for result in combine_unknown(native.constant(.5)):
        assert result.shape == ()
        np.testing.assert_array_equal(array(result), .75)

# A retained singleton must not broadcast against the free variable's axis.
mean = ltn.Wrapper_Formula_Aggregator(fuzzy_ops.Aggreg_Mean())
x = ltn.Variable("x", [.2, .7])
formula = ltn.Predicate.Lambda(lambda t: t[:, 0])(x)
minimum = ltn.Wrapper_Connective(fuzzy_ops.And_Min())
forall = ltn.Wrapper_Quantifier(fuzzy_ops.Aggreg_Mean(), "forall")
guard = ltn.core.Formula(tensor([1., 0.]), ["x"])
y = ltn.Variable("y", [.1, .4, .9])
other = ltn.Predicate.Lambda(lambda t: t[:, 0])(y)
for group, expected in (([], .45), ([ltn.Proposition(.5, False)], .35)):
    kept = mean(group, keepdims=True)._copy()
    paired = minimum(kept, formula)
    assert paired.free_vars == ["x"] and tuple(paired.tensor.shape) == (2,1)
    closed = forall(x, paired)
    np.testing.assert_allclose(array(closed.tensor), [expected])
    mixed = mean([closed, ltn.Proposition(.6, False)])
    np.testing.assert_allclose(array(mixed.tensor), (expected + .6) / 2)
    selected = forall(x, paired, mask=guard)
    assert selected.free_vars == [] and tuple(selected.tensor.shape) == (1,)
    np.testing.assert_allclose(array(selected.tensor), [.2])
    nested = forall([x, y], minimum(paired, other), mask=guard)
    np.testing.assert_allclose(array(nested.tensor), [(.1 + .2 + .2) / 3])

# A retained leading or trailing mask axis is independent of the selected individuals.
ones = ltn.Predicate.Lambda(lambda t: t[:, 0] * 0 + 1)(y)
for layout in (minimum(ones, guard), minimum(guard, ones)):
    selection = forall(y, layout, keepdims=True)._copy()
    selected = forall(x, formula, mask=selection)
    assert tuple(selected.tensor.shape) == ()
    np.testing.assert_allclose(array(selected.tensor), .2)

# An empty knowledge base bypasses even a custom reducer.
def custom(values, *, scale):
    assert values.shape[0] > 0
    return scale * ops.reduce_sum(values)
custom_agg = ltn.Wrapper_Formula_Aggregator(custom)
np.testing.assert_array_equal(array(custom_agg([], scale=.5).tensor), 1.)

# Maximum represents disjunction. Its empty identity is false, also in log space.
for wrapper, expected in ((ltn, 0.), (ltn.log, -np.inf)):
    maximum = wrapper.Wrapper_Formula_Aggregator(wrapper.fuzzy_ops.Aggreg_Max())
    np.testing.assert_array_equal(array(maximum([]).tensor), expected)
    np.testing.assert_array_equal(array(maximum([], keepdims=True).tensor), [expected])

# Smooth maximum and minimum have the same empty identities as their hard counterparts.
def smooth_empty(alpha):
    op = ltn.log.fuzzy_ops.Aggreg_LogMeanExp(alpha)
    return ltn.log.Wrapper_Formula_Aggregator(op)([], keepdims=True).tensor

for alpha, expected in ((1., -np.inf), (-2., 0.)):
    np.testing.assert_array_equal(array(smooth_empty(alpha)), [expected])
    np.testing.assert_array_equal(array(smooth_empty(tensor(alpha))), [expected])
if backend == "tensorflow":
    traced = native.function(smooth_empty, input_signature=[native.TensorSpec((), native.float32)])
    np.testing.assert_array_equal(array(traced(tensor(2.))), [-np.inf])
    np.testing.assert_array_equal(array(traced(tensor(-1.))), [0.])

# Only a collection of formulas is valid.
aggregate = ltn.Wrapper_Formula_Aggregator(fuzzy_ops.Aggreg_Mean())
for invalid in (None, False, 0, "", b"", "not formulas", {}, {"p": formula}, memoryview(b"")):
    with np.testing.assert_raises(TypeError):
        aggregate(invalid)
for invalid in (tensor([]), tensor([.5]), np.array([]), np.array([.5])):
    with np.testing.assert_raises(TypeError):
        aggregate(invalid)
for collection in (set(), frozenset(), iter(()), range(0), np.array([], dtype=object)):
    np.testing.assert_array_equal(array(aggregate(collection).tensor), 1.)
formulas = np.array([ltn.Proposition(v, trainable=False) for v in (.2, .6)], dtype=object)
np.testing.assert_allclose(array(aggregate(formulas).tensor), .4)
np.testing.assert_allclose(array(custom_agg(iter(formulas), scale=.5).tensor), .4)

if backend == "torch":
    # A fixed empty truth can be combined with explicitly placed, trainable formulas.
    devices = ["meta"]
    if native.backends.mps.is_available():
        devices.append("mps")
    if native.cuda.is_available():
        devices.append("cuda")
    for device in devices:
        value = native.tensor(.6, device=device, requires_grad=True)
        for keep in (False, True):
            empty = aggregate([], keepdims=keep)
            full = aggregate([ltn.core.Formula(value, [])], keepdims=keep)
            result = aggregate([full, empty]).tensor
            gradient, = native.autograd.grad(result, [value])
            assert result.device == gradient.device == value.device
            assert empty.tensor.device.type == "cpu"
            if device != "meta":
                np.testing.assert_allclose(array(result), .8)
                np.testing.assert_allclose(array(gradient), .5)
        # A caller-supplied singleton is still an explicitly placed vector.
        with np.testing.assert_raises(RuntimeError):
            aggregate([full, ltn.core.Formula(tensor([1.]), [])])
"""


FOREIGN = r"""
if backend == "tensorflow":
    import torch as foreign
    value = foreign.tensor([.2, .3])
else:
    import tensorflow as foreign
    value = foreign.Variable([.2, .3])
local = tensor([.4, .5])
cases = []
for operator in (fuzzy_ops.Not_Std(), fuzzy_ops.Not_Godel(),
                 fuzzy_ops.not_zeros, fuzzy_ops.not_ones):
    cases.extend(((operator, (value,), {}), (operator, (), {"x": value})))
binary = (
    fuzzy_ops.And_Min(), fuzzy_ops.And_Prod(), fuzzy_ops.And_Luk(),
    fuzzy_ops.Or_Max(), fuzzy_ops.Or_ProbSum(), fuzzy_ops.Or_Luk(),
    fuzzy_ops.Implies_KleeneDienes(), fuzzy_ops.Implies_Godel(),
    fuzzy_ops.Implies_Reichenbach(), fuzzy_ops.Implies_Goguen(), fuzzy_ops.Implies_Luk(),
    fuzzy_ops.Equiv(fuzzy_ops.And_Prod(), fuzzy_ops.Implies_Reichenbach()),
)
for operator in binary:
    cases.extend(((operator, (value, local), {}), (operator, (local, value), {}),
                  (operator, (local,), {"y": value})))
for operator in (fuzzy_ops.Aggreg_Min(), fuzzy_ops.Aggreg_Max(), fuzzy_ops.Aggreg_Mean(),
                 fuzzy_ops.Aggreg_pMean(), fuzzy_ops.Aggreg_pMeanError(),
                 fuzzy_ops.Aggreg_Prod(), fuzzy_ops.Aggreg_LogProd()):
    cases.extend(((operator, (value,), {}), (operator, (local,), {"mask": value > 0})))
for operator, args, kwargs in cases:
    try:
        operator(*args, **kwargs)
    except TypeError:
        pass
    else:
        raise AssertionError(f"{type(operator).__name__} accepted a foreign tensor")
"""


OWNERSHIP = r"""
import ltn
from ltn.parser import Grounding, tptp

problem = tptp.parse("fof(rule,axiom, (![X]:p(X)) & q). fof(named,axiom,p(a)).")
grounding = Grounding(problem, embedding_size=1)
fixed_named = ltn.Constant(native.nn.Parameter(tensor([.2])), trainable=False)
fixed_domain = ltn.Constant(native.nn.Parameter(tensor([.4])), trainable=False)
fixed_truth = ltn.Proposition(native.nn.Parameter(tensor(.3)), trainable=False)
learned = ltn.Constant([.6], trainable=True)
term = ltn.core.Term(native.nn.Parameter(tensor([.8])), [])
grounding.constants["a"] = fixed_named
grounding.propositions["q"] = fixed_truth
grounding.domains["$i"] = ["a", fixed_domain, learned, term]
grounding.predicates["p"] = ltn.Predicate.Lambda(lambda x: native.sigmoid(x[:, 0]))
expected = {id(learned.tensor), id(term.tensor)}
actual = {id(value) for value in grounding.trainable_variables}
assert actual == expected, "Fixed LTN values must not transfer ownership of native leaves"

# Fixed values can remain part of a larger differentiable expression without being optimized.
parameters = [value.tensor for value in (fixed_named, fixed_domain, fixed_truth, learned, term)]
gradients = native.autograd.grad(grounding.sat(), parameters)
assert all(gradient.abs().sum() > 0 for gradient in gradients)
before = [value.detach().clone() for value in parameters]
grounding.train(1)
for value, previous in zip(parameters[:3], before[:3]):
    native.testing.assert_close(value, previous)
for value, previous in zip(parameters[3:], before[3:]):
    assert not native.equal(value, previous)
"""


WHERE_DEVICE = r"""
mask = native.empty((2,), dtype=native.bool, device="meta")
result = ops.where(mask, 1., 0.)
assert result.device == mask.device
assert tuple(result.shape) == (2,)
"""


class TestBackendOps(unittest.TestCase):
    def run_backend(self, backend: str, program: str) -> None:
        """Exercise the selected backend in an isolated process."""
        if importlib.util.find_spec(backend) is None:
            self.skipTest(f"{backend} is not installed")
        result = subprocess.run(
            [sys.executable, "-c", SETUP + program],
            cwd=pathlib.Path(__file__).parents[1],
            env=dict(os.environ, LTN_BACKEND=backend, TF_CPP_MIN_LOG_LEVEL="3"),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_tensorflow_boundary_gradients(self) -> None:
        self.run_backend("tensorflow", TIES)

    def test_torch_boundary_gradients(self) -> None:
        self.run_backend("torch", TIES)

    def test_tensorflow_reduction_axes(self) -> None:
        self.run_backend("tensorflow", AXES)

    def test_torch_reduction_axes(self) -> None:
        self.run_backend("torch", AXES)

    def test_tensorflow_empty_custom_mask_gradients(self) -> None:
        self.run_backend("tensorflow", EMPTY_MASK)

    def test_torch_empty_custom_mask_gradients(self) -> None:
        self.run_backend("torch", EMPTY_MASK)

    def test_tensorflow_empty_aggregation(self) -> None:
        self.run_backend("tensorflow", EMPTY_AGGREGATION)

    def test_torch_empty_aggregation(self) -> None:
        self.run_backend("torch", EMPTY_AGGREGATION)

    def test_tensorflow_foreign_fuzzy_tensors(self) -> None:
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch is not installed")
        self.run_backend("tensorflow", FOREIGN)

    def test_torch_foreign_fuzzy_tensors(self) -> None:
        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("tensorflow is not installed")
        self.run_backend("torch", FOREIGN)

    def test_torch_fixed_native_leaves_are_not_owned(self) -> None:
        if importlib.util.find_spec("lark") is None:
            self.skipTest("lark is not installed")
        self.run_backend("torch", OWNERSHIP)

    def test_torch_where_scalar_branches_follow_mask_device(self) -> None:
        self.run_backend("torch", WHERE_DEVICE)
