"""
Element-wise fuzzy logic operators for the selected tensor backend.
Supports native tensor broadcasting; aggregators also accept dense boolean masks.

To use in LTN formulas (broadcasting w.r.t. ltn variables appearing in a formula),
wrap the operator with `ltn.Wrapper_Connective` or `ltn.Wrapper_Quantifier`.
"""

from collections.abc import Callable
from functools import wraps
from typing import Any
from warnings import warn

from ltn import ops

eps = 1e-4


def _check_backend(function: Callable[..., Any]) -> Callable[..., Any]:
    """Validate inputs before native Python arithmetic can mix tensor frameworks."""

    @wraps(function)
    def checked(*args: Any, **kwargs: Any) -> Any:
        ops.check_tensor_backend(args)
        ops.check_tensor_backend(tuple(kwargs.values()))
        return function(*args, **kwargs)

    return checked


@_check_backend
def not_zeros(x: Any) -> Any:
    """Move truth values away from zero without changing their dtype or device."""
    return (1 - eps) * x + eps


@_check_backend
def not_ones(x: Any) -> Any:
    """Move truth values away from one without changing their dtype or device."""
    return (1 - eps) * x


class Not_Std:
    @_check_backend
    def __call__(self, x):
        return 1.0 - x


class Not_Godel:
    @_check_backend
    def __call__(self, x):
        return ops.cast(ops.equal(x, 0), x.dtype)


class And_Min:
    @_check_backend
    def __call__(self, x, y):
        return ops.minimum(x, y)


class And_Prod:
    def __init__(self, stable=True):
        self.stable = stable

    @_check_backend
    def __call__(self, x, y, stable=None):
        stable = self.stable if stable is None else stable
        if stable:
            x, y = not_zeros(x), not_zeros(y)
        return ops.multiply(x, y)


class And_Luk:
    @_check_backend
    def __call__(self, x, y):
        return ops.maximum(x + y - 1.0, 0.0)


class Or_Max:
    @_check_backend
    def __call__(self, x, y):
        return ops.maximum(x, y)


class Or_ProbSum:
    def __init__(self, stable=True):
        self.stable = stable

    @_check_backend
    def __call__(self, x, y, stable=None):
        stable = self.stable if stable is None else stable
        if stable:
            x, y = not_ones(x), not_ones(y)
        return x + y - ops.multiply(x, y)


class Or_Luk:
    @_check_backend
    def __call__(self, x, y):
        return ops.minimum(x + y, 1.0)


class Implies_KleeneDienes:
    @_check_backend
    def __call__(self, x, y):
        return ops.maximum(1.0 - x, y)


class Implies_Godel:
    @_check_backend
    def __call__(self, x, y):
        return ops.where(ops.less_equal(x, y), ops.ones_like(x), y)


class Implies_Reichenbach:
    def __init__(self, stable=True):
        self.stable = stable

    @_check_backend
    def __call__(self, x, y, stable=None):
        stable = self.stable if stable is None else stable
        if stable:
            x, y = not_zeros(x), not_ones(y)
        return 1.0 - x + ops.multiply(x, y)


class Implies_Goguen:
    def __init__(self, stable=True):
        self.stable = stable

    @_check_backend
    def __call__(self, x, y, stable=None):
        stable = self.stable if stable is None else stable
        if stable:
            x = not_zeros(x)
        return ops.where(ops.less_equal(x, y), ops.ones_like(x), ops.divide(y, x))


class Implies_Luk:
    @_check_backend
    def __call__(self, x, y):
        return ops.minimum(1.0 - x + y, 1.0)


class Equiv:
    """Returns an operator that computes: And(Implies(x,y),Implies(y,x))"""

    def __init__(self, and_op, implies_op):
        self.and_op = and_op
        self.implies_op = implies_op

    @_check_backend
    def __call__(self, x, y):
        return self.and_op(self.implies_op(x, y), self.implies_op(y, x))


def _broadcast_mask(xs: Any, mask: Any) -> Any:
    """Count every selected element, including dimensions introduced by broadcasting."""
    return ops.cast(mask, ops.bool) & ops.ones_like(xs, dtype=ops.bool)


def _masked_mean(xs: Any, axis: Any, keepdims: bool, mask: Any) -> tuple[Any, Any]:
    xs = ops.convert_to_tensor(xs)
    mask = _broadcast_mask(xs, mask)
    # Even the count overflows float16 when a guard selects 65,536 entries.
    dtype = xs.dtype
    half = dtype in (ops.float16, ops.bfloat16)
    if half:
        xs = ops.cast(xs, ops.float32)
    count = ops.reduce_sum(ops.cast(mask, xs.dtype), axis=axis, keepdims=keepdims)
    total = ops.reduce_sum(ops.where(mask, xs, 0.0), axis=axis, keepdims=keepdims)
    mean = ops.divide_no_nan(total, count)
    return (ops.cast(mean, dtype) if half else mean), count


def _masked_power_mean(xs: Any, p: float, axis: Any, keepdims: bool, mask: Any) -> Any:
    mask = _broadcast_mask(xs, mask)
    # Mask before powering as well: fractional powers can have infinite derivatives at
    # excluded zeros even when their contribution to the subsequent sum is zero.
    xs = ops.where(mask, xs, 1.0)
    mean, count = _masked_mean(ops.pow(xs, p), axis, keepdims, mask)
    # The root derivative is infinite at zero. Empty guards must receive a harmless input
    # before the root, not merely have its result hidden by a subsequent where operation.
    result = ops.pow(ops.where(count > 0, mean, 1.0), 1 / p)
    return ops.where(count > 0, result, 0.0)


def _power_mean(
    xs: Any, p: Any, axis: Any, keepdims: bool, stable: bool, mask: Any, *, error: bool
) -> Any:
    # Widen before stabilization and powering. In float16, eps**2 is zero and
    # 1 - eps is one, which can make the gradient of the root infinite.
    if not ops.is_tensor(xs):  # Keep TensorFlow ragged tensors intact.
        xs = ops.convert_to_tensor(xs)
    dtype = xs.dtype
    half = dtype in (ops.float16, ops.bfloat16)
    if half:
        xs = ops.cast(xs, ops.float32)
        if getattr(p, "dtype", None) in (ops.float16, ops.bfloat16):
            p = ops.cast(p, ops.float32)
    if stable:
        xs = not_ones(xs) if error else not_zeros(xs)
    if error:
        xs = 1.0 - xs
    if mask is None:
        mean = ops.pow(ops.reduce_mean(ops.pow(xs, p), axis=axis, keepdims=keepdims), 1 / p)
    else:
        mean = _masked_power_mean(xs, p, axis, keepdims, mask)
    result = 1.0 - mean if error else mean
    return ops.cast(result, dtype) if half else result


class Aggreg_Min:
    supports_mask = True

    @_check_backend
    def __call__(self, xs, axis=None, keepdims=False, *, mask=None):
        if mask is not None:
            xs = ops.where(_broadcast_mask(xs, mask), xs, float("inf"))
        return ops.reduce_min(xs, axis=axis, keepdims=keepdims)


class Aggreg_Max:
    supports_mask = True

    @_check_backend
    def __call__(self, xs, axis=None, keepdims=False, *, mask=None):
        if mask is not None:
            xs = ops.where(_broadcast_mask(xs, mask), xs, -float("inf"))
        return ops.reduce_max(xs, axis=axis, keepdims=keepdims)


class Aggreg_Mean:
    supports_mask = True

    @_check_backend
    def __call__(self, xs, axis=None, keepdims=False, *, mask=None):
        if mask is not None:
            return _masked_mean(xs, axis, keepdims, mask)[0]
        return ops.reduce_mean(xs, axis=axis, keepdims=keepdims)


class Aggreg_pMean:
    supports_mask = True

    def __init__(self, p=2, stable=True):
        self.p = p
        self.stable = stable

    @_check_backend
    def __call__(self, xs, axis=None, keepdims=False, p=None, stable=None, *, mask=None):
        p = self.p if p is None else p
        stable = self.stable if stable is None else stable
        return _power_mean(xs, p, axis, keepdims, stable, mask, error=False)


class Aggreg_pMeanError:
    supports_mask = True

    def __init__(self, p=2, stable=True):
        self.p = p
        self.stable = stable

    @_check_backend
    def __call__(self, xs, axis=None, keepdims=False, p=None, stable=None, *, mask=None):
        p = self.p if p is None else p
        stable = self.stable if stable is None else stable
        return _power_mean(xs, p, axis, keepdims, stable, mask, error=True)


class Aggreg_Prod:
    supports_mask = True

    @_check_backend
    def __call__(self, xs, axis=None, keepdims=False, *, mask=None):
        if mask is not None:
            xs = ops.where(_broadcast_mask(xs, mask), xs, 1.0)
        return ops.reduce_prod(xs, axis=axis, keepdims=keepdims)


class Aggreg_LogProd:
    supports_mask = True

    def __init__(self, stable=True):
        warn(
            "`Aggreg_LogProd` outputs values out of the truth value range [0,1]. "
            "Its usage with other connectives could be compromised. "
            "Use it carefully.",
            UserWarning,
            stacklevel=2,
        )
        self.stable = stable

    @_check_backend
    def __call__(self, xs, stable=None, axis=None, keepdims=False, *, mask=None):
        stable = self.stable if stable is None else stable
        if stable:
            xs = not_zeros(xs)
        if mask is not None:
            # Replace masked zeros before taking their logarithm, keeping gradients finite.
            xs = ops.where(_broadcast_mask(xs, mask), xs, 1.0)
        return ops.reduce_sum(ops.log(xs), axis=axis, keepdims=keepdims)


Aggreg_SumLog = Aggreg_LogProd
