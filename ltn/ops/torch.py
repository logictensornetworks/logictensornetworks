"""PyTorch primitives used by LTN's shared formula implementation."""

import builtins
import math
import operator
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

Tensor = torch.Tensor
float32, int32, int64, bool = torch.float32, torch.int32, torch.int64, torch.bool
newaxis = None
shape_error = (RuntimeError, IndexError)


def check_tensor_backend(value: Any) -> None:
    """Reject foreign tensors rather than silently detaching them through NumPy."""
    if any(cls.__module__.startswith(("tensorflow.", "keras.")) for cls in type(value).__mro__):
        raise TypeError("A TensorFlow tensor cannot be used with the PyTorch LTN backend.")
    if isinstance(value, (list, tuple)):
        for item in value:
            check_tensor_backend(item)


def convert_to_tensor(value: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Preserve native tensors and their autograd history when converting data."""
    check_tensor_backend(value)
    if isinstance(value, torch.Tensor):
        return value if dtype is None else value.to(dtype=dtype)
    return torch.as_tensor(value, dtype=dtype)


constant = convert_to_tensor


def cast(value: Any, dtype: torch.dtype) -> torch.Tensor:
    """Cast without detaching gradients."""
    return convert_to_tensor(value, dtype=dtype)


def variable(
    value: Any,
    trainable: builtins.bool = True,
    constraint: Callable[[torch.Tensor], torch.Tensor] | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Create an independent native leaf parameter; optimizers apply its constraint."""
    tensor = convert_to_tensor(value, dtype=dtype).detach().clone()
    if trainable:
        tensor = torch.nn.Parameter(tensor)
        tensor._ltn_constraint = constraint
    return tensor


def _apply_constraints(optimizer: torch.optim.Optimizer, args: Any, kwargs: Any) -> None:
    """Project constrained LTN parameters after every optimizer step, as Keras optimizers do."""
    with torch.no_grad():
        for group in optimizer.param_groups:
            for param in group["params"]:
                constraint = getattr(param, "_ltn_constraint", None)
                if constraint is not None:
                    param.copy_(constraint(param))


# Global, like Keras applying `tf.Variable.constraint` in every optimizer; it only acts on
# parameters created by `variable(..., constraint=...)`.
register_optimizer_step_post_hook(_apply_constraints)


def is_trainable(value: Any) -> builtins.bool:
    """Whether a value is a native leaf that an optimizer can update."""
    return isinstance(value, torch.Tensor) and value.requires_grad and value.is_leaf


def _fixed_cpu_tensor(value: torch.Tensor) -> builtins.bool:
    return (
        value.device.type == "cpu"
        and not value.requires_grad
        and not isinstance(value, torch.nn.Parameter)
    )


def align_mask_devices(body: Any, mask: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Align a fixed CPU guard with the body or a CPU literal with its guard."""
    if not isinstance(body, torch.Tensor):
        body = convert_to_tensor(body)
    if not isinstance(mask, torch.Tensor):
        mask = convert_to_tensor(mask)
    if body.device != mask.device:
        if _fixed_cpu_tensor(mask):
            mask = mask.bool().to(device=body.device)
        elif body.ndim == 0 and _fixed_cpu_tensor(body):
            body = body.to(device=mask.device)
    return body, mask


def align_scalar_devices(values: Sequence[Any]) -> list[torch.Tensor]:
    """Place fixed CPU scalars with a common non-CPU logical operand.

    Preserve explicit placement for vectors, parameters (even frozen ones),
    gradient-bearing tensors and mixtures of accelerator devices.
    """
    tensors = [convert_to_tensor(value) for value in values]
    devices = {tensor.device for tensor in tensors if tensor.device.type != "cpu"}
    if len(devices) != 1:
        return tensors
    device = next(iter(devices))
    return [
        tensor.to(device=device) if tensor.ndim == 0 and _fixed_cpu_tensor(tensor) else tensor
        for tensor in tensors
    ]


def to_numpy(value: torch.Tensor) -> np.ndarray:
    """Read a native tensor without retaining its autograd graph."""
    return value.detach().cpu().numpy()


def to_scalar(value: Any) -> float | int | builtins.bool | complex:
    """Read a scalar without retaining its autograd graph."""
    return value.detach().item() if isinstance(value, torch.Tensor) else float(value)


def check_gradient_context(tape: object | None) -> None:
    """PyTorch records autograd directly and does not accept TensorFlow tapes."""
    if tape is not None:
        raise ValueError("The PyTorch backend uses autograd directly; omit tape=.")


def shape(value: Any) -> tuple[int, ...]:
    """Return native eager dimensions."""
    return tuple(convert_to_tensor(value).shape)


def ndim(value: Any) -> int:
    """Return tensor rank."""
    return convert_to_tensor(value).ndim


rank = ndim


def _shape(dimensions: Sequence[int] | torch.Tensor) -> tuple[int, ...]:
    if isinstance(dimensions, torch.Tensor):
        dimensions = dimensions.tolist()
    return tuple(int(d) for d in dimensions)


def reshape(value: Any, shape: Sequence[int] | torch.Tensor) -> torch.Tensor:
    """Reshape without changing autograd connectivity."""
    return convert_to_tensor(value).reshape(_shape(shape))


def stack(values: Sequence[Any], axis: int = 0) -> torch.Tensor:
    """Stack values along an additional dimension."""
    return torch.stack([convert_to_tensor(v) for v in values], dim=axis)


def concat(values: Sequence[Any], axis: int = 0) -> torch.Tensor:
    """Concatenate tensor values or integer shape components."""
    return torch.cat([convert_to_tensor(v) for v in values], dim=axis)


def gather(value: Any, indices: Any, axis: int = 0) -> torch.Tensor:
    """Select scalar or tensor indices with TensorFlow-compatible result dimensions."""
    value = convert_to_tensor(value)
    axis = _axes(value, axis)[0]
    indices = convert_to_tensor(indices, dtype=torch.int64).to(device=value.device)
    selected = torch.index_select(value, axis, indices.reshape(-1))
    return selected.reshape((*value.shape[:axis], *indices.shape, *value.shape[axis + 1 :]))


def expand_dims(value: Any, axis: int) -> torch.Tensor:
    """Insert a singleton dimension."""
    return convert_to_tensor(value).unsqueeze(axis)


def repeat(value: Any, repeats: int | torch.Tensor, axis: int) -> torch.Tensor:
    """Repeat each element along one dimension."""
    return torch.repeat_interleave(convert_to_tensor(value), repeats, dim=axis)


def transpose(value: Any, perm: Sequence[int] | torch.Tensor | None = None) -> torch.Tensor:
    """Permute dimensions, reversing their order when no permutation is given."""
    value = convert_to_tensor(value)
    return value.permute(
        tuple(reversed(builtins.range(value.ndim))) if perm is None else tuple(perm)
    )


def broadcast_to(value: Any, shape: Sequence[int] | torch.Tensor) -> torch.Tensor:
    """Expand dimensions without copying tensor data."""
    return torch.broadcast_to(convert_to_tensor(value), _shape(shape))


def _axes(value: torch.Tensor, axis: int | Sequence[int] | torch.Tensor | None) -> tuple[int, ...]:
    if axis is None:
        return tuple(builtins.range(value.ndim))
    if isinstance(axis, torch.Tensor):
        if axis.ndim > 1:
            raise ValueError("Reduction axes must be a scalar or a vector.")
        axis = axis.tolist()
    try:
        axes = (operator.index(axis),)
    except TypeError:
        axes = tuple(operator.index(a) for a in axis)
    if any(a < -value.ndim or a >= value.ndim for a in axes):
        raise ValueError(f"Axis {axes} is outside a tensor of rank {value.ndim}.")
    normalized = tuple(a % value.ndim for a in axes)
    if len(set(normalized)) != len(normalized):
        raise ValueError("Reduction axes must not contain duplicates.")
    return normalized


def _reduce(
    value: Any,
    axis: int | Sequence[int] | torch.Tensor | None,
    keepdims: builtins.bool,
    operation: Callable[..., torch.Tensor],
) -> torch.Tensor:
    value = convert_to_tensor(value)
    axes = _axes(value, axis)
    if not axes:
        return value
    return operation(value, dim=axes, keepdim=keepdims)


def reduce_sum(
    value: Any,
    axis: int | Sequence[int] | torch.Tensor | None = None,
    keepdims: builtins.bool = False,
) -> torch.Tensor:
    """Sum over the selected dimensions."""
    return _reduce(value, axis, keepdims, torch.sum)


def reduce_mean(
    value: Any,
    axis: int | Sequence[int] | torch.Tensor | None = None,
    keepdims: builtins.bool = False,
) -> torch.Tensor:
    """Average over the selected dimensions."""
    return _reduce(value, axis, keepdims, torch.mean)


def reduce_any(
    value: Any,
    axis: int | Sequence[int] | torch.Tensor | None = None,
    keepdims: builtins.bool = False,
) -> torch.Tensor:
    """Logical disjunction over the selected dimensions."""
    return _reduce(value, axis, keepdims, torch.any)


def reduce_all(
    value: Any,
    axis: int | Sequence[int] | torch.Tensor | None = None,
    keepdims: builtins.bool = False,
) -> torch.Tensor:
    """Logical conjunction over the selected dimensions."""
    return _reduce(value, axis, keepdims, torch.all)


def _extreme(
    value: Any,
    axis: int | Sequence[int] | torch.Tensor | None,
    keepdims: builtins.bool,
    minimum: builtins.bool,
) -> torch.Tensor:
    value = convert_to_tensor(value)
    axes = _axes(value, axis)
    if not axes:
        return value
    if any(value.shape[a] == 0 for a in axes):
        identity = math.inf if minimum else -math.inf
        if not value.dtype.is_floating_point:
            identity = (
                minimum
                if value.dtype == torch.bool
                else (torch.iinfo(value.dtype).max if minimum else torch.iinfo(value.dtype).min)
            )
        result = value.sum(dim=axes, keepdim=keepdims)
        return torch.full_like(result, identity, dtype=value.dtype) + result * 0
    return (torch.amin if minimum else torch.amax)(value, dim=axes, keepdim=keepdims)


def reduce_min(
    value: Any,
    axis: int | Sequence[int] | torch.Tensor | None = None,
    keepdims: builtins.bool = False,
) -> torch.Tensor:
    """Minimum, with a correctly shaped identity for empty reductions."""
    return _extreme(value, axis, keepdims, True)


def reduce_max(
    value: Any,
    axis: int | Sequence[int] | torch.Tensor | None = None,
    keepdims: builtins.bool = False,
) -> torch.Tensor:
    """Maximum, with a correctly shaped identity for empty reductions."""
    return _extreme(value, axis, keepdims, False)


def reduce_prod(
    value: Any,
    axis: int | Sequence[int] | torch.Tensor | None = None,
    keepdims: builtins.bool = False,
) -> torch.Tensor:
    """Product over one or more dimensions, including empty dimensions."""
    value = convert_to_tensor(value)
    for dimension in sorted(_axes(value, axis), reverse=True):
        value = value.prod(dim=dimension, keepdim=keepdims)
    return value


def _pair(left: Any, right: Any) -> tuple[torch.Tensor, torch.Tensor]:
    check_tensor_backend(left)
    check_tensor_backend(right)
    if isinstance(left, torch.Tensor) and not isinstance(right, torch.Tensor):
        right = torch.as_tensor(right, dtype=left.dtype, device=left.device)
    elif isinstance(right, torch.Tensor) and not isinstance(left, torch.Tensor):
        left = torch.as_tensor(left, dtype=right.dtype, device=right.device)
    return convert_to_tensor(left), convert_to_tensor(right)


class _ElementwiseExtremum(torch.autograd.Function):
    """Match TensorFlow's left-operand derivative at ties, including broadcast operands."""

    @staticmethod
    def forward(
        ctx: Any, left: torch.Tensor, right: torch.Tensor, is_minimum: builtins.bool
    ) -> torch.Tensor:
        ctx.save_for_backward(left <= right if is_minimum else left >= right)
        ctx.left_shape, ctx.right_shape = left.shape, right.shape
        return (torch.minimum if is_minimum else torch.maximum)(left, right)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        (choose_left,) = ctx.saved_tensors
        zero = torch.zeros_like(gradient)
        left = torch.where(choose_left, gradient, zero).sum_to_size(ctx.left_shape)
        right = torch.where(choose_left, zero, gradient).sum_to_size(ctx.right_shape)
        return left, right, None


def minimum(left: Any, right: Any) -> torch.Tensor:
    """Elementwise minimum with shared left-operand tie derivatives."""
    return _ElementwiseExtremum.apply(*_pair(left, right), True)


def maximum(left: Any, right: Any) -> torch.Tensor:
    """Elementwise maximum with shared left-operand tie derivatives."""
    return _ElementwiseExtremum.apply(*_pair(left, right), False)


def equal(left: Any, right: Any) -> torch.Tensor:
    """Elementwise equality supporting scalar operands."""
    return torch.eq(*_pair(left, right))


def less_equal(left: Any, right: Any) -> torch.Tensor:
    """Elementwise comparison supporting scalar operands."""
    return torch.le(*_pair(left, right))


def where(condition: Any, left: Any = None, right: Any = None) -> torch.Tensor:
    """Select values or return the indices of true elements."""
    condition = convert_to_tensor(condition, dtype=torch.bool)
    if left is None and right is None:
        return torch.nonzero(condition)
    scalar_branches = not isinstance(left, torch.Tensor) and not isinstance(right, torch.Tensor)
    left, right = _pair(left, right)
    if scalar_branches:
        left, right = left.to(device=condition.device), right.to(device=condition.device)
    return torch.where(condition.to(device=left.device), left, right)


def divide_no_nan(left: Any, right: Any) -> torch.Tensor:
    """Divide with a zero value and gradient wherever the denominator is zero."""
    left, right = _pair(left, right)
    nonzero = right != 0
    safe = torch.where(nonzero, right, torch.ones_like(right))
    return torch.where(nonzero, left / safe, torch.zeros_like(left / safe))


def reduce_logsumexp(
    value: Any,
    axis: int | Sequence[int] | torch.Tensor | None = None,
    keepdims: builtins.bool = False,
) -> torch.Tensor:
    """log(sum(exp(value))) over the selected dimensions, computed stably."""
    return _reduce(value, axis, keepdims, torch.logsumexp)


def squeeze(value: Any, axis: int | Sequence[int] | None = None) -> torch.Tensor:
    """Remove singleton dimensions, all of them when no axis is given."""
    value = convert_to_tensor(value)
    return value.squeeze() if axis is None else value.squeeze(_axes(value, axis))


def softmax(value: Any) -> torch.Tensor:
    """Softmax over the last dimension, like TensorFlow's default."""
    return torch.softmax(convert_to_tensor(value), dim=-1)


def log_softmax(value: Any) -> torch.Tensor:
    """Log-softmax over the last dimension, like TensorFlow's default."""
    return torch.log_softmax(convert_to_tensor(value), dim=-1)


def argmax(value: Any, axis: int) -> torch.Tensor:
    """Index of the largest value along one dimension."""
    return torch.argmax(convert_to_tensor(value), dim=axis)


def select_classes(values: Any, indices: Any, batch_dims: int) -> torch.Tensor:
    """values[b..., indices[b..., e...]]: one class per index, without copying the classes.

    `values` has `batch_dims` axes, then a class axis; `indices` starts with the same axes.
    """
    values = convert_to_tensor(values)
    indices = convert_to_tensor(indices).to(device=values.device, dtype=torch.float64)
    n_classes = values.shape[batch_dims]
    if torch.any(indices != torch.round(indices)) or torch.any(
        (indices < 0) | (indices >= n_classes)
    ):
        raise IndexError(f"Class indices must be integers in [0, {n_classes}).")
    batch_shape = values.shape[:batch_dims]
    rows = torch.arange(math.prod(batch_shape), device=values.device)
    rows = rows.reshape((*batch_shape, *[1] * (indices.ndim - batch_dims)))
    # take reads values as flattened, so its gradient has the shape of values
    return torch.take(values, rows * n_classes + indices.long())


def stop_gradient(value: Any) -> torch.Tensor:
    """The value, without its autograd history."""
    return convert_to_tensor(value).detach()


def random_uniform(
    shape: Sequence[int] | torch.Tensor,
    minval: float = 0.0,
    maxval: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Draw native uniform values."""
    return torch.rand(_shape(shape), dtype=dtype) * (maxval - minval) + minval


def masked_aggregate(
    aggregator: Callable[..., torch.Tensor],
    values: torch.Tensor,
    mask: torch.Tensor,
    axis: int | Sequence[int] | torch.Tensor | None,
    **kwargs: Any,
) -> torch.Tensor:
    """Apply a custom aggregator to each selected row while preserving autograd."""
    axes = _axes(values, axis)
    remaining = [a for a in builtins.range(values.ndim) if a not in axes]
    output_shape = tuple(values.shape[a] for a in remaining)
    rows = math.prod(output_shape)
    columns = math.prod(values.shape[a] for a in axes)
    ordered = values.permute((*remaining, *axes)).reshape(rows, columns)
    masks = (
        torch.broadcast_to(mask, values.shape).permute((*remaining, *axes)).reshape(rows, columns)
    )
    keepdims = kwargs.pop("keepdims", False)
    results = []
    for row, selected in zip(ordered, masks, strict=True):
        subset = row[selected]
        results.append(aggregator(subset, axis=0, **kwargs) if subset.numel() else row.sum() * 0)
    # Keep an autograd connection even when there are no output rows.
    result = torch.stack(results) if results else ordered.sum(dim=1)
    if keepdims:
        output_shape = tuple(
            1 if a in axes else values.shape[a] for a in builtins.range(values.ndim)
        )
    return result.reshape(output_shape)


multiply = torch.multiply
divide = torch.divide
pow = torch.pow
log = torch.log
log1p = torch.log1p
expm1 = torch.expm1
log_sigmoid = torch.nn.functional.logsigmoid
is_finite = torch.isfinite
exp = torch.exp
square = torch.square
sqrt = torch.sqrt
ones_like = torch.ones_like
zeros_like = torch.zeros_like
ones = torch.ones
zeros = torch.zeros
range = torch.arange
logical_not = torch.logical_not
logical_and = torch.logical_and
eye = torch.eye
clip_by_value = torch.clamp
sigmoid = torch.sigmoid
is_tensor = torch.is_tensor
