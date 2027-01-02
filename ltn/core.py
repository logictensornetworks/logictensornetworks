from __future__ import annotations

import warnings
from collections import abc
from collections.abc import Callable
from typing import Any

from ltn import nn, ops

VarLabel = str
FloatTensorLike = Any


class Expression:
    # Positions kept by a reduction. Singleton domains are still real free variables.
    _kept_axes: tuple[int, ...] = ()
    _is_empty_aggregate = False

    def _without_kept_axes(self) -> Expression:
        """Put the free variables on consecutive axes before composing formulas."""
        if not self._kept_axes:
            return self
        result = self._copy()
        result.tensor = ops.squeeze(self.tensor, axis=self._kept_axes)
        result._kept_axes = ()
        return result

    def _append_kept_axes(self, count: int) -> None:
        """Preserve inherited singleton dimensions after the new formula's axes."""
        if count:
            # Positions are known even if a traced tensor has extra axes of unknown rank.
            start = len(self.free_vars) + len(self._kept_axes)
            for axis in range(start, start + count):
                self.tensor = ops.expand_dims(self.tensor, axis=axis)
            self._kept_axes += tuple(range(start, start + count))

    def __init__(self, tensor: Any, free_vars: list[VarLabel]) -> None:
        ops.check_tensor_backend(tensor)
        self.tensor: Any = tensor
        self.free_vars: list[VarLabel] = free_vars

    def __repr__(self) -> str:
        return f"ltn.{self.__class__.__name__}(tensor={self.tensor}, free_vars={self.free_vars})"

    def _copy(self) -> Expression:
        """Copy the expression but point to the same tensor, for gradient tracking."""
        return Expression(self.tensor, self.free_vars.copy())

    def _get_axis_of_free_var(self, free_var: VarLabel) -> int:
        if free_var not in self.free_vars:
            raise ValueError(f"{free_var} is not a free variable occurring in the expression.")
        axis = self.free_vars.index(free_var)
        for kept in self._kept_axes:
            if kept <= axis:
                axis += 1
        return axis

    def _get_dim_of_free_var(self, free_var: VarLabel) -> Any:
        return ops.shape(self.tensor)[self._get_axis_of_free_var(free_var)]

    def take(self, free_var: VarLabel, indices: int | list[int]) -> Expression:
        """Take elements along the axis that corresponds to `free_var`."""
        # static rank, so that the branching also works when tracing a compiled function
        rank = ops.ndim(ops.convert_to_tensor(indices))
        if rank == 0:
            remaining_free_vars = [v for v in self.free_vars if v != free_var]
        elif rank == 1:
            remaining_free_vars = self.free_vars.copy()
        else:
            raise ValueError("Give a single indice or a list of indices.")
        result = self._copy()
        axis = self._get_axis_of_free_var(free_var)
        result.tensor = ops.gather(self.tensor, indices, axis=axis)
        result._kept_axes = tuple(i - 1 if rank == 0 and i > axis else i for i in self._kept_axes)
        result.free_vars = remaining_free_vars
        return result


class Term(Expression):
    def __init__(self, tensor: Any, free_vars: list[VarLabel]) -> None:
        super().__init__(tensor, free_vars=free_vars)

    def _copy(self) -> Term:
        return Term(self.tensor, self.free_vars.copy())


class Formula(Expression):
    def __init__(self, tensor: Any, free_vars: list[VarLabel]) -> None:
        super().__init__(tensor, free_vars=free_vars)

    def _copy(self) -> Formula:
        result = Formula(self.tensor, self.free_vars.copy())
        result._kept_axes = self._kept_axes
        result._is_empty_aggregate = self._is_empty_aggregate
        return result


class Variable(Term):
    def __init__(self, label: VarLabel, values: FloatTensorLike) -> None:
        for reserved in ["diag", "_flat"]:
            if label.startswith(reserved):
                raise ValueError(f"Labels starting with {reserved} are reserved.")
        try:
            tensor = ops.constant(values, dtype=ops.float32)
        except TypeError:
            tensor = ops.convert_to_tensor(ops.cast(values, ops.float32), dtype=ops.float32)
        if len(tensor.shape) == 0:
            raise ValueError(
                "LTN Variables must be list of values. The given values are not iterable."
            )
        if len(tensor.shape) == 1:  # ensure feature dims
            tensor = tensor[:, ops.newaxis]
        free_vars = [label]
        super().__init__(tensor, free_vars=free_vars)
        self.label: VarLabel = label
        self.locked_diag_label: str | None = None
        self._diag_group: object | None = None
        self._locked_diag_group: object | None = None

    def __repr__(self) -> str:
        return (
            f"ltn.{self.__class__.__name__}(label={self.label}, tensor={self.tensor}, "
            f"free_vars={self.free_vars})"
        )

    @classmethod
    def from_constants(
        cls: Variable,
        label: VarLabel,
        constants: list[Constant],
        tape: Any | None = None,
    ) -> Variable:
        ops.check_gradient_context(tape)
        dump_values = [0.0]
        variable = cls(label, dump_values)
        variable.tensor = ops.stack(as_tensors(constants))
        return variable


class Constant(Term):
    def __init__(self, value: FloatTensorLike, trainable: bool) -> None:
        self._trainable = trainable
        try:
            tensor = ops.constant(value, dtype=ops.float32)
        except TypeError:
            tensor = ops.convert_to_tensor(ops.cast(value, ops.float32), dtype=ops.float32)
        if len(tensor.shape) == 0:  # ensure feature dims
            tensor = tensor[ops.newaxis]
        if self._trainable:
            # create the variable last: indexing a variable returns a tensor, which cannot be
            # trained
            tensor = ops.variable(tensor, trainable=True)
        free_vars = []
        super().__init__(tensor, free_vars=free_vars)

    def __repr__(self) -> str:
        return (
            f"ltn.{self.__class__.__name__}(tensor={self.tensor}, trainable={self._trainable}, "
            f"free_vars={self.free_vars})"
        )


class Proposition(Formula):
    def __init__(self, truth_value: float, trainable: bool) -> None:
        try:
            in_range = 0 <= float(truth_value) <= 1
        except (TypeError, ValueError):
            in_range = False
        if not in_range:
            raise ValueError("The truth value of a proposition should be a float in [0,1].")
        self._trainable = trainable
        if self._trainable:
            tensor = ops.variable(
                truth_value,
                trainable=True,
                constraint=lambda x: ops.clip_by_value(x, 0.0, 1.0),
                dtype=ops.float32,
            )
        else:
            tensor = ops.constant(truth_value, dtype=ops.float32)
        free_vars = []
        super().__init__(tensor, free_vars=free_vars)

    def __repr__(self) -> str:
        return (
            f"ltn.{self.__class__.__name__}(tensor={self.tensor}, trainable={self._trainable}, "
            f"free_vars={self.free_vars})"
        )


def _flatten_free_dims(exprs: list[Expression], in_place: bool = False) -> list[Expression]:
    if not in_place:
        exprs = [expr._copy() for expr in exprs]
    for expr in exprs:
        non_var_shape = expr.tensor.shape[len(expr.free_vars) :]
        expr.tensor = ops.reshape(expr.tensor, shape=ops.concat([[-1], non_var_shape], axis=0))
        expr.free_vars = ["_flat_" + "_".join(expr.free_vars)]
    return exprs


class _Model:
    def __init__(self, model: Any, with_feature_dims: bool) -> None:
        nn.validate_model(model)
        self.model: Any = model
        self.with_feature_dims: bool = with_feature_dims

    def __call__(self, inputs: Term | list[Term], *args: Any, **kwargs: Any) -> Expression:
        if not isinstance(inputs, (list, tuple)):
            inputs = [inputs]
            flat_inputs = _flatten_free_dims(inputs)
            t_outputs = nn.call_model(self.model, flat_inputs[0].tensor, *args, **kwargs)
        else:
            inputs = broadcast_exprs(inputs)
            flat_inputs = _flatten_free_dims(inputs)
            t_outputs = nn.call_model(self.model, as_tensors(flat_inputs), *args, **kwargs)
        ops.check_tensor_backend(t_outputs)
        free_dims = ops.cast(ops.shape(inputs[0].tensor)[: len(inputs[0].free_vars)], ops.int32)
        if self.with_feature_dims:
            t_outputs = ops.reshape(
                t_outputs, ops.concat([free_dims, ops.shape(t_outputs)[1:]], axis=0)
            )
        else:
            t_outputs = ops.reshape(t_outputs, free_dims)
        t_outputs = ops.cast(t_outputs, ops.float32)
        outputs = Expression(t_outputs, inputs[0].free_vars)
        return outputs

    @property
    def trainable_variables(self) -> list[Any]:
        variables = nn.trainable_variables(self.model)
        if not variables:
            warnings.warn(
                "The 'trainable_variables' attribute returned an empty list. Make sure that "
                "the model weights have been initialized, for example by calling it a first time.",
                stacklevel=2,
            )
        return variables


class Predicate(_Model):
    def __init__(self, model: Any) -> None:
        super().__init__(model, with_feature_dims=False)

    def __call__(self, inputs: Term | list[Term], *args: Any, **kwargs: Any) -> Formula:
        if not isinstance(inputs, (list, tuple)):
            if not isinstance(inputs, Term):
                raise TypeError(
                    f"The input to a LTN Predicate should be instances of {Term}. "
                    f"Got an instance of {type(inputs)} instead."
                )
        else:
            for x in inputs:
                if not isinstance(x, Term):
                    raise TypeError(
                        f"The input to a LTN Predicate should be instances of {Term}. "
                        f"Got an instance of {type(x)} instead."
                    )
        call = self.model if isinstance(self.model, _LogitsActivation) else super().__call__
        expr = call(inputs, *args, **kwargs)
        wff = Formula(expr.tensor, expr.free_vars)
        return wff

    @property
    def trainable_variables(self) -> list[Any]:
        if isinstance(self.model, _LogitsActivation):
            return []
        return super().trainable_variables

    @classmethod
    def Sigmoid(cls) -> Predicate:
        """Weightless predicate: the sigmoid of a term of logits, for independent classes.

        Called as `P([logits, class_index])`, like `Softmax`, or as `P(logits)` when the logits
        term has one logit per individual (with or without a class axis of size one).
        """
        return cls(_LogitsActivation(ops.sigmoid, index_required=False))

    @classmethod
    def Softmax(cls) -> Predicate:
        """Weightless predicate: the softmax of a term of logits, for exclusive classes.

        The logits come from a `Function`, e.g. `logits = ltn.Function(model)`, and the predicate
        is called as `P([logits(x), class_index])`. Computing `scores = logits(x)` once and reusing
        it for several classes or formulas runs the model once per individual.

        The logits term has one class axis after its free variables. The class index is a term
        with one integer per individual, in [0, number of classes):
        - a `Constant` selects the same class for every individual;
        - a `Variable` with its own label selects each of its classes for every individual
          (the result has the free variables of the logits, then the label of the index);
        - a `Variable` diagonally quantified with a variable of the logits (`ltn.diag`) selects
          one class per individual of that variable, e.g. the label of each sample.
        """
        return cls(_LogitsActivation(ops.softmax, index_required=True))

    @classmethod
    def FromLogits(
        cls,
        logits_model: Any,
        activation_function: str,
        with_class_indexing: bool = True,
    ) -> Predicate:
        """Predicate whose truth degrees are the sigmoid or softmax of the logits of a model.

        A classifier of individuals `x` into n classes usually outputs n logits. With class
        indexing, the predicate is called as `P([x, class_index])` and returns the truth degree of
        that class. Without it (sigmoid only), it is called as `P(x)` and the model outputs one
        logit per individual.

        Args:
            logits_model: Model that outputs logits. Like the model of a `Predicate`, it is
                called with a tensor for a single input, `logits_model(x)`, and with a list for
                several, `logits_model([x, y])`. With class indexing, the class indices are not
                passed to it.
            activation_function: "sigmoid" (independent classes) or "softmax" (exclusive classes).
            with_class_indexing: Whether the last input of the predicate indexes the classes.
                Softmax requires it.

        Raises:
            ValueError: The activation function is not "sigmoid" or "softmax", or softmax is used
                without class indexing.
        """
        activations = {"sigmoid": ops.sigmoid, "softmax": ops.softmax}
        if activation_function not in activations:
            raise ValueError(
                'Computation from logits is implemented only for "sigmoid" or "softmax".'
            )
        if activation_function == "softmax" and not with_class_indexing:
            raise ValueError(
                "A softmax predicate is always called with a class index, `P([x, class_index])`: "
                "use with_class_indexing=True, or a sigmoid for a predicate without classes."
            )
        model = nn.FromLogitsModel(
            logits_model,
            activations[activation_function],
            with_class_indexing,
            name=f"{activation_function}_tf_model",
        )
        predicate = cls(model)
        predicate.logits_model = logits_model
        return predicate

    @classmethod
    def MLP(cls: Predicate, input_shapes, hidden_layer_sizes=(16, 16)) -> Predicate:
        return cls(nn.MLP(input_shapes, hidden_layer_sizes=hidden_layer_sizes))

    @classmethod
    def Lambda(cls: Predicate, lambda_operator: Callable) -> Predicate:
        model = nn.LambdaModel(lambda_operator)
        return cls(model)


class Function(_Model):
    def __init__(self, model: Any) -> None:
        super().__init__(model, with_feature_dims=True)

    def __call__(self, inputs: Term | list[Term], *args: Any, **kwargs: Any) -> Term:
        if not isinstance(inputs, (list, tuple)):
            if not isinstance(inputs, Term):
                raise TypeError(
                    f"The input to a LTN Function should be instances of {Term}. "
                    f"Got an instance of {type(inputs)} instead."
                )
        else:
            for x in inputs:
                if not isinstance(x, Term):
                    raise TypeError(
                        f"The input to a LTN Function should be instances of {Term}. "
                        f"Got an instance of {type(x)} instead."
                    )
        expr = super().__call__(inputs, *args, **kwargs)
        term = Term(expr.tensor, expr.free_vars)
        return term

    @classmethod
    def MLP(cls: Function, input_shapes, output_shape, hidden_layer_sizes=(16, 16)) -> Function:
        return cls(nn.MLP(input_shapes, output_shape, hidden_layer_sizes=hidden_layer_sizes))

    @classmethod
    def Lambda(cls: Function, lambda_operator: Callable) -> Function:
        model = nn.LambdaModel(lambda_operator)
        return cls(model)


def _diag_member(label: str) -> str:
    # Escape the separator and the escape character: (a_b, c) differs from (a, b_c).
    return label.replace("%", "%25").replace("_", "%5F")


def _axis_members(axis: str) -> set[str]:
    """Return the escaped labels represented by a Cartesian or diagonal axis."""
    if axis.startswith(("diag_", "diaglock_")):
        return set(axis.split("_")[1:])
    return {_diag_member(axis)}


def diag(*variables: Variable) -> list[Variable]:
    for var in variables:
        if var.free_vars[0].startswith("diag_"):
            raise ValueError(
                "Trying to diag a variable that is already temporarily " + f"diagged: {var.label}."
            )
    diag_label = "diag_" + "_".join(_diag_member(var.label) for var in variables)
    for var in variables:
        var.free_vars = [diag_label]
        # The tuple identifies this pairing even if another group has the same labels.
        var._diag_group = variables
    return variables


def undiag(*variables: Variable) -> list[Variable]:
    """Restore every member of each temporary pairing, including omitted partners."""
    for var in variables:
        group = var._diag_group
        # Only temporary pairings store their members. Locks keep their identity token.
        if isinstance(group, tuple):
            for partner in group:
                partner.free_vars = [partner.locked_diag_label or partner.label]
                partner._diag_group = partner._locked_diag_group
    return variables


def diag_lock(*variables: Variable) -> list[Variable]:
    """In place"""
    for var in variables:
        if var.free_vars[0].startswith("diag"):
            raise ValueError(
                "Trying to diaglock a variable that is temporarily diagged: "
                + f"{var.label}.\nCall `diag_lock` on variables when they are undiagged."
            )
    diag_label = "diaglock_" + "_".join(_diag_member(var.label) for var in variables)
    group = object()
    for var in variables:
        var.locked_diag_label = diag_label
        var._locked_diag_group = var._diag_group = group
        var.free_vars = [var.locked_diag_label]


def as_tensors(expressions: abc.Sequence[Expression]) -> list[Any]:
    return [expr.tensor for expr in expressions]


def _align_formula_devices(wffs: abc.Sequence[Formula]) -> list[Formula]:
    """Copy formulas, aligning fixed scalar truths before their dimensions expand."""
    if all(wff.free_vars for wff in wffs):
        # A domain axis rules out a fixed scalar, including singleton domains.
        return [wff._copy() for wff in wffs]
    tensors = ops.align_scalar_devices(as_tensors(wffs))
    # _copy keeps the class of each formula, e.g. the LogFormula of ltn.log
    aligned = [wff._copy() for wff in wffs]
    for wff, tensor in zip(aligned, tensors, strict=True):
        wff.tensor = tensor
    return aligned


def broadcast_exprs(exprs: list[Expression], in_place: bool = False) -> list[Expression]:
    if exprs and all(
        expr.free_vars == exprs[0].free_vars and ops.is_tensor(expr.tensor) for expr in exprs
    ):
        return exprs if in_place else [expr._copy() for expr in exprs]
    # measure dimensions for each free variable
    free_var_to_dim = {}
    for expr in exprs:
        for free_var in expr.free_vars:
            free_var_to_dim[free_var] = expr._get_dim_of_free_var(free_var)
    free_vars = list(free_var_to_dim.keys())
    # broadcast
    if not in_place:
        exprs = [expr._copy() for expr in exprs]
    for expr in exprs:
        free_vars_in_arg = list(expr.free_vars)
        free_vars_not_in_arg = list(set(free_vars).difference(free_vars_in_arg))
        for new_free_var in free_vars_not_in_arg:
            new_idx = len(free_vars_in_arg) + len(expr._kept_axes)
            expr.tensor = ops.expand_dims(expr.tensor, axis=new_idx)
            expr.tensor = ops.repeat(expr.tensor, free_var_to_dim[new_free_var], axis=new_idx)
            free_vars_in_arg.append(new_free_var)
        expr.free_vars = free_vars_in_arg
        transpose_free_vars(expr, free_vars, in_place=True)
    return exprs


class Wrapper_Connective:
    formula_class = Formula

    def __init__(self, connective_op: Callable) -> None:
        self.connective_op = connective_op

    def __call__(self, *wffs: Formula, **kwargs: Any) -> Formula:
        wffs = list(wffs)
        kept = 0
        for i, x in enumerate(wffs):
            if isinstance(x, self.formula_class):
                kept = max(kept, len(x._kept_axes))
                wffs[i] = x._without_kept_axes()
            else:
                raise TypeError(
                    f"The operands of this connective should be instances of {self.formula_class}. "
                    f"Got an instance of {type(x)} instead."
                )
        wffs = broadcast_exprs(_align_formula_devices(wffs), in_place=True)
        try:
            t_result = self.connective_op(*as_tensors(wffs), **kwargs)
        except ops.shape_error as err:
            shapes = ", ".join(str(wff.tensor.shape) for wff in wffs)
            free_vars = ", ".join(str(wff.free_vars) for wff in wffs)
            raise ValueError(
                f"Could not connect formulas with shapes [{shapes}] "
                f"and free variables [{free_vars}]."
            ) from err
        result = self.formula_class(t_result, wffs[0].free_vars)
        if wffs[0]._is_empty_aggregate:
            result._is_empty_aggregate = all(wff._is_empty_aggregate for wff in wffs)
        result._append_kept_axes(kept)
        return result


def _broadcast_masked_values(
    body: Any, mask: Any, body_vars: int, mask_vars: int
) -> tuple[Any, Any]:
    """Keep the shared variable axes first and broadcast trailing dimensions independently."""
    # The body already starts with the mask's variables. Insert singleton axes after
    # those variables, so a column mask [x, 1] cannot turn a vector [x] into [x, x].
    body_rank, mask_rank = ops.ndim(body), ops.ndim(mask)
    if body_vars == mask_vars and body_rank is not None and body_rank == mask_rank:
        shape = getattr(body, "shape", None)
        if shape is not None and None not in shape and shape == mask.shape:
            return body, mask
    if body_rank is None or mask_rank is None:
        target = ops.maximum(ops.rank(body), ops.rank(mask) + body_vars - mask_vars)

        def pad(value: Any, start: int) -> Any:
            shape = ops.shape(value)
            ones = ops.ones([target - ops.rank(value)], dtype=ops.int32)
            return ops.reshape(value, ops.concat([shape[:start], ones, shape[start:]], axis=0))

        body, mask = pad(body, body_vars), pad(mask, mask_vars)
    else:
        target = max(body_rank, mask_rank + body_vars - mask_vars)
        for _ in range(target - body_rank):
            body = ops.expand_dims(body, axis=body_vars)
        for _ in range(target - mask_rank):
            mask = ops.expand_dims(mask, axis=mask_vars)
    mask = ops.logical_and(ops.ones_like(body, dtype=ops.bool), mask)
    # Custom reducers need both tensors expanded to the same shape.
    return ops.broadcast_to(body, ops.shape(mask)), mask


class Wrapper_Quantifier:
    formula_class = Formula
    # truth value of a quantifier over an empty domain
    empty_semantics = {"forall": 1.0, "exists": 0.0}

    def __init__(self, aggreg_op: Callable, semantics: str) -> None:
        self.aggreg_op = aggreg_op
        if semantics not in ["forall", "exists"]:
            raise ValueError('The semantics for the quantifier should be "forall" or "exists".')
        self.semantics = semantics

    def __call__(
        self,
        variables: list[Variable] | Variable,
        wff: Formula,
        mask: Formula | None = None,
        **kwargs: Any,
    ) -> Formula:
        variables = [variables] if not isinstance(variables, (list, tuple)) else variables
        if not variables and mask is None and isinstance(wff, self.formula_class):
            return wff._copy()
        try:
            return self._quantify(variables, wff, mask, **kwargs)
        except Exception:
            # Invalid guards and failed reductions must also release temporary pairs.
            undiag(*(v for v in variables if isinstance(v, Variable)))
            raise

    def _quantify(
        self, variables: abc.Sequence[Variable], wff: Formula, mask: Formula | None, **kwargs: Any
    ) -> Formula:
        for x in variables:
            if not isinstance(x, Variable):
                raise TypeError(
                    f"The quantified variables should be instances of {Variable}. "
                    f"Got an instance of {type(x)} instead."
                )
        if isinstance(wff, self.formula_class):
            kept = len(wff._kept_axes)
            wff = wff._without_kept_axes()
        else:
            raise TypeError(
                f"The quantified expression should be an instance of {self.formula_class}. "
                f"Got an instance of {type(wff)} instead."
            )
        axes = set(wff.free_vars)
        if isinstance(mask, Formula):
            axes.update(mask.free_vars)
        has_diagonal = any(axis.startswith(("diag_", "diaglock_")) for axis in axes)
        aggreg_vars = {}
        for var in variables:
            name = var.free_vars[0]
            # A single binder represents its whole pairing, including omitted partners.
            if name != var.label or has_diagonal:
                members = _axis_members(name)
                if any(
                    axis != name and not members.isdisjoint(_axis_members(axis)) for axis in axes
                ):
                    raise ValueError(
                        f"Set the diagonal pairing of {var.label} before computing the formula "
                        "and its mask. Recompute any cached terms after changing the pairing."
                    )
            # Several members share a diagonal axis, but two distinct groups must
            # never overwrite each other's domain under the same member names.
            previous = aggreg_vars.get(name)
            if (
                previous is not None
                and previous is not var
                and (var._diag_group is None or previous._diag_group is not var._diag_group)
            ):
                raise ValueError(f"Different quantified variables share the label {name!r}.")
            aggreg_vars[name] = var

        if mask is not None:
            if isinstance(mask, Formula):
                mask = mask._without_kept_axes()
            else:
                raise TypeError(
                    f"The mask argument should be an instance of {Formula}. "
                    f"Got an instance of {type(mask)} instead."
                )
            wff, mask = wff._copy(), mask._copy()
            wff.tensor, mask.tensor = ops.align_mask_devices(wff.tensor, mask.tensor)
            mask = transpose_free_vars(
                mask,
                new_var_order=[
                    var for var in mask.free_vars if var not in aggreg_vars
                ]  # Keep aggregated dimensions after the mask's remaining free variables.
                + [var for var in mask.free_vars if var in aggreg_vars],
            )
            wff = broadcast_wff_and_mask(wff, mask)

        # A variable absent from both body and guard still ranges over its domain.
        # Broadcast only truth values, never the variables' feature tensors.
        missing = [name for name in aggreg_vars if name not in wff.free_vars]
        if missing:
            wff = wff._copy()
            # Place fixed truth scalars on the domain device before expanding them.
            if ops.ndim(wff.tensor) == 0:
                domains = [aggreg_vars[name].tensor for name in missing]
                wff.tensor = ops.align_scalar_devices([wff.tensor, *domains])[0]
            # Insert the new domains before any trailing dimensions, even if a traced
            # TensorFlow formula has no static rank. Keep shape components integral.
            axis = len(wff.free_vars)
            sizes = ops.stack([ops.shape(aggreg_vars[name].tensor)[0] for name in missing])
            shape = ops.convert_to_tensor(ops.shape(wff.tensor), dtype=sizes.dtype)
            dimensions = ops.concat([shape[:axis], sizes, shape[axis:]], axis=0)
            for name in missing:
                wff.tensor = ops.expand_dims(wff.tensor, axis=len(wff.free_vars))
                wff.free_vars.append(name)
            wff.tensor = ops.broadcast_to(wff.tensor, dimensions)

        aggreg_axes = [wff.free_vars.index(var) for var in aggreg_vars]
        if mask is not None:
            # Recheck placement only if broadcasting a missing domain moved the body.
            dense_mask = mask.tensor
            if missing:
                _, dense_mask = ops.align_mask_devices(wff.tensor, dense_mask)
            dense_mask = ops.cast(dense_mask, ops.bool)
            wff.tensor, dense_mask = _broadcast_masked_values(
                wff.tensor, dense_mask, len(wff.free_vars), len(mask.free_vars)
            )
            if not aggreg_axes:
                # With no binders the guard still selects between each truth and the identity.
                t_result = wff.tensor
            elif getattr(self.aggreg_op, "supports_mask", False):
                t_result = self.aggreg_op(wff.tensor, axis=aggreg_axes, mask=dense_mask, **kwargs)
            else:
                t_result = ops.masked_aggregate(
                    self.aggreg_op, wff.tensor, dense_mask, axis=aggreg_axes, **kwargs
                )
            non_empty = ops.reduce_any(
                dense_mask, axis=aggreg_axes, keepdims=kwargs.get("keepdims", False)
            )
            t_result = ops.where(non_empty, t_result, self.empty_semantics[self.semantics])
        else:
            t_result = self.aggreg_op(wff.tensor, axis=aggreg_axes, **kwargs)
            # On an empty domain, aggregators can return NaN (e.g. the mean of nothing). Replacing
            # it keeps gradients finite: they flow back to an empty tensor, so the NaN never
            # reaches a weight. This avoids a conditional graph branch at every quantifier.
            empty_domain = ops.reduce_any(ops.gather(ops.shape(wff.tensor), aggreg_axes) == 0)
            t_result = ops.where(empty_domain, self.empty_semantics[self.semantics], t_result)
        free_vars_remaining = [var for var in wff.free_vars if var not in aggreg_vars]
        result = self.formula_class(t_result, free_vars_remaining)
        result._is_empty_aggregate = wff._is_empty_aggregate
        if kwargs.get("keepdims", False):
            result._kept_axes = tuple(sorted(aggreg_axes))
        result._append_kept_axes(kept)
        undiag(*variables)
        return result


class Wrapper_Formula_Aggregator:
    formula_class = Formula

    def __init__(self, aggreg_op: Callable) -> None:
        self.aggreg_op = aggreg_op

    def __call__(self, wffs: list[Formula], **kwargs: Any) -> Formula:
        for wff in wffs:
            if not isinstance(wff, self.formula_class):
                raise TypeError(
                    f"The aggregated formulas should be instances of {self.formula_class}. "
                    f"Got an instance of {type(wff)} instead."
                )
            if wff.free_vars:  # list not empty
                raise ValueError("Some formulas still contain free variables.")
        tensors = [wff._without_kept_axes().tensor for wff in wffs]
        # A retained reduction of a column can still have shape (1,). When stacking
        # with a scalar, drop its remaining singleton dimensions, not explicit vectors.
        if any(wff._kept_axes for wff in wffs):
            ranks = [ops.ndim(t) for t in tensors]

            def squeeze_columns() -> list[Any]:
                return [
                    ops.squeeze(t) if wff._kept_axes else t
                    for wff, t in zip(wffs, tensors, strict=True)
                ]

            if 0 in ranks:
                tensors = squeeze_columns()
            elif None in ranks:
                # TensorFlow may only know which siblings are scalar at runtime.
                has_scalar = ops.reduce_any(ops.stack([ops.rank(t) for t in tensors]) == 0)
                tensors = ops.cond(has_scalar, squeeze_columns, lambda: tensors)
        tensors = ops.align_scalar_devices(tensors)
        t_result = self.aggreg_op(ops.stack(tensors), **kwargs)
        result = self.formula_class(t_result, free_vars=[])
        if wffs and wffs[0]._is_empty_aggregate:
            result._is_empty_aggregate = all(wff._is_empty_aggregate for wff in wffs)
        if kwargs.get("keepdims", False) and ops.ndim(t_result) in (None, 1):
            result._kept_axes = (0,)
        return result


def broadcast_wff_and_mask(wff: Formula, mask: Formula) -> Formula:
    """Broadcast the wff to include all vars in mask; put the vars of the mask in the first axes"""
    wff = wff._copy()
    if wff.free_vars == mask.free_vars:
        return wff
    # 1. broadcast wff with vars that are in the mask but not yet in the formula
    mask_vars_not_in_wff = [var for var in mask.free_vars if var not in wff.free_vars]
    for var in mask_vars_not_in_wff:
        new_idx = len(wff.free_vars) + len(wff._kept_axes)
        wff.tensor = ops.expand_dims(wff.tensor, axis=new_idx)
        wff.tensor = ops.repeat(wff.tensor, mask._get_dim_of_free_var(var), axis=new_idx)
        wff.free_vars.append(var)
    # 2. transpose wff so that the masked vars on the first axes
    vars_not_in_mask = [var for var in wff.free_vars if var not in mask.free_vars]
    wff = transpose_free_vars(wff, new_var_order=mask.free_vars + vars_not_in_mask)
    return wff


def transpose_free_vars(
    expr: Expression, new_var_order: list[VarLabel], in_place: bool = False
) -> Expression:
    # A no-op transpose also strips the Parameter type from a frozen Torch scalar.
    if expr.free_vars == new_var_order and ops.is_tensor(expr.tensor):
        return expr if in_place else expr._copy()
    perm = [expr._get_axis_of_free_var(var) for var in new_var_order]
    # Keep retained singleton axes in place while reordering the live variables.
    for axis in expr._kept_axes:
        perm.insert(axis, axis)
    rank = ops.ndim(expr.tensor)
    if rank is None:
        trailing = ops.range(len(perm), ops.rank(expr.tensor))
        perm = ops.concat([ops.constant(perm, dtype=ops.int32), trailing], axis=0)
    else:
        perm.extend(range(len(perm), rank))
    if not in_place:
        expr = expr._copy()
    expr.tensor = ops.transpose(expr.tensor, perm)
    expr.free_vars = new_var_order
    return expr


class _LogitsActivation:
    """The weightless model of `Predicate.Sigmoid` and `Predicate.Softmax`.

    It applies `activation` to the class axis of a term of logits, then selects the class given
    by the index of each individual, without copying the class vector for each index.
    """

    def __init__(self, activation: Callable, index_required: bool) -> None:
        self.activation = activation
        self.index_required = index_required

    def __call__(self, inputs: Term | list[Term]) -> Expression:
        inputs = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        if len(inputs) not in (1, 2):
            raise ValueError(f"Expected logits, or [logits, class_index]. Got {len(inputs)} terms.")
        logits = inputs[0]
        n_free = len(logits.free_vars)
        class_shape = list(logits.tensor.shape)[n_free:]
        if len(inputs) == 1:
            if self.index_required:
                raise ValueError("Softmax needs a class index: call it as P([logits, index]).")
            if class_shape not in ([], [1]):
                raise ValueError(
                    "Without a class index, the logits term must have one logit per individual. "
                    f"Got logits of shape {class_shape} per individual: call P([logits, index])."
                )
            one_logit = ops.reshape(logits.tensor, ops.shape(logits.tensor)[:n_free])
            return Expression(self.activation(one_logit), logits.free_vars)
        if len(class_shape) != 1:
            raise ValueError(
                "The logits term must have one class axis after its free variables. Got logits "
                f"of shape {class_shape} per individual."
            )
        index = inputs[1]
        if list(index.tensor.shape)[len(index.free_vars) :] not in ([], [1]):
            raise ValueError("A class index must be one integer per individual.")
        idx = ops.reshape(index.tensor, ops.shape(index.tensor)[: len(index.free_vars)])
        # arrange the index along the free variables of the logits, then its own ones
        free_vars = logits.free_vars + [v for v in index.free_vars if v not in logits.free_vars]
        missing = [v for v in free_vars if v not in index.free_vars]
        for _ in missing:
            idx = ops.expand_dims(idx, axis=-1)
        order = index.free_vars + missing
        idx = ops.transpose(idx, [order.index(v) for v in free_vars])
        values = self.activation(logits.tensor)
        idx = ops.broadcast_to(
            idx, ops.concat([ops.shape(values)[:n_free], ops.shape(idx)[n_free:]], axis=0)
        )
        return Expression(ops.select_classes(values, idx, batch_dims=n_free), free_vars)
