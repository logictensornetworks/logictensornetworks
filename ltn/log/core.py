"""log-LTN: grounding formulas with log truth degrees.

See Badreddine et al., "logLTN: Differentiable Fuzzy Logic in the Logarithm Space"
(https://arxiv.org/abs/2306.14546). Formulas are best written in negation normal form, with
negations only on predicates (`Predicate.nlog`); `fuzzy_ops.Not_Std` negates other formulas.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from ltn import core, fuzzy_ops, nn, ops
from ltn.log.fuzzy_ops import log1mexp


class LogFormula(core.Expression):
    """A formula grounded with log truth degrees, in (-inf, 0]."""

    def _copy(self) -> LogFormula:
        result = LogFormula(self.tensor, self.free_vars.copy())
        result._kept_axes = self._kept_axes
        result._is_empty_aggregate = self._is_empty_aggregate
        return result

    def sat(self) -> core.Formula:
        """The truth degrees, in [0, 1]."""
        result = core.Formula(ops.exp(self.tensor), self.free_vars.copy())
        result._kept_axes = self._kept_axes
        result._is_empty_aggregate = self._is_empty_aggregate
        return result


class Predicate(core.Predicate):
    """A predicate that can also be grounded in log space, with `log` and `nlog`.

    Calling it directly returns truth degrees in [0, 1], as with `ltn.Predicate`.
    """

    def __init__(self, model: Any) -> None:
        super().__init__(model)
        self._log_model: core._Model | None = None
        self._nlog_model: core._Model | None = None

    @classmethod
    def FromLogits(
        cls,
        logits_model: Any,
        activation_function: str,
        with_class_indexing: bool = True,
    ) -> Predicate:
        """Like `ltn.Predicate.FromLogits`, with `log` and `nlog` computed stably from logits."""
        predicate = super().FromLogits(logits_model, activation_function, with_class_indexing)
        log_activation, nlog_activation = _LOG_ACTIVATIONS[activation_function]
        predicate._log_model, predicate._nlog_model = (
            core._Model(
                nn.FromLogitsModel(
                    logits_model, activation, with_class_indexing, name=f"{name}_tf_model"
                ),
                with_feature_dims=False,
            )
            for activation, name in [
                (log_activation, f"log_{activation_function}"),
                (nlog_activation, f"nlog_{activation_function}"),
            ]
        )
        return predicate

    @classmethod
    def Sigmoid(cls) -> Predicate:
        """Like `ltn.Predicate.Sigmoid`, with `log` and `nlog` computed stably from the logits."""
        predicate = super().Sigmoid()
        predicate._log_model = core._LogitsActivation(ops.log_sigmoid, index_required=False)
        predicate._nlog_model = core._LogitsActivation(_nlog_sigmoid, index_required=False)
        return predicate

    @classmethod
    def Softmax(cls) -> Predicate:
        """Like `ltn.Predicate.Softmax`, with `log` and `nlog` computed stably from the logits."""
        predicate = super().Softmax()
        predicate._log_model = core._LogitsActivation(ops.log_softmax, index_required=True)
        predicate._nlog_model = core._LogitsActivation(_nlog_softmax, index_required=True)
        return predicate

    def log(self, inputs: core.Term | list[core.Term], *args: Any, **kwargs: Any) -> LogFormula:
        """log(P(inputs)): the log truth degrees of the predicate."""
        if self._log_model is not None:
            expr = self._log_model(inputs, *args, **kwargs)
        else:
            expr = self(inputs, *args, **kwargs)
            expr.tensor = ops.log(fuzzy_ops.not_zeros(expr.tensor))
        return LogFormula(expr.tensor, expr.free_vars)

    def nlog(self, inputs: core.Term | list[core.Term], *args: Any, **kwargs: Any) -> LogFormula:
        """log(1 - P(inputs)): the log truth degrees of the negated predicate."""
        if self._nlog_model is not None:
            expr = self._nlog_model(inputs, *args, **kwargs)
        else:
            expr = self(inputs, *args, **kwargs)
            expr.tensor = ops.log1p(-fuzzy_ops.not_ones(expr.tensor))
        return LogFormula(expr.tensor, expr.free_vars)


def _nlog_sigmoid(logits: Any) -> Any:
    """log(1 - sigmoid(z)) = log(sigmoid(z)) - z, which stays finite for large z."""
    return ops.log_sigmoid(logits) - logits


def _nlog_softmax(logits: Any) -> Any:
    """log(1 - softmax(z)_i), stably, on the last axis.

    For a class that is not the largest, softmax(z)_i <= 1/2, so log1mexp(log_softmax(z)_i) is
    accurate. For the largest, 1 - softmax(z)_i = sum_{j != i} exp(z_j) / sum_j exp(z_j).
    """
    log_probs = ops.log_softmax(logits)
    classes = ops.range(ops.shape(logits)[-1], dtype=ops.int64)
    is_max = ops.equal(classes, ops.expand_dims(ops.argmax(logits, axis=-1), axis=-1))
    log_others = ops.reduce_logsumexp(ops.where(is_max, -np.inf, logits), axis=-1, keepdims=True)
    nlog_max = log_others - ops.reduce_logsumexp(logits, axis=-1, keepdims=True)
    # log(1/2) where not selected keeps log1mexp, and its gradient, finite
    nlog_others = log1mexp(ops.where(is_max, -math.log(2.0), log_probs))
    return ops.where(is_max, nlog_max, nlog_others)


_LOG_ACTIVATIONS: dict[str, tuple[Callable, Callable]] = {
    "sigmoid": (ops.log_sigmoid, _nlog_sigmoid),
    "softmax": (ops.log_softmax, _nlog_softmax),
}


class Wrapper_Connective(core.Wrapper_Connective):
    """Connective on log formulas, e.g. `Wrapper_Connective(ltn.log.fuzzy_ops.And_Sum())`."""

    formula_class = LogFormula


class Wrapper_Quantifier(core.Wrapper_Quantifier):
    """Quantifier on log formulas. Over an empty domain, forall is log(1) and exists is log(0)."""

    formula_class = LogFormula
    empty_semantics = {"forall": 0.0, "exists": -np.inf}


class Wrapper_Formula_Aggregator(core.Wrapper_Formula_Aggregator):
    """Aggregator of closed log formulas, e.g. to compute the satisfaction of a knowledge base."""

    formula_class = LogFormula
    empty_value = 0.0  # log(1)
