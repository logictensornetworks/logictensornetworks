"""log-LTN: grounding formulas with log truth degrees.

See Badreddine et al., "logLTN: Differentiable Fuzzy Logic in the Logarithm Space"
(https://arxiv.org/abs/2306.14546). Formulas are best written in negation normal form, with
negations only on predicates (`Predicate.nlog`); `fuzzy_ops.Not_Std` negates other formulas.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ltn import core, fuzzy_ops, nn, ops


class LogFormula(core.Expression):
    """A formula grounded with log truth degrees, in (-inf, 0]."""

    def _copy(self) -> LogFormula:
        return LogFormula(self.tensor, self.free_vars.copy())

    def sat(self) -> core.Formula:
        """The truth degrees, in [0, 1]."""
        return core.Formula(ops.exp(self.tensor), self.free_vars.copy())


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
            self._check_terms(inputs)
            expr = self._log_model(inputs, *args, **kwargs)
        else:
            expr = self(inputs, *args, **kwargs)
            expr.tensor = ops.log(fuzzy_ops.not_zeros(expr.tensor))
        return LogFormula(expr.tensor, expr.free_vars)

    def nlog(self, inputs: core.Term | list[core.Term], *args: Any, **kwargs: Any) -> LogFormula:
        """log(1 - P(inputs)): the log truth degrees of the negated predicate."""
        if self._nlog_model is not None:
            self._check_terms(inputs)
            expr = self._nlog_model(inputs, *args, **kwargs)
        else:
            expr = self(inputs, *args, **kwargs)
            expr.tensor = ops.log1p(-fuzzy_ops.not_ones(expr.tensor))
        return LogFormula(expr.tensor, expr.free_vars)


def _nlog_sigmoid(logits: Any) -> Any:
    """Use log(sigmoid(-z)) to avoid cancellation for large negative logits."""
    return ops.log_sigmoid(-logits)


def _nlog_softmax(logits: Any) -> Any:
    """log(1 - softmax(z)_i), stably, on the last axis.

    At most one class has log probability above -0.5. Its complement equals
    sigmoid(logsumexp(other logits) - z_i), even if its own probability
    rounds to one. For the other classes log1p is accurate.
    """
    # Even centered exponentials can overflow a float16 sum on large class sets.
    dtype = logits.dtype
    if dtype == ops.float16:
        logits = ops.cast(logits, ops.float32)
    log_probs = ops.log_softmax(logits)
    small = ops.logical_not(log_probs > -0.5)
    log_small = ops.where(small, log_probs, -np.inf)

    # Center the other logits before subtracting the winner. Subtracting a very
    # large winner first can round distinct alternatives to the same value.
    others = ops.where(small, logits, -np.inf)
    shift = ops.stop_gradient(ops.reduce_max(others, axis=-1, keepdims=True))
    has_others = ops.is_finite(shift)
    # When all alternatives are masked, avoid -inf - (-inf) in the unused branch.
    shift = ops.where(has_others, shift, 0.0)
    centered = ops.where(has_others, others - shift, 0.0)
    # Subtract the common offset before adding the logsumexp correction.
    gap = (shift - logits) + ops.reduce_logsumexp(centered, axis=-1, keepdims=True)
    # With a single class the complement is zero, independent of the logit.
    log_complement = ops.where(has_others, ops.log_sigmoid(gap), -np.inf)
    result = ops.where(small, ops.log1p(-ops.exp(log_small)), log_complement)
    return ops.cast(result, dtype)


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
