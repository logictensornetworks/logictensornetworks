"""Eager PyTorch autograd and optimizer handling for parser groundings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import functional

if TYPE_CHECKING:
    from ltn.parser.grounding import Grounding
    from ltn.parser.tree import Statement


def _update(
    grounding: Grounding, loss: torch.Tensor, optimizer: torch.optim.Optimizer | None
) -> torch.optim.Optimizer | None:
    # Collect after the forward pass, including lazy models but excluding explicitly fixed leaves.
    params = grounding.trainable_variables
    if optimizer is None and params:
        optimizer = torch.optim.Adam(params, lr=0.01)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        backward_params = [param for param in params if not torch.nn.parameter.is_lazy(param)]
        if loss.requires_grad and backward_params:
            loss.backward(inputs=backward_params)
            optimizer.step()
            with torch.no_grad():
                for proposition in grounding.propositions.values():
                    if (
                        getattr(proposition, "_trainable", True)
                        and proposition.tensor.requires_grad
                    ):
                        proposition.tensor.clamp_(0.0, 1.0)
    return optimizer


def train(
    grounding: Grounding,
    steps: int,
    optimizer: torch.optim.Optimizer | None,
    reuse_graph: bool,
    statements: list[Statement],
) -> float:
    """Maximize satisfaction eagerly; reuse retains the optimizer rather than a graph."""
    kept_step, kept_optimizer, kept_statements = getattr(
        grounding, "_kept_step", (None, None, None)
    )
    key = tuple(statements)
    if reuse_graph and key == kept_statements:
        optimizer = optimizer or kept_optimizer

    def step() -> tuple[float, torch.optim.Optimizer | None]:
        nonlocal optimizer
        sat = grounding.sat(statements, training=True)
        result = sat.detach().item()
        optimizer = _update(grounding, 1.0 - sat, optimizer)
        return result, optimizer

    if (
        reuse_graph
        and kept_step is not None
        and optimizer is kept_optimizer
        and key == kept_statements
    ):
        step = kept_step
    for _ in range(steps):
        result, optimizer = step()
    if reuse_graph:
        grounding._kept_step = step, optimizer, key
    return result


def refute(
    grounding: Grounding,
    formula: object,
    q: float,
    steps: int,
    alpha: float,
    beta: float,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, float]:
    """Optimize the refutation objective eagerly with models in inference mode."""
    for _ in range(steps):
        sat_kb = grounding.sat()
        truth = grounding.evaluate(formula).tensor
        loss = truth + functional.elu(beta * (q - sat_kb), alpha=alpha)
        optimizer = _update(grounding, loss, optimizer)
    return grounding.sat().detach().item(), grounding.evaluate(formula).tensor.detach().item()
