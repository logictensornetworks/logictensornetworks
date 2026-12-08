"""TensorFlow graph and optimizer handling for parser groundings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import tensorflow as tf

if TYPE_CHECKING:
    from ltn.parser.grounding import Grounding
    from ltn.parser.tree import Statement


def train(
    grounding: Grounding,
    steps: int,
    optimizer: tf.keras.optimizers.Optimizer | None,
    reuse_graph: bool,
    statements: list[Statement],
) -> float:
    """Maximize satisfaction, retaining the traced step and optimizer when requested."""
    kept_step, kept_optimizer, kept_statements = getattr(
        grounding, "_kept_step", (None, None, None)
    )
    key = tuple(statements)
    if reuse_graph and key == kept_statements:
        optimizer = optimizer or kept_optimizer
    optimizer = optimizer or tf.keras.optimizers.Adam(0.01)

    @tf.function
    def step() -> tf.Tensor:
        with tf.GradientTape() as tape:
            sat = grounding.sat(statements, tape=tape, training=True)
            loss = 1.0 - sat
        # A custom model may create its weights only during the forward pass.
        params = grounding.trainable_variables
        grads = tape.gradient(loss, params)
        pairs = [(g, p) for g, p in zip(grads, params, strict=True) if g is not None]
        if pairs:
            optimizer.apply_gradients(pairs)
        return sat

    if reuse_graph and optimizer is kept_optimizer and key == kept_statements:
        step = kept_step
    for _ in range(steps):
        sat = step()
    if reuse_graph:
        grounding._kept_step = step, optimizer, key
    return float(sat)


def refute(
    grounding: Grounding,
    formula: object,
    q: float,
    steps: int,
    alpha: float,
    beta: float,
    optimizer: tf.keras.optimizers.Optimizer | None,
) -> tuple[float, float]:
    """Optimize the refutation objective in inference mode and return final truth values."""
    optimizer = optimizer or tf.keras.optimizers.Adam(0.01)

    @tf.function
    def step() -> tuple[tf.Tensor, tf.Tensor]:
        with tf.GradientTape() as tape:
            sat_kb = grounding.sat(tape=tape)
            truth = grounding.evaluate(formula, tape=tape).tensor
            loss = truth + tf.keras.activations.elu(beta * (q - sat_kb), alpha=alpha)
        params = grounding.trainable_variables
        grads = tape.gradient(loss, params)
        pairs = [(g, p) for g, p in zip(grads, params, strict=True) if g is not None]
        if pairs:
            optimizer.apply_gradients(pairs)
        return sat_kb, truth

    for _ in range(steps):
        step()
    return float(grounding.sat()), float(grounding.evaluate(formula).tensor)
