"""Matched native neural and relational workloads for backend performance comparisons."""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np


def _initial_parameters(rng: np.random.Generator, sizes: list[int]) -> list[np.ndarray]:
    parameters = []
    for inputs, outputs in zip(sizes[:-1], sizes[1:], strict=True):
        parameters.append(
            rng.normal(0.0, 1.0 / np.sqrt(inputs), (inputs, outputs)).astype(np.float32)
        )
        parameters.append(rng.normal(0.0, 0.02, outputs).astype(np.float32))
    return parameters


def _model(native: ModuleType, backend: str, arrays: list[np.ndarray], neural: bool) -> Any:
    """Store kernels as [input, output] in both frameworks, followed by their biases."""
    if backend == "tensorflow":
        concatenate = lambda values: native.concat(values, axis=1)
        elu = native.nn.elu
        sigmoid = native.math.sigmoid
    else:
        concatenate = lambda values: native.cat(values, dim=1)
        elu = native.nn.functional.elu
        sigmoid = native.sigmoid

    def forward(
        inputs: list[Any], parameters: list[Any], observer: Callable[[Any], None] | None
    ) -> Any:
        value = inputs[0] if neural else concatenate(inputs)
        pairs = list(zip(parameters[::2], parameters[1::2], strict=True))
        for index, (kernel, bias) in enumerate(pairs):
            value = native.matmul(value, kernel)
            # Observe the operation itself, before an activation or device copy.
            # Keras may first call this model symbolically while inferring its build state.
            if observer is not None and (backend != "tensorflow" or native.executing_eagerly()):
                observer(value)
            value = value + bias
            if index < len(pairs) - 1:
                value = elu(value)
        if neural:
            probability = sigmoid(value)
            label = inputs[1]
            return label * probability + (1.0 - label) * (1.0 - probability)
        return value

    if backend == "tensorflow":

        class Model(native.keras.Model):
            def __init__(self) -> None:
                super().__init__(name="benchmark_native_model")
                self.matmul_observer = None
                self.coefficients = [
                    self.add_weight(
                        name=f"parameter_{index}",
                        shape=value.shape,
                        dtype=native.float32,
                        initializer=native.keras.initializers.Constant(value),
                        trainable=True,
                    )
                    for index, value in enumerate(arrays)
                ]

            def call(self, inputs: list[Any], training: bool | None = None) -> Any:
                return forward(inputs, self.coefficients, self.matmul_observer)

    else:

        class Model(native.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.matmul_observer = None
                self.coefficients = native.nn.ParameterList(
                    [native.nn.Parameter(native.tensor(value)) for value in arrays]
                )

            def forward(self, inputs: list[Any]) -> Any:
                return forward(inputs, list(self.coefficients), self.matmul_observer)

    return Model()


def build(ltn: ModuleType, native: ModuleType, backend: str, case: dict[str, Any]) -> dict:
    """Build a fixed minibatch or pair-domain workload; evaluation returns scalar satisfaction.

    ``kind`` is ``neural`` or ``relations`` and ``n`` is the number of individuals.
    Neural cases accept ``d``, ``width`` and ``hidden``. Relation cases accept ``d``,
    ``diagonal`` and an optional ``density`` in [0, 1]. Parameters are returned in
    layer order as kernel, bias, with the same kernel orientation on both backends.
    """
    if backend not in ("tensorflow", "torch"):
        raise ValueError(f"Unsupported backend: {backend}")
    kind = case["kind"]
    if kind not in ("neural", "relations"):
        raise ValueError(f"Unsupported native workload: {kind}")
    neural = kind == "neural"
    n, d = int(case["n"]), int(case.get("d", 32 if neural else 8))
    if n < 1 or d < (2 if neural else 1):
        raise ValueError("Workloads require positive n and d, with d >= 2 for neural labels.")
    rng = np.random.default_rng(20261202)
    width, hidden = int(case.get("width", 128)), int(case.get("hidden", 2))
    if width < 1 or hidden < 0:
        raise ValueError("The hidden width must be positive and layer count nonnegative.")
    sizes = [d, *([width] * hidden), 1] if neural else [2 * d, 1]
    arrays = _initial_parameters(rng, sizes)
    model = _model(native, backend, arrays, neural)
    samples = rng.normal(size=(n, d)).astype(np.float32)
    x = ltn.Variable("x", samples)
    forall = ltn.Wrapper_Quantifier(
        ltn.fuzzy_ops.Aggreg_pMeanError(p=2, stable=True), semantics="forall"
    )
    details = {
        "n": n,
        "d": d,
        "parameter_shapes": [list(value.shape) for value in arrays],
        "parameter_count": sum(value.size for value in arrays),
        "seed": 20261202,
    }

    if neural:
        labels = (samples[:, 0] + 0.5 * samples[:, 1] > 0).astype(np.float32)
        label = ltn.Variable("label", labels)
        predicate = ltn.Predicate(model)

        def evaluate(tape: Any = None, training: bool = True) -> Any:
            return forall(ltn.diag(x, label), predicate([x, label], training=training)).tensor

        details.update(
            formula="forall diag(x,label): label*P(x) + (1-label)*(1-P(x))",
            hidden_sizes=[width] * hidden,
            positive_label_fraction=float(labels.mean()),
        )
        units = n
    else:
        y = ltn.Variable("y", rng.normal(size=(n, d)).astype(np.float32))
        predicate = ltn.Predicate.FromLogits(
            model, activation_function="sigmoid", with_class_indexing=False
        )
        exists = ltn.Wrapper_Quantifier(
            ltn.fuzzy_ops.Aggreg_pMean(p=6, stable=True), semantics="exists"
        )
        diagonal = bool(case.get("diagonal", False))
        density = case.get("density")
        mask = None
        if density is not None:
            density = float(density)
            if not 0.0 <= density <= 1.0:
                raise ValueError("Mask density must be in [0, 1].")
            selected = rng.random(n if diagonal else (n, n)) < density
            tensor = (
                native.constant(selected, dtype=native.bool)
                if backend == "tensorflow"
                else native.tensor(selected, dtype=native.bool)
            )
            mask = ltn.core.Formula(tensor, ["diag_x_y"] if diagonal else ["x", "y"])
            details.update(
                mask_density=density,
                selected_pairs=int(selected.sum()),
                empty_mask_rows=int((~selected.any(axis=-1)).sum()) if not diagonal else 0,
            )

        def evaluate(tape: Any = None, training: bool = True) -> Any:
            if diagonal:
                return forall(
                    ltn.diag(x, y), predicate([x, y], training=training), mask=mask
                ).tensor
            return forall(x, exists(y, predicate([x, y], training=training), mask=mask)).tensor

        units = n if diagonal else n * n
        details.update(
            formula="forall diag(x,y): R(x,y)" if diagonal else "forall x: exists y: R(x,y)",
            diagonal=diagonal,
            evaluated_pairs=units,
        )

    def set_matmul_observer(observer: Callable[[Any], None] | None) -> None:
        """Observe eager matrix-multiplication outputs, or disable observation with None."""
        model.matmul_observer = observer

    return {
        "evaluate": evaluate,
        "parameters": lambda: list(model.coefficients),
        "units": units,
        "details": details,
        "set_matmul_observer": set_matmul_observer,
    }
