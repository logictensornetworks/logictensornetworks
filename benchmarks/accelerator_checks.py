"""Small native-value and gradient diagnostics for explicitly selected devices."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def _device_matches(found: str, backend: str, device: str) -> bool:
    if backend == "torch":
        found_type, requested_type = found.split(":")[0], device.split(":")[0]
        if found_type != requested_type:
            return False
        # Workers resolve CUDA targets to cuda:N; another GPU must never count as a match.
        return found == device if requested_type == "cuda" else True
    return found.upper().endswith(device.upper().lstrip("/"))


def _host_results_allowed(backend: str, device: str, tf_placement: str) -> bool:
    return backend == "tensorflow" and "GPU:" in device.upper() and tf_placement == "mixed"


def _result_device_matches(
    found: str, backend: str, device: str, tf_placement: str = "strict"
) -> bool:
    return _device_matches(found, backend, device) or (
        _host_results_allowed(backend, device, tf_placement)
        and _device_matches(found, "tensorflow", "/CPU:0")
    )


def run_checks(
    ltn: Any, native: Any, backend: str, device: str, tf_placement: str = "strict"
) -> list[dict[str, Any]]:
    """Run independent behavior checks, preserving each failure and observed device placement.

    Call inside the worker's default device context. The two parser literal probes deliberately
    clear that context while retaining explicitly placed model parameters and domain tensors.
    Array copies to CPU are used only for verification after native execution and device checks.
    Mixed TensorFlow GPU policy permits host results and gradients, while source tensors,
    model parameters and actual model matrix multiplications still require the requested device.
    """
    if backend not in ("tensorflow", "torch"):
        raise ValueError(f"Unknown backend: {backend}.")
    if tf_placement not in ("strict", "mixed"):
        raise ValueError(f"Unknown TensorFlow placement policy: {tf_placement}.")
    torch = backend == "torch"
    allow_host = _host_results_allowed(backend, device, tf_placement)
    model_matmuls: list[str] = []

    def tensor(values: Any, parameter: bool = False) -> Any:
        if torch:
            return native.tensor(
                values, dtype=native.float32, device=device, requires_grad=parameter
            )
        with native.device(device):
            factory = native.Variable if parameter else native.constant
            return factory(values, dtype=native.float32)

    def array(value: Any) -> np.ndarray:
        return value.detach().cpu().numpy() if torch else value.numpy()

    def placement(value: Any) -> str:
        if not hasattr(value, "device"):
            value = value.value  # Keras 3 variables wrap a native resource variable.
        return str(value.device)

    def require_device(value: Any, *, result: bool = False) -> str:
        found = placement(value)
        matches = (
            _result_device_matches(found, backend, device, tf_placement)
            if result
            else _device_matches(found, backend, device)
        )
        if not matches:
            raise AssertionError(f"Expected execution on {device}, observed {found}.")
        return found

    def observe_matmul(value: Any) -> None:
        model_matmuls.append(placement(value))
        require_device(value)

    def concatenate(values: list[Any], axis: int) -> Any:
        return native.cat(values, dim=axis) if torch else native.concat(values, axis=axis)

    def mean(value: Any) -> Any:
        return value.mean() if torch else native.reduce_mean(value)

    def gradients(compute: Callable[[], Any], parameters: list[Any]) -> tuple[Any, list[Any]]:
        if torch:
            result = compute()
            return result, list(native.autograd.grad(result.sum(), parameters))
        with native.GradientTape() as tape:
            result = compute()
            loss = native.reduce_sum(result)
        return result, tape.gradient(loss, parameters)

    def compare(
        result: Any, reference: Any, actual_gradients: list[Any], expected_gradients: list[Any]
    ) -> dict[str, Any]:
        locations = [require_device(result, result=True)]
        np.testing.assert_allclose(array(result), array(reference), rtol=2e-5, atol=2e-6)
        norm = 0.0
        for actual, expected in zip(actual_gradients, expected_gradients, strict=True):
            if actual is None or expected is None:
                raise AssertionError("A gradient is disconnected.")
            locations.append(require_device(actual, result=True))
            values = array(actual)
            if not np.isfinite(values).all():
                raise AssertionError("A gradient contains non-finite values.")
            np.testing.assert_allclose(values, array(expected), rtol=2e-5, atol=2e-6)
            norm += float(np.square(values).sum())
        if norm == 0:
            raise AssertionError("All tested model gradients are zero.")
        return {"value": array(result).tolist(), "gradient_norm": norm**0.5, "devices": locations}

    def model(weights: Any, bias: Any, logits: bool = False) -> Any:
        weights = np.asarray(weights, dtype=np.float32)
        bias = np.asarray(bias, dtype=np.float32)
        if torch:

            class Model(native.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.weight = native.nn.Parameter(tensor(weights))
                    self.bias = native.nn.Parameter(tensor(bias))
                    require_device(self.weight)
                    require_device(self.bias)

                def forward(self, inputs: Any) -> Any:
                    values = concatenate(inputs, 1) if isinstance(inputs, (list, tuple)) else inputs
                    output = values @ self.weight
                    observe_matmul(output)
                    output = output + self.bias
                    return output if logits else native.sigmoid(output)

            return Model()

        class Model(native.keras.Model):
            def __init__(self) -> None:
                super().__init__(name="accelerator_check_model")
                with native.device(device):
                    self.weight = self.add_weight(
                        name="weight",
                        shape=weights.shape,
                        initializer=native.keras.initializers.Constant(weights),
                    )
                    self.bias = self.add_weight(
                        name="bias",
                        shape=bias.shape,
                        initializer=native.keras.initializers.Constant(bias),
                    )
                require_device(self.weight)
                require_device(self.bias)

            def call(self, inputs: Any, training: bool = False) -> Any:
                values = concatenate(inputs, 1) if isinstance(inputs, (list, tuple)) else inputs
                output = values @ self.weight
                if native.executing_eagerly():
                    observe_matmul(output)
                output = output + self.bias
                return output if logits else native.sigmoid(output)

        return Model()

    def cartesian_diagonal(details: dict[str, Any]) -> None:
        left, right = tensor([[0.2], [0.7]]), tensor([[0.1], [0.4]])
        details["source_devices"] = [require_device(left), require_device(right)]
        relation_model = model([[0.7], [-0.7]], [0.1])
        predicate = ltn.Predicate(relation_model)
        parameters = [relation_model.weight, relation_model.bias]
        for parameter in parameters:
            require_device(parameter)

        def actual() -> Any:
            x, y = ltn.Variable("x", left), ltn.Variable("y", right)
            full = predicate([x, y])
            assert full.free_vars == ["x", "y"] and tuple(full.tensor.shape) == (2, 2)
            paired = predicate(ltn.diag(x, y))
            assert tuple(paired.tensor.shape) == (2,)
            quantifier = ltn.Wrapper_Quantifier(ltn.fuzzy_ops.Aggreg_Mean(), "forall")
            closed = quantifier([x, y], paired)
            assert closed.free_vars == [] and x.free_vars == ["x"] and y.free_vars == ["y"]
            return concatenate(
                [native.reshape(full.tensor, (-1,)), native.reshape(closed.tensor, (1,))], 0
            )

        def expected() -> Any:
            w, b = relation_model.weight, relation_model.bias
            full = native.sigmoid(left[:, 0, None] * w[0, 0] + right[None, :, 0] * w[1, 0] + b[0])
            paired = native.sigmoid(left[:, 0] * w[0, 0] + right[:, 0] * w[1, 0] + b[0])
            return concatenate([native.reshape(full, (-1,)), native.reshape(mean(paired), (1,))], 0)

        result, actual_grads = gradients(actual, parameters)
        reference, expected_grads = gradients(expected, parameters)
        details.update(compare(result, reference, actual_grads, expected_grads))

    def masked(details: dict[str, Any]) -> None:
        values = tensor([[0.2, 0.4, 0.8], [0.3, 0.6, 0.9]], True)
        scale = tensor(0.7, True)
        entry = ltn.Variable("entry", tensor([[0.0], [1.0], [2.0]]))
        empty = ltn.Variable("empty", tensor(np.empty((0, 1), dtype=np.float32)))
        mask = ltn.core.Formula(tensor([[1, 0, 1], [0, 0, 0]]), ["row", "entry"])
        details["source_devices"] = [
            require_device(value)
            for value in (values, scale, entry.tensor, empty.tensor, mask.tensor)
        ]
        quantifier = ltn.Wrapper_Quantifier(
            ltn.fuzzy_ops.Aggreg_pMeanError(p=2, stable=False), "forall"
        )

        def compute() -> Any:
            guarded = quantifier(entry, ltn.core.Formula(values, ["row", "entry"]), mask=mask)
            zero_values = tensor(np.empty((2, 0), dtype=np.float32)) * scale
            vacuous = quantifier(empty, ltn.core.Formula(zero_values, ["row", "empty"]))
            assert guarded.free_vars == vacuous.free_vars == ["row"]
            return concatenate([guarded.tensor, vacuous.tensor], 0)

        result, grads = gradients(compute, [values, scale])
        root = np.sqrt((0.8**2 + 0.2**2) / 2)
        expected = tensor([1 - root, 1, 1, 1])
        expected_grads = [tensor([[0.8 / (2 * root), 0, 0.2 / (2 * root)], [0, 0, 0]]), tensor(0.0)]
        details.update(compare(result, expected, grads, expected_grads))
        details["empty_gradient"] = float(array(grads[1]))

    def from_logits(details: dict[str, Any]) -> None:
        inputs = tensor([[0.2, 0.4], [0.6, -0.1]])
        network = model([[0.3, -0.2, 0.1], [-0.4, 0.5, 0.2]], [0.1, 0.0, -0.1], logits=True)
        predicate = ltn.Predicate.FromLogits(network, activation_function="softmax")
        x, classes = ltn.Variable("x", inputs), ltn.Variable("class", tensor([0.0, 2.0]))
        details["source_devices"] = [require_device(inputs), require_device(classes.tensor)]

        def actual() -> Any:
            result = predicate([x, classes])
            assert result.free_vars == ["x", "class"] and tuple(result.tensor.shape) == (2, 2)
            return result.tensor

        def expected() -> Any:
            logits = inputs @ network.weight + network.bias
            probabilities = native.softmax(logits, dim=1) if torch else native.nn.softmax(logits)
            return (
                probabilities[:, [0, 2]] if torch else native.gather(probabilities, [0, 2], axis=1)
            )

        parameters = [network.weight, network.bias]
        result, actual_grads = gradients(actual, parameters)
        reference, expected_grads = gradients(expected, parameters)
        details.update(compare(result, reference, actual_grads, expected_grads))
        details["classes"] = [0, 2]

    def parser_literal(details: dict[str, Any], truth: bool) -> None:
        from ltn.parser import Grounding, tptp

        # A nested CPU default clears Torch's ambient accelerator context without moving tensors.
        # TensorFlow's None context clears placement policy without forcing native kernels to CPU.
        outside = native.device("cpu" if torch else None)
        with outside:
            literal = "$true" if truth else "$false"
            problem = tptp.parse(
                f"fof(literal,axiom,{literal}). fof(rule,axiom,![X]:p(X)). "
                "fof(domain,conjecture,p(a))."
            )
            grounding = Grounding(problem, embedding_size=1)
            grounding.constants["a"] = ltn.Constant(tensor([0.3]), False)
            network = model([[0.7]], [0.1])
            grounding.predicates["p"] = ltn.Predicate(network)
            details.update(
                default_context_cleared=True,
                literal=literal,
                domain_device=require_device(grounding.constants["a"].tensor),
                model_device=require_device(network.weight),
            )
            details["literal_device"] = placement(grounding.evaluate(literal).tensor)
            prediction = grounding.evaluate("p(a)").tensor
            details["explicit_predicate_device"] = require_device(prediction, result=True)
            parameters = [network.weight, network.bias]
            result, grads = gradients(grounding.sat, parameters)
            details["result_device"] = require_device(result, result=True)
            # One stable universal aggregation, followed by stable satisfaction aggregation.
            probability = 1 / (1 + np.exp(-0.31))
            stable = 1 - 1e-4
            error = 1 - stable**2 * probability
            root = np.sqrt(((1 - stable * float(truth)) ** 2 + error**2) / 2)
            bias_gradient = stable**2 * error * probability * (1 - probability) / (2 * root)
            expected_grads = [tensor([[0.3 * bias_gradient]]), tensor([bias_gradient])]
            details.update(compare(result, tensor(1 - root), grads, expected_grads))

    cases = [
        ("native_cartesian_diagonal_gradients", cartesian_diagonal),
        ("masked_quantification_empty_gradient", masked),
        ("from_logits_class_indexing", from_logits),
        ("parser_true_literal_explicit_device", lambda details: parser_literal(details, True)),
        ("parser_false_literal_explicit_device", lambda details: parser_literal(details, False)),
    ]
    results = []
    for name, check in cases:
        model_matmuls = []
        uses_model = name != "masked_quantification_empty_gradient"
        details = {
            "requested_device": device,
            "allow_host_results": allow_host,
            "model_matmuls": model_matmuls if uses_model else None,
        }
        record = {"name": name, "status": "ok", "error": None, "details": details}
        try:
            check(details)
            if uses_model and not model_matmuls:
                raise AssertionError("No eager model MatMul execution was observed.")
        except Exception as error:
            record.update(status="error", error=f"{type(error).__name__}: {error}")
        results.append(record)
    return results
