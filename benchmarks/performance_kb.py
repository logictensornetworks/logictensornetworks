"""Comparable textual knowledge bases with identical native linear groundings."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np


def _vectors(size: int, offset: int = 0) -> np.ndarray:
    positions = np.arange(offset, offset + size * 8, dtype=np.float32).reshape(size, 8)
    return np.sin((positions + 1.0) * np.float32(0.17)).astype(np.float32)


def _source(case: dict[str, Any]) -> tuple[str, int, dict[str, Any]]:
    kind, n = case["kind"], int(case["n"])
    if n < 1:
        raise ValueError("A benchmark domain must contain at least one individual.")
    details = {"kind": kind, "n": n, "feature_size": 8}
    if kind == "kb_facts":
        rules = int(case["rules"])
        if not 1 <= rules <= n * n:
            raise ValueError("The fact count must be between 1 and n squared.")
        pairs = [(index // n, index % n) for index in range(rules)]
        used = {index for pair in pairs for index in pair}
        statements = [
            f"fof(fact{index},axiom,rel(c{left},c{right}))."
            for index, (left, right) in enumerate(pairs)
        ]
        statements += [
            f"fof(domain{index},conjecture,c{index}=c{index})."
            for index in range(n)
            if index not in used
        ]
        details.update(rules=rules, grounding_tuples=rules)
        return "\n".join(statements), rules, details
    if kind == "typed":
        labels = int(case["labels"])
        if labels < 1:
            raise ValueError("The label domain must contain at least one individual.")
        text = """
            tff(sample_type,type,sample:$tType).
            tff(label_type,type,label:$tType).
            tff(rel_type,type,rel:(sample*label)>$o).
            tff(rule,axiom, ![X:sample]: ?[Y:label]: rel(X,Y)).
        """
        details.update(labels=labels, rules=1, grounding_tuples=n * labels)
        return text, n * labels, details
    if kind == "transitive":
        statements = ["fof(rule,axiom, ![X,Y,Z]: ((rel(X,Y)&rel(Y,Z))=>rel(X,Z)))."]
        statements += [f"fof(domain{index},conjecture,c{index}=c{index})." for index in range(n)]
        details.update(rules=1, grounding_tuples=n**3, relation_tuples=3 * n * n)
        return "\n".join(statements), n**3, details
    raise ValueError(f"Unknown knowledge-base benchmark kind: {kind}.")


def _model(native: Any, backend: str) -> Any:
    weights = np.linspace(-0.35, 0.35, 16, dtype=np.float32).reshape(16, 1)
    bias = np.array([0.07], dtype=np.float32)
    if backend == "tensorflow":

        class Relation(native.keras.Model):
            def __init__(self) -> None:
                super().__init__(name="benchmark_relation")
                self.matmul_observer = None
                self.weight = self.add_weight(
                    name="weight",
                    shape=weights.shape,
                    initializer=native.keras.initializers.Constant(weights),
                    dtype=native.float32,
                )
                self.bias = self.add_weight(
                    name="bias",
                    shape=bias.shape,
                    initializer=native.keras.initializers.Constant(bias),
                    dtype=native.float32,
                )

            def call(self, inputs: list[Any], training: bool = False) -> Any:
                value = native.concat(inputs, axis=1) @ self.weight
                if self.matmul_observer is not None and native.executing_eagerly():
                    self.matmul_observer(value)
                return native.sigmoid(value + self.bias)

        return Relation()
    if backend == "torch":

        class Relation(native.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.matmul_observer = None
                self.weight = native.nn.Parameter(native.tensor(weights, dtype=native.float32))
                self.bias = native.nn.Parameter(native.tensor(bias, dtype=native.float32))

            def forward(self, inputs: list[Any]) -> Any:
                value = native.cat(inputs, dim=1) @ self.weight
                if self.matmul_observer is not None:
                    self.matmul_observer(value)
                return native.sigmoid(value + self.bias)

        return Relation()
    raise ValueError(f"Unsupported benchmark backend: {backend}.")


def build(ltn: Any, native: Any, backend: str, case: dict[str, Any]) -> dict[str, Any]:
    """Build a fixed-data KB and expose its satisfaction, canonical parameters and metadata."""
    from ltn.parser import Grounding, tptp

    started = time.perf_counter()
    source, units, details = _source(case)
    details["source_s"] = time.perf_counter() - started
    details["source_bytes"] = len(source.encode("utf-8"))
    started = time.perf_counter()
    problem = tptp.parse(source)
    details["parse_s"] = time.perf_counter() - started
    details["statements"] = len(problem.statements)
    details["axioms"] = len(problem.with_role("axiom"))
    started = time.perf_counter()
    grounding = Grounding(problem, embedding_size=8)
    details["grounding_s"] = time.perf_counter() - started
    started = time.perf_counter()
    values = _vectors(details["n"])
    if case["kind"] == "typed":
        grounding.domains["sample"] = [ltn.Constant(value, False) for value in values]
        grounding.domains["label"] = [
            ltn.Constant(value, False)
            for value in _vectors(details["labels"], offset=details["n"] * 8)
        ]
    else:
        for index, value in enumerate(values):
            grounding.constants[f"c{index}"] = ltn.Constant(value, False)
        # All engines use the same order even if source traversal first sees a different name.
        grounding.domain = [f"c{index}" for index in range(details["n"])]
    details["domain_s"] = time.perf_counter() - started
    details["constants"] = len(grounding.constants)
    started = time.perf_counter()
    model = _model(native, backend)
    grounding.predicates["rel"] = ltn.Predicate(model)
    details["model_s"] = time.perf_counter() - started
    details["parameters"] = 17

    def evaluate(tape: Any = None, training: bool = True) -> Any:
        return grounding.sat(tape=tape, training=training)

    def parameters() -> list[Any]:
        return [model.weight, model.bias]

    def set_matmul_observer(observer: Callable[[Any], None] | None) -> None:
        """Observe eager matrix-multiplication outputs, or disable observation with None."""
        model.matmul_observer = observer

    return {
        "evaluate": evaluate,
        "parameters": parameters,
        "grounding": grounding,
        "units": units,
        "details": details,
        "set_matmul_observer": set_matmul_observer,
    }
