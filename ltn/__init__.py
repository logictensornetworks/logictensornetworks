"""Logic Tensor Networks with a lazily selected TensorFlow or PyTorch runtime."""

import importlib
from typing import Any

from ltn.backend import get_backend, set_backend

_CORE_EXPORTS = (
    "Constant",
    "Function",
    "Predicate",
    "Proposition",
    "Variable",
    "Wrapper_Connective",
    "Wrapper_Formula_Aggregator",
    "Wrapper_Quantifier",
    "as_tensors",
    "diag",
    "diag_lock",
    "undiag",
)
_MODULES = ("core", "fuzzy_ops", "log", "utils", "ops", "nn", "training")
__all__ = [*_CORE_EXPORTS, "fuzzy_ops", "log", "utils", "get_backend", "set_backend"]


def __getattr__(name: str) -> Any:
    if name in _CORE_EXPORTS:
        value = getattr(importlib.import_module("ltn.core"), name)
    elif name in _MODULES:
        value = importlib.import_module(f"ltn.{name}")
    else:
        raise AttributeError(f"module 'ltn' has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_MODULES))
