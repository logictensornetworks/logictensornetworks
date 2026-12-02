"""Tensor primitives of the selected backend; logical operations remain shared."""

from typing import Any

from ltn.backend import _load_adapter


def __getattr__(name: str) -> Any:
    """Resolve a tensor operation from the selected backend."""
    return getattr(_load_adapter("ops"), name)
