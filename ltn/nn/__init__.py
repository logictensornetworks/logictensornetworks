"""Native model adapters selected with the LTN backend."""

from typing import Any

from ltn.backend import _load_adapter


def __getattr__(name: str) -> Any:
    return getattr(_load_adapter("nn"), name)


def class_index(inputs: Any) -> Any:
    """Extract the last input before interpreting it as class indices."""
    if not isinstance(inputs, (list, tuple)) or len(inputs) < 2:
        raise ValueError("Missing class index. Call the predicate as P([x, class_index]).")
    return inputs[-1]
