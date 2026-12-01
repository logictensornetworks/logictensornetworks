"""Native model adapters selected with the LTN backend."""

from typing import Any

from ltn.backend import _load_adapter


def __getattr__(name: str) -> Any:
    return getattr(_load_adapter("nn"), name)
