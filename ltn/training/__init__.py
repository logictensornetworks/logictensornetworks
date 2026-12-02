"""Native training loops for the selected tensor backend."""

from typing import Any

from ltn.backend import _load_adapter


def __getattr__(name: str) -> Any:
    return getattr(_load_adapter("training"), name)
