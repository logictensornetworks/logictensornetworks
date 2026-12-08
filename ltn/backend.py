"""Select one tensor backend before using LTN's runtime."""

import importlib
import os
import threading
from types import ModuleType


def _validate(name: str) -> str:
    if name not in ("tensorflow", "torch"):
        raise ValueError("Choose an LTN backend: 'tensorflow' or 'torch'.")
    return name


_selected = _validate(os.environ.get("LTN_BACKEND", "tensorflow"))
_initialized = False
_adapters: dict[str, ModuleType] = {}
_lock = threading.RLock()


def get_backend() -> str:
    """Return the selected backend without importing either framework."""
    return _selected


def set_backend(name: str) -> None:
    """Select TensorFlow or Torch before runtime initialization; existing tensors stay native."""
    global _selected
    name = _validate(name)
    with _lock:
        if _initialized and name != _selected:
            raise RuntimeError(
                f"LTN already initialized the {_selected} backend. "
                "Select a different backend in a new process before using LTN objects."
            )
        _selected = name


def _load_adapter(kind: str) -> ModuleType:
    """Load a built-in adapter and prevent subsequent backend changes."""
    global _initialized
    with _lock:
        if kind not in _adapters:
            was_initialized = _initialized
            _initialized = True
            try:
                _adapters[kind] = importlib.import_module(f"ltn.{kind}.{_selected}")
            except ImportError as error:
                _initialized = was_initialized or bool(_adapters)
                if isinstance(error, ModuleNotFoundError) and error.name == _selected:
                    raise ImportError(
                        f"LTN's {_selected} backend is selected, but {_selected} is not installed. "
                        "LTN needs a tensor framework to evaluate formulas: install one with "
                        "pip install 'ltn[tensorflow]' or pip install 'ltn[torch]'. "
                        "TensorFlow is the default; to use Torch, call ltn.set_backend('torch') "
                        "or set LTN_BACKEND=torch."
                    ) from error
                raise
        return _adapters[kind]
