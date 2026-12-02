"""Reads logic written as text into LTN objects. See README.md in this folder.

`import ltn` doesn't import this package, and this package doesn't import the parsers, so only
the parser you use needs its dependencies.
"""

from typing import Any

from ltn.parser.tree import Problem

__all__ = ["Grounding", "Problem"]


def __getattr__(name: str) -> Any:
    if name == "Grounding":
        from ltn.parser.grounding import Grounding

        globals()[name] = Grounding
        return Grounding
    raise AttributeError(f"module 'ltn.parser' has no attribute {name!r}")
