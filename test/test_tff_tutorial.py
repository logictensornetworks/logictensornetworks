"""The typed-formula tutorial is executable with either supported Keras generation."""

import json
import pathlib
import unittest

import pytest

pytest.importorskip("lark")


class TestTFFTutorial(unittest.TestCase):
    def test_run_all_code_cells(self) -> None:
        path = pathlib.Path(__file__).parents[1] / "tutorials" / "6-typed_formulas.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        namespace = {"__name__": "__main__"}
        for index, cell in enumerate(notebook["cells"], start=1):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                exec(compile(source, f"{path.name}:cell {index}", "exec"), namespace)
