"""The parser tutorials run from top to bottom with either Keras generation."""

import json
import pathlib
import unittest

import pytest

pytest.importorskip("lark")

TUTORIALS = ["5-simple_fol.ipynb", "6-parser_and_tptp.ipynb", "7-typed_formulas.ipynb"]


class TestParserTutorials(unittest.TestCase):
    def test_run_all_code_cells(self) -> None:
        for name in TUTORIALS:
            with self.subTest(tutorial=name):
                path = pathlib.Path(__file__).parents[1] / "tutorials" / name
                notebook = json.loads(path.read_text(encoding="utf-8"))
                namespace = {"__name__": "__main__"}
                for index, cell in enumerate(notebook["cells"], start=1):
                    if cell["cell_type"] == "code":
                        source = "".join(cell["source"])
                        exec(compile(source, f"{name}:cell {index}", "exec"), namespace)
