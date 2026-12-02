"""Backend selection and importing a syntax do not load the other tensor framework."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import unittest


class TestBackendSelection(unittest.TestCase):
    def run_script(self, source: str, backend: str | None = None) -> None:
        environment = dict(os.environ)
        environment.pop("LTN_BACKEND", None)
        if backend is not None:
            environment["LTN_BACKEND"] = backend
        environment["TF_CPP_MIN_LOG_LEVEL"] = "3"
        result = subprocess.run(
            [sys.executable, "-c", source],
            cwd=pathlib.Path(__file__).parents[1],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_default_is_tensorflow_without_loading_a_framework(self) -> None:
        self.run_script("""
import sys
import ltn
assert ltn.get_backend() == 'tensorflow'
assert 'tensorflow' not in sys.modules
assert 'torch' not in sys.modules
""")

    def test_parsing_does_not_require_a_tensor_backend(self) -> None:
        if importlib.util.find_spec("lark") is None:
            self.skipTest("lark is optional")
        self.run_script("""
import sys
from ltn.parser import tptp
problem = tptp.parse('tff(p,type,p:$i>$o). tff(rule,axiom,![X]:p(X)).')
assert problem.signatures['p'].args == ('$i',)
assert 'tensorflow' not in sys.modules
assert 'torch' not in sys.modules
""")

    def test_invalid_backend_has_a_clear_error(self) -> None:
        self.run_script("""
import ltn
try:
    ltn.set_backend('unknown')
except ValueError as error:
    assert 'tensorflow' in str(error) and 'torch' in str(error)
else:
    raise AssertionError('An unsupported backend was accepted')
""")

    def test_selection_locks_after_tensor_creation(self) -> None:
        for backend in ("tensorflow", "torch"):
            if importlib.util.find_spec(backend) is None:
                continue
            with self.subTest(backend=backend):
                self.run_script(f"""
import sys
import ltn
ltn.set_backend({backend!r})
constant = ltn.Constant([1.0], trainable=True)
assert ltn.get_backend() == {backend!r}
ltn.set_backend({backend!r})
other = 'torch' if {backend!r} == 'tensorflow' else 'tensorflow'
assert other not in sys.modules
try:
    ltn.set_backend(other)
except RuntimeError as error:
    assert 'already' in str(error).lower() or 'initialized' in str(error).lower()
else:
    raise AssertionError('A live tensor was silently moved to another backend')
""")

    def test_environment_selects_native_tensor_type(self) -> None:
        for backend in ("tensorflow", "torch"):
            if importlib.util.find_spec(backend) is None:
                continue
            with self.subTest(backend=backend):
                self.run_script(
                    f"""
import ltn
import {backend} as framework
assert ltn.get_backend() == {backend!r}
value = ltn.Constant([1.0], trainable=True).tensor
tensor_type = framework.Variable if {backend!r} == 'tensorflow' else framework.nn.Parameter
assert isinstance(value, tensor_type)
""",
                    backend,
                )

    def test_missing_selected_framework_reports_its_install_extra(self) -> None:
        for backend in ("tensorflow", "torch"):
            with self.subTest(backend=backend):
                self.run_script(
                    f"""
import importlib.abc
import sys
class MissingFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == {backend!r}:
            raise ModuleNotFoundError('Simulated missing framework', name=fullname)
sys.meta_path.insert(0, MissingFramework())
import ltn
try:
    ltn.Constant([1.0], trainable=False)
except ImportError as error:
    assert 'ltn[{backend}]' in str(error), str(error)
else:
    raise AssertionError('Missing selected framework was not reported')
""",
                    backend,
                )
