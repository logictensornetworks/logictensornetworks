"""Fixed logical scalars follow explicit device placement without moving parameters."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import textwrap
import unittest


class TestBackendDevices(unittest.TestCase):
    def run_backend(self, backend: str, program: str) -> None:
        """Exercise device placement without changing the test runner's backend."""
        if importlib.util.find_spec(backend) is None:
            self.skipTest(f"{backend} is not installed")
        result = subprocess.run(
            [sys.executable, "-c", "from ltn.core import Formula\n" + textwrap.dedent(program)],
            cwd=pathlib.Path(__file__).resolve().parents[1],
            env={**os.environ, "LTN_BACKEND": backend, "TF_CPP_MIN_LOG_LEVEL": "3"},
            capture_output=True,
            text=True,
            timeout=90,
        )
        if result.returncode == 77:
            self.skipTest(result.stdout.strip())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_torch_fixed_scalars_follow_formula_before_cartesian_broadcast(self) -> None:
        self.run_backend(
            "torch",
            """
            import torch
            import ltn
            from ltn import fuzzy_ops

            # Meta checks placement and graph connectivity, not accelerator numerics.
            values = torch.empty(2, 3, device="meta", requires_grad=True)
            formula = Formula(values, ["x", "y"])
            conjunction = ltn.Wrapper_Connective(fuzzy_ops.And_Prod(stable=False))
            negate = ltn.Wrapper_Connective(fuzzy_ops.Not_Std())
            for truth in (0., 1.):
                literal = ltn.Proposition(truth, trainable=False)
                original = literal.tensor
                for fixed in (literal, negate(literal)):
                    for operands in ((fixed, formula), (formula, fixed)):
                        result = conjunction(*operands)
                        assert result.free_vars == ["x", "y"]
                        assert result.tensor.device.type == "meta"
                        assert result.tensor.shape == (2, 3)
                        gradient, = torch.autograd.grad(result.tensor.sum(), [values])
                        assert gradient.device == values.device
                        assert gradient.shape == values.shape
                assert literal.tensor is original
                assert literal.tensor.device.type == "cpu"
                assert literal.free_vars == []
            assert formula.tensor is values
            """,
        )

    def test_torch_fixed_scalars_follow_closed_formula_aggregation(self) -> None:
        self.run_backend(
            "torch",
            """
            import torch
            import ltn
            from ltn import fuzzy_ops

            value = torch.empty((), device="meta", requires_grad=True)
            formula = Formula(value, [])
            aggregate = ltn.Wrapper_Formula_Aggregator(fuzzy_ops.Aggreg_Mean())
            for truth in (0., 1.):
                literal = ltn.Proposition(truth, trainable=False)
                original = literal.tensor
                for formulas in ([literal, formula], [formula, literal]):
                    result = aggregate(formulas)
                    assert result.tensor.device.type == "meta"
                    gradient, = torch.autograd.grad(result.tensor, [value])
                    assert gradient.device == value.device
                assert literal.tensor is original
                assert literal.tensor.device.type == "cpu"
            """,
        )

    def test_torch_masked_literal_follows_mask_before_broadcast(self) -> None:
        self.run_backend(
            "torch",
            """
            import torch
            import ltn
            from ltn import fuzzy_ops

            x = ltn.Variable("x", torch.empty((3, 1), device="meta"))
            mask = Formula(torch.empty(3, dtype=torch.bool, device="meta"), ["x"])
            literal = ltn.Proposition(1., trainable=False)
            quantify = ltn.Wrapper_Quantifier(fuzzy_ops.Aggreg_Mean(), "forall")
            result = quantify(x, literal, mask=mask)
            assert result.tensor.device.type == "meta"
            assert result.tensor.shape == ()
            assert literal.tensor.device.type == "cpu"
            assert literal.free_vars == []
            assert mask.free_vars == ["x"]
            """,
        )

    def test_torch_retained_scalars_follow_formula_devices(self) -> None:
        self.run_backend(
            "torch",
            """
            import torch
            import ltn
            import ltn.log
            from ltn import fuzzy_ops
            from ltn.core import transpose_free_vars

            aggregate = ltn.Wrapper_Formula_Aggregator(fuzzy_ops.Aggreg_Mean())
            quantify = ltn.Wrapper_Quantifier(fuzzy_ops.Aggreg_Mean(), "forall")
            conjunction = ltn.Wrapper_Connective(fuzzy_ops.And_Prod(stable=False))
            y = ltn.Variable("y", [.25, .75])
            scores = Formula(torch.tensor([[.25, .5], [.75, .5]]), ["y", "z"])
            partial = quantify(y, scores, keepdims=True)
            column = quantify(y, Formula(torch.tensor([[.25], [.75]]), ["y"]), keepdims=True)
            selected = transpose_free_vars(partial, ["z"]).take("z", 1)
            logged = ltn.log.Wrapper_Formula_Aggregator(ltn.log.fuzzy_ops.Aggreg_Mean())
            log_value = ltn.log.LogFormula(torch.tensor(.5).log(), [])
            log_mean = logged([log_value], keepdims=True)
            fixed = aggregate([ltn.Proposition(.5, False)], keepdims=True)
            devices = ["cpu", "meta"]
            if torch.backends.mps.is_available():
                devices.append("mps")
            if torch.cuda.is_available():
                devices.append("cuda")
            for device in devices:
                values = torch.tensor([.2, .8], device=device, requires_grad=True)
                remote = Formula(values, ["x"])
                x = ltn.Variable("x", values.detach())
                result = aggregate([column, quantify(x, remote)]).tensor
                assert result.shape == () and result.device == values.device
                assert column.tensor.device.type == "cpu" and column.tensor.shape == (1, 1)
                if device != "meta":
                    torch.testing.assert_close(result, values.new_tensor(.5))
                for scalar in (fixed._copy(), selected, log_mean._copy().sat()):
                    original = scalar.tensor
                    assert original.shape == (1,)
                    paired = conjunction(scalar, remote)
                    assert paired.tensor.shape == (2, 1)
                    assert paired.tensor.device == values.device
                    result = aggregate([scalar, quantify(x, paired)]).tensor
                    gradient, = torch.autograd.grad(result, [values])
                    assert result.shape == ()
                    assert result.device == gradient.device == values.device
                    if device != "meta":
                        torch.testing.assert_close(result, values.new_tensor(.375))
                        torch.testing.assert_close(gradient, values.new_tensor([.125, .125]))
                    masked = quantify(x, remote, mask=scalar).tensor
                    assert masked.device == values.device and masked.shape == ()
                    if device != "meta":
                        torch.testing.assert_close(masked, values.mean())
                    assert scalar.tensor is original and original.device.type == "cpu"
            """,
        )

    def test_torch_fixed_cpu_masks_follow_accelerator_body(self) -> None:
        self.run_backend(
            "torch",
            """
            import torch
            import ltn
            from ltn import fuzzy_ops

            aggregate = ltn.Wrapper_Formula_Aggregator(fuzzy_ops.Aggreg_Mean())
            quantify = ltn.Wrapper_Quantifier(fuzzy_ops.Aggreg_Mean(), "forall")
            literal = ltn.Proposition(1., False)
            devices = ["cpu", "meta"]
            if torch.backends.mps.is_available():
                devices.append("mps")
            if torch.cuda.is_available():
                devices.append("cuda")
            for device in devices:
                values = torch.tensor([.2, .8], device=device, requires_grad=True)
                x = ltn.Variable("x", values.detach())
                remote = Formula(values, ["x"])
                for mask, expected, derivative in (
                    (literal, .5, [.5, .5]),
                    (aggregate([literal], keepdims=True), .5, [.5, .5]),
                    (Formula(torch.tensor([True, False]), ["x"]), .2, [1., 0.]),
                    (Formula(torch.tensor([0., 1.]), ["x"]), .8, [0., 1.]),
                ):
                    original = mask.tensor
                    result = quantify(x, remote, mask=mask)
                    gradient, = torch.autograd.grad(result.tensor, [values])
                    assert result.tensor.shape == ()
                    assert result.tensor.device == gradient.device == values.device
                    if device != "meta":
                        torch.testing.assert_close(result.tensor, values.new_tensor(expected))
                        torch.testing.assert_close(gradient, values.new_tensor(derivative))
                    assert mask.tensor is original and original.device.type == "cpu"
            """,
        )

    def test_torch_parameters_and_vectors_keep_explicit_devices(self) -> None:
        self.run_backend(
            "torch",
            """
            import torch
            import ltn
            from ltn import fuzzy_ops

            remote = Formula(torch.empty(2, device="meta"), ["x"])
            learned = ltn.Proposition(.4, trainable=True)
            frozen = Formula(torch.nn.Parameter(torch.tensor(.4), requires_grad=False), [])
            vector = Formula(torch.tensor([.2, .8]), ["x"])
            derived = Formula(learned.tensor * 2, [])
            conjunction = ltn.Wrapper_Connective(fuzzy_ops.And_Prod(stable=False))
            transposed = ltn.core.transpose_free_vars(frozen, [])
            for fixed_device in (learned, frozen, frozen._copy(), transposed, vector, derived):
                original = fixed_device.tensor
                try:
                    conjunction(fixed_device, remote)
                except (RuntimeError, ValueError):
                    pass
                else:
                    raise AssertionError("A nonliteral tensor moved to another device")
                assert fixed_device.tensor is original
                assert fixed_device.tensor.device.type == "cpu"
            aggregate = ltn.Wrapper_Formula_Aggregator(fuzzy_ops.Aggreg_Mean())
            for parameter in (learned, frozen):
                try:
                    aggregate([parameter, Formula(torch.empty((), device="meta"), [])])
                except (RuntimeError, ValueError):
                    pass
                else:
                    raise AssertionError("A CPU parameter moved during aggregation")
            # Generic domain stacking also retains strict native placement semantics.
            from ltn import ops
            try:
                ops.stack([torch.tensor(1.), torch.empty((), device="meta")])
            except RuntimeError:
                pass
            else:
                raise AssertionError("Generic tensor stacking moved CPU data")
            """,
        )

    def test_cpu_values_and_gradients_on_both_backends(self) -> None:
        for backend in ("tensorflow", "torch"):
            if importlib.util.find_spec(backend) is None:
                continue
            with self.subTest(backend=backend):
                self.run_backend(
                    backend,
                    """
                    import os
                    import numpy as np
                    import ltn
                    from ltn import fuzzy_ops
                    conjunction = ltn.Wrapper_Connective(fuzzy_ops.And_Prod(stable=False))
                    aggregate = ltn.Wrapper_Formula_Aggregator(fuzzy_ops.Aggreg_Mean())
                    quantify = ltn.Wrapper_Quantifier(fuzzy_ops.Aggreg_Mean(), "forall")
                    true = ltn.Proposition(1., trainable=False)
                    false = ltn.Proposition(0., trainable=False)
                    x = ltn.Variable("x", [[0.], [1.]])
                    def evaluate(value):
                        body = conjunction(true, Formula(value, ["x"]))
                        return aggregate([quantify(x, body), false]).tensor
                    if os.environ["LTN_BACKEND"] == "torch":
                        import torch
                        value = torch.tensor([.2, .7], requires_grad=True)
                        # Equal axes can skip a transpose, but not array conversion.
                        source = Formula(np.array([.3, .4], dtype=np.float32), ["x"])
                        other = Formula(value, ["x"])
                        product = conjunction(source, other)
                        torch.testing.assert_close(product.tensor, value * torch.tensor([.3, .4]))
                        selected = quantify(x, source, mask=other)
                        torch.testing.assert_close(selected.tensor, torch.tensor(.35))
                        assert isinstance(source.tensor, np.ndarray)
                        result = evaluate(value)
                        gradient, = torch.autograd.grad(result, [value])
                        result, gradient = result.detach().numpy(), gradient.numpy()
                    else:
                        import tensorflow as tf
                        value = tf.Variable([.2, .7])
                        @tf.function
                        def compiled():
                            with tf.GradientTape() as tape:
                                result = evaluate(value)
                            return result, tape.gradient(result, value)
                        result, gradient = compiled()
                        result, gradient = result.numpy(), gradient.numpy()
                    np.testing.assert_allclose(result, .225)
                    np.testing.assert_allclose(gradient, [.25, .25])
                    """,
                )

    def test_torch_real_accelerator_literals_values_and_gradients(self) -> None:
        if importlib.util.find_spec("lark") is None:
            self.skipTest("ltn[parser] is not installed")
        self.run_backend(
            "torch",
            """
            import sys
            import torch
            import ltn
            from ltn import fuzzy_ops
            from ltn.parser import Grounding, tptp
            devices = []
            if torch.cuda.is_available():
                devices.extend(f"cuda:{i}" for i in range(torch.cuda.device_count()))
            if torch.backends.mps.is_available():
                devices.append("mps")
            if not devices:
                print("No MPS or CUDA accelerator is available")
                sys.exit(77)

            for device in devices:
                # No GPU default context: inputs and model weights are explicitly placed.
                assert torch.tensor(1.).device.type == "cpu"
                weight = torch.nn.Parameter(torch.tensor(.7, device=device))
                values = torch.tensor([[.2], [.8]], device=device)
                x = ltn.Variable("x", values)
                predicate = ltn.Predicate.Lambda(lambda x: torch.sigmoid(x[:, 0] * weight))
                conjunction = ltn.Wrapper_Connective(fuzzy_ops.And_Prod(stable=False))
                for truth in (0., 1.):
                    literal = ltn.Proposition(truth, trainable=False)
                    for reverse in (False, True):
                        formula = predicate(x)
                        operands = (formula, literal) if reverse else (literal, formula)
                        actual = conjunction(*operands).tensor
                        expected = truth * torch.sigmoid(values[:, 0] * weight)
                        assert actual.device == values.device
                        torch.testing.assert_close(actual, expected)
                        got, = torch.autograd.grad(actual.sum(), [weight])
                        wanted, = torch.autograd.grad(expected.sum(), [weight])
                        torch.testing.assert_close(got, wanted)
                    keyword = "$true" if truth else "$false"
                    problem = tptp.parse(
                        f"fof(literal,axiom,{keyword}). "
                        "fof(rule,axiom, ![X]:p(X)). fof(domain,conjecture,p(a)).")
                    grounding = Grounding(problem)
                    grounding.constants["a"] = ltn.Constant(values[0], trainable=False)
                    grounding.predicates["p"] = predicate
                    actual = grounding.sat()
                    reference = grounding.aggregator([
                        Formula(torch.tensor(truth, device=device), []),
                        grounding.evaluate("![X]:p(X)"),
                    ]).tensor
                    assert actual.device == values.device
                    torch.testing.assert_close(actual, reference)
                    got, = torch.autograd.grad(actual, [weight])
                    wanted, = torch.autograd.grad(reference, [weight])
                    assert torch.isfinite(got).all() and got.abs() > 0
                    torch.testing.assert_close(got, wanted)
                    assert literal.tensor.device.type == "cpu"
            if len(devices) > 1:
                aggregate = ltn.Wrapper_Formula_Aggregator(fuzzy_ops.Aggreg_Mean())
                formulas = [Formula(torch.tensor(.5, device=d), []) for d in devices]
                try:
                    aggregate([ltn.Proposition(1., False), *formulas])
                except (RuntimeError, ValueError):
                    pass
                else:
                    raise AssertionError("Different accelerator devices were silently combined")
            """,
        )
