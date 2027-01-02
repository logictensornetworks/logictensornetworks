"""Native PyTorch modules preserve LTN broadcasting, gradients and call semantics."""

import importlib.util
import os
import subprocess
import sys
import textwrap
import unittest


class TestBackendModels(unittest.TestCase):
    def run_torch(self, source: str) -> None:
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(source)],
            env={**os.environ, "LTN_BACKEND": "torch", "TF_CPP_MIN_LOG_LEVEL": "3"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_backend_selection_is_lazy(self) -> None:
        self.run_torch("""
            import sys
            import ltn
            ltn.set_backend('torch')
            assert ltn.get_backend() == 'torch'
            assert 'tensorflow' not in sys.modules
            assert 'torch' not in sys.modules
        """)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("tensorflow"),
        "Both tensor frameworks are needed for mismatch checks",
    )
    def test_foreign_expression_and_model_outputs_are_rejected(self) -> None:
        for backend in ("tensorflow", "torch"):
            for construction in ("expression", "model_output"):
                with self.subTest(backend=backend, construction=construction):
                    self.run_torch(f"""
                        import ltn
                        ltn.set_backend({backend!r})
                        import tensorflow as tf
                        import torch
                        foreign = (
                            torch.tensor([0.4]) if {backend!r} == 'tensorflow'
                            else tf.constant([0.4])
                        )
                        try:
                            if {construction!r} == 'expression':
                                ltn.core.Formula(foreign, [])
                            else:
                                predicate = ltn.Predicate.Lambda(lambda values: foreign)
                                predicate(ltn.Variable('x', [[1.0]]))
                        except TypeError as error:
                            assert 'backend' in str(error).lower()
                        else:
                            raise AssertionError('A foreign tensor was silently accepted')
                    """)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_native_modules_broadcast_and_keep_gradients(self) -> None:
        self.run_torch("""
            import sys
            import torch
            import ltn

            class Similar(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.scale = torch.nn.Parameter(torch.tensor(0.7))
                def forward(self, inputs):
                    x, y = inputs
                    return torch.sigmoid(self.scale * (x.sum(dim=1) - y[:, 0]))

            samples = torch.tensor([[0.2,0.4],[0.6,-0.1]], requires_grad=True)
            labels = torch.tensor([[-0.5],[0.3],[1.0]], requires_grad=True)
            x, y = ltn.Variable('x', samples), ltn.Variable('y', labels)
            model = Similar()
            predicate = ltn.Predicate(model)
            actual = predicate([x,y])
            expected = torch.sigmoid(model.scale * (samples.sum(dim=1)[:,None] - labels[:,0]))
            assert actual.free_vars == ['x','y']
            torch.testing.assert_close(actual.tensor, expected)
            params = [samples, labels, model.scale]
            grads = torch.autograd.grad(actual.tensor.sum(), params, retain_graph=True)
            refs = torch.autograd.grad(expected.sum(), params)
            for grad, ref in zip(grads, refs):
                torch.testing.assert_close(grad, ref)
                assert torch.isfinite(grad).all()
            assert predicate.trainable_variables == [model.scale]
            assert 'tensorflow' not in sys.modules
        """)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_logits_forwarding_indexing_and_training_mode(self) -> None:
        self.run_torch("""
            import torch
            import ltn

            class Logits(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.linear = torch.nn.Linear(2, 3)
                    self.dropout = torch.nn.Dropout(0.5)
                    self.observed = []
                def forward(self, inputs, scale=1.0, offset=0.0):
                    # a single input is passed as a tensor, like to other models
                    assert isinstance(inputs, torch.Tensor)
                    self.observed.append((self.training,self.dropout.training,self.linear.training))
                    return self.linear(self.dropout(inputs)) * scale + offset

            torch.manual_seed(4)
            values = torch.tensor([[0.1,0.2],[0.3,0.4]], requires_grad=True)
            x = ltn.Variable('x', values)
            classes = ltn.Variable('class', [0,2])
            for activation in ('sigmoid','softmax'):
                model = Logits()
                model.train()
                model.linear.eval()
                predicate = ltn.Predicate.FromLogits(model, activation)
                actual = predicate([x,classes], 2.0, offset=0.3, training=False)
                logits = model.linear(values) * 2.0 + 0.3
                probabilities = logits.sigmoid() if activation == 'sigmoid' else logits.softmax(-1)
                torch.testing.assert_close(actual.tensor, probabilities[:,[0,2]])
                assert model.observed[-1] == (False,False,False)
                assert model.training and model.dropout.training and not model.linear.training
                grads = torch.autograd.grad(actual.tensor.sum(), [values,*model.parameters()])
                assert all(torch.isfinite(g).all() for g in grads)
                predicate([x,classes], training=True)
                assert model.observed[-1] == (True,True,True)
                assert model.training and model.dropout.training and not model.linear.training

            model = Logits()
            predicate = ltn.Predicate.FromLogits(model,'sigmoid',with_class_indexing=False)
            with torch.no_grad():
                model.linear.weight.zero_()
                model.linear.bias.zero_()
            # A non-indexed predicate needs one truth output per individual.
            model.linear = torch.nn.Linear(2,1)
            result = predicate([x], training=False)
            assert result.tensor.shape == (2,)
        """)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_factories_and_mode_restoration_after_error(self) -> None:
        self.run_torch("""
            import torch
            import ltn

            x = ltn.Variable('x', torch.arange(8,dtype=torch.float32).reshape(2,2,2))
            y = ltn.Variable('y', [[0.2],[0.8],[1.2]])
            predicate = ltn.Predicate.MLP([(2,2),1],hidden_layer_sizes=(4,))
            function = ltn.Function.MLP([(2,2)],(2,3),hidden_layer_sizes=(5,))
            assert isinstance(predicate.model,torch.nn.Module)
            assert predicate([x,y]).tensor.shape == (2,3)
            assert function(x).tensor.shape == (2,2,3)
            assert predicate.trainable_variables and function.trainable_variables
            result = ltn.Function.Lambda(lambda v:v.square())(y)
            torch.testing.assert_close(result.tensor,y.tensor.square())

            class Broken(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.child = torch.nn.Dropout()
                def forward(self, values):
                    assert not self.training and not self.child.training
                    raise ValueError('expected failure')
            model = Broken()
            model.train()
            model.child.eval()
            try:
                ltn.Predicate(model)(y,training=False)
            except ValueError as e:
                assert str(e) == 'expected failure'
            else:
                raise AssertionError('model did not fail')
            assert model.training and not model.child.training
        """)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_logits_reject_invalid_class_indices(self) -> None:
        self.run_torch("""
            import torch
            import ltn

            class Logits(torch.nn.Module):
                def forward(self, inputs):
                    return torch.zeros((inputs.shape[0],3))
            x = ltn.Variable('x',[[0.2],[0.4]])
            for activation in ('sigmoid','softmax'):
                predicate = ltn.Predicate.FromLogits(Logits(),activation)
                for index in (-1,3):
                    try:
                        predicate([x,ltn.Constant([index],False)])
                    except (IndexError,ValueError):
                        pass
                    else:
                        raise AssertionError(f'Invalid class index {index} accepted')

            class MatrixLogits(torch.nn.Module):
                def forward(self, inputs):
                    return torch.arange(6,dtype=torch.float32).reshape(1,2,3).expand(
                        inputs.shape[0],-1,-1
                    )
            predicate = ltn.Predicate.FromLogits(MatrixLogits(),'sigmoid')
            chosen = ltn.Constant([1,2],False)
            torch.testing.assert_close(
                predicate([x,chosen]).tensor,torch.full((2,),5.0).sigmoid()
            )
            empty = ltn.Variable('empty',torch.empty(0,1))
            assert predicate([empty,chosen]).tensor.shape == (0,)
        """)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_mlp_rejects_wrong_feature_shape(self) -> None:
        self.run_torch("""
            import torch
            import ltn

            wrong_shape = ltn.Variable('flat',torch.ones((2,4)))
            for model in (ltn.Predicate.MLP([(2,2)]),ltn.Function.MLP([(2,2)],1)):
                try:
                    model(wrong_shape)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Wrong feature shape silently flattened')
        """)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_quantified_masks_and_empty_model_gradients(self) -> None:
        self.run_torch("""
            import torch
            import ltn
            from ltn.core import Formula

            weight = torch.nn.Parameter(torch.tensor(0.4))
            values = torch.arange(24,dtype=torch.float32).reshape(2,3,4)/24
            x = ltn.Variable('x',torch.zeros(2,1))
            truth = torch.sigmoid(weight*values)
            mask = Formula(torch.tensor([[True,False,True],[False,False,True]]),['x','y'])
            forall = ltn.Wrapper_Quantifier(
                ltn.fuzzy_ops.Aggreg_pMeanError(p=2,stable=False),'forall'
            )
            actual = forall(x,Formula(truth,['x','y','z']),mask=mask)
            expected = torch.stack([
                truth[0,0],torch.ones(4),1-((1-truth[:,2]).square().mean(dim=0)).sqrt()
            ])
            assert actual.free_vars == ['y','z']
            torch.testing.assert_close(actual.tensor,expected)
            grad = torch.autograd.grad(actual.tensor.sum(),weight,retain_graph=True)[0]
            ref = torch.autograd.grad(expected.sum(),weight)[0]
            torch.testing.assert_close(grad,ref)
            assert torch.isfinite(grad)
            custom = ltn.Wrapper_Quantifier(lambda t,axis:torch.mean(t,dim=axis),'forall')
            actual = custom(x,Formula(truth,['x','y','z']),mask=mask)
            expected = torch.stack([truth[0,0],torch.ones(4),truth[:,2].mean(dim=0)])
            torch.testing.assert_close(actual.tensor,expected)

            model = torch.nn.Linear(1,1)
            empty = ltn.Variable('empty',torch.zeros(0,1))
            predicate = ltn.Predicate.Lambda(lambda values:model(values).sigmoid())
            result = forall(empty,predicate(empty))
            assert result.tensor == 1
            grads = torch.autograd.grad(result.tensor,list(model.parameters()))
            assert all(torch.isfinite(g).all() and (g==0).all() for g in grads)
        """)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_torch_optimizers_keep_propositions_in_truth_range(self) -> None:
        self.run_torch("""
            import torch
            import ltn

            # like Keras optimizers with TensorFlow, any torch optimizer applies the constraint
            for optimizer_class in (torch.optim.SGD, torch.optim.Adam):
                a = ltn.Proposition(0.5, trainable=True)
                b = ltn.Proposition(0.5, trainable=True)
                optimizer = optimizer_class([a.tensor, b.tensor], lr=5.0)
                loss = b.tensor - a.tensor
                loss.backward()
                optimizer.step()
                assert a.tensor.item() == 1.0 and b.tensor.item() == 0.0, (a.tensor, b.tensor)
        """)


class TestIndexedFromLogits(unittest.TestCase):
    def test_missing_index_before_model_call(self) -> None:
        import ltn

        def unexpected_call(inputs: object) -> None:
            self.fail("Missing class indices must be caught before running the logits model.")

        x = ltn.Variable("x", [[0.2, 0.8]])
        for activation in ("sigmoid", "softmax"):
            predicate = ltn.log.Predicate.FromLogits(unexpected_call, activation)
            for call in (predicate, predicate.log, predicate.nlog):
                for inputs in (x, [x], (x,), []):
                    with self.assertRaisesRegex(ValueError, "Missing class index.*class_index"):
                        call(inputs)

            for inputs in (x.tensor, [x.tensor], (x.tensor,), []):
                with self.assertRaisesRegex(ValueError, "Missing class index.*class_index"):
                    predicate.model(inputs)

    def test_empty_index_tuple(self) -> None:
        import ltn

        x = ltn.Variable("x", [[0.2, 0.8]])
        labels = ltn.Variable("labels", [[]])
        predicate = ltn.Predicate.FromLogits(lambda values: values, "softmax")
        for call, inputs in (
            (predicate, [x, labels]),
            (predicate.model, [x.tensor, labels.tensor]),
        ):
            with self.assertRaisesRegex((ValueError, *ltn.ops.shape_error), "Class indices"):
                call(inputs)

    def test_class_indices_before_float32_conversion(self) -> None:
        import numpy as np

        import ltn

        x = ltn.Variable("x", [[0.2, 0.8]])
        predicate = ltn.log.Predicate.FromLogits(lambda values: values, "softmax")
        for value in (False, True, np.bool_(True), 1.0000000001, np.float64(1.0000000001)):
            for label in (ltn.Constant(value, False), ltn.Variable("y", [value])):
                # The same data must remain valid as ordinary float32 features.
                self.assertEqual(label.tensor.dtype, ltn.ops.float32)
                for call in (predicate, predicate.log, predicate.nlog):
                    with (
                        self.subTest(label=label, call=call),
                        self.assertRaisesRegex(ValueError, "Class indices"),
                    ):
                        call([x, label])
        for values in (np.array([False]), np.array([1.0000000001])):
            for source in (values, ltn.ops.constant(values)):
                with self.assertRaisesRegex((ValueError, *ltn.ops.shape_error), "Class indices"):
                    predicate([x, ltn.Variable("y", source)])

        expected = ltn.ops.softmax(x.tensor)[:, 1]
        for value in (1, 1.0, np.int64(1), np.float64(1)):
            result = predicate([x, ltn.Constant(value, False)])
            np.testing.assert_allclose(result.tensor, expected)
        scalar = ltn.core.Term(ltn.ops.constant(1), [])
        np.testing.assert_allclose(predicate([x, scalar]).tensor, expected)

    def test_labels_are_checked_before_casting(self) -> None:
        import numpy as np

        import ltn

        x = ltn.Variable("x", [[0.2, 0.8]])
        predicate = ltn.log.Predicate.FromLogits(lambda values: values, "softmax")
        predicate([x, ltn.Constant(0, False)])
        for value in (0.5, 1 + 1e-10, np.nan, np.inf, -np.inf, -1, 2, 2**32):
            label = ltn.core.Term(ltn.ops.constant(np.array([value], dtype=np.float64)), [])
            for call in (predicate, predicate.log, predicate.nlog):
                with (
                    self.subTest(value=value, call=call),
                    self.assertRaisesRegex((ValueError, *ltn.ops.shape_error), "Class indices"),
                ):
                    call([x, label])

    def test_multiple_inputs_and_index_tuple(self) -> None:
        import numpy as np

        import ltn

        x = ltn.Variable("x", [[1.0, 0.0], [1.0, 1.0]])
        y = ltn.Constant([2.0, 3.0], False)
        predicate = ltn.Predicate.FromLogits(lambda args: ltn.ops.stack(args, axis=1), "sigmoid")
        result = predicate((x, y, ltn.Constant([0, 1], False)))
        self.assertEqual(result.free_vars, ["x"])
        np.testing.assert_allclose(result.tensor, [0.5, 1 / (1 + np.exp(-1.0))], atol=1e-6)
