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
                    assert isinstance(inputs, list)
                    self.observed.append((self.training,self.dropout.training,self.linear.training))
                    return self.linear(self.dropout(inputs[0])) * scale + offset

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
