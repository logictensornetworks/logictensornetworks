"""The same typed neural rule has matching values, gradients and SGD updates."""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import unittest

import numpy as np

PROGRAM = r"""
import json
import os
import ltn
from ltn.parser import Grounding, tptp

backend = os.environ['LTN_BACKEND']
if backend == 'tensorflow':
    import tensorflow as native
    class Model(native.keras.Model):
        def __init__(self):
            super().__init__()
            self.weight = self.add_weight(
                shape=(2,), initializer=native.keras.initializers.Constant([.7,-.2])
            )
        def call(self, values):
            samples, labels = values
            return native.sigmoid(native.reduce_sum(samples * self.weight,axis=1)-labels[:,0])
    array = lambda value: value.numpy().tolist()
    optimizer = lambda params: native.keras.optimizers.SGD(.05)
else:
    import torch as native
    class Model(native.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = native.nn.Parameter(native.tensor([.7,-.2]))
        def forward(self, values):
            samples, labels = values
            return native.sigmoid((samples * self.weight).sum(dim=1)-labels[:,0])
    array = lambda value: value.detach().cpu().numpy().tolist()
    optimizer = lambda params: native.optim.SGD(params,lr=.05)

problem = tptp.parse('''
tff(s,type,sample:$tType).
tff(l,type,label:$tType).
tff(p,type,p:(sample*label)>$o).
tff(rule,axiom,![X:sample]:?[Y:label]:p(X,Y)).
''')
samples = [ltn.Constant([.2,.4], True),ltn.Constant([.6,-.1], True)]
labels = [ltn.Constant([v], True) for v in [-.5,.3,1.]]
grounding = Grounding(problem,domains={'sample':samples,'label':labels})
model = Model()
grounding.predicates['p'] = ltn.Predicate(model)
parameters = [c.tensor for c in samples+labels] + [model.weight]
if backend == 'tensorflow':
    with native.GradientTape() as tape:
        satisfaction = grounding.sat(tape=tape)
    gradients = tape.gradient(satisfaction,parameters)
else:
    satisfaction = grounding.sat()
    gradients = native.autograd.grad(satisfaction,parameters)
result = {'before':array(satisfaction),'gradients':[array(g) for g in gradients]}
grounding.train(3,optimizer=optimizer(parameters),reuse_graph=True)
result['after'] = array(grounding.sat())
result['parameters'] = [array(p) for p in parameters]
assert result['after'] > result['before']
print(json.dumps(result))
"""


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("tensorflow", "torch", "lark")),
    "This parity test requires both frameworks and the parser extra",
)
class TestBackendParity(unittest.TestCase):
    def test_typed_neural_values_gradients_and_training(self) -> None:
        results = []
        for backend in ("tensorflow", "torch"):
            process = subprocess.run(
                [sys.executable, "-c", PROGRAM],
                cwd=pathlib.Path(__file__).parents[1],
                env={**os.environ, "LTN_BACKEND": backend, "TF_CPP_MIN_LOG_LEVEL": "3"},
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            results.append(json.loads(process.stdout.splitlines()[-1]))
        left, right = results
        for key in ("before", "after"):
            np.testing.assert_allclose(left[key], right[key], rtol=1e-5, atol=1e-7)
        for key in ("gradients", "parameters"):
            for tf_value, torch_value in zip(left[key], right[key], strict=True):
                np.testing.assert_allclose(tf_value, torch_value, rtol=1e-5, atol=1e-7)
