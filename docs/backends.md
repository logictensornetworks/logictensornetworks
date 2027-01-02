# Using TensorFlow and PyTorch

Install one backend explicitly:

```bash
pip install "ltn[tensorflow,parser]"
# Or:
pip install "ltn[torch,parser]"
```

The base package depends only on NumPy. The `parser` extra adds Lark and can read
TPTP without either tensor framework installed. Evaluation and learning need a
backend. PyTorch publishes CPU and accelerator builds separately; to select a
specific build, follow its [installation instructions](https://pytorch.org/get-started/locally/)
before installing the LTN extra.

PyTorch 2.4.1 or newer is required for compatibility with NumPy 2 wheels.

TensorFlow is the default. To use PyTorch, call `ltn.set_backend("torch")`
immediately after `import ltn`, before accessing runtime classes such as
`ltn.Constant` or importing `ltn.core`, `ltn.fuzzy_ops` or `Grounding`. Alternatively,
set `LTN_BACKEND=torch` before starting Python. `ltn.get_backend()` reports the
selection. Importing `ltn` or parsing a TPTP problem does not initialize a backend.
After runtime initialization, selecting a different backend raises `RuntimeError`;
selecting the current backend again is allowed. Use separate processes when
comparing backends.

## Train a PyTorch model with a textual rule

This complete example learns to satisfy `p` for two samples. The model returns
logits; `Predicate.FromLogits` supplies the sigmoid and preserves access to logits
for log-space operators (`ltn.log`). As with other models, a logits model receives
a tensor for a single input and a list for several.

```python
import ltn

ltn.set_backend("torch")
import torch
from ltn.parser import Grounding, tptp


class Score(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)

    def forward(self, inputs):
        return self.linear(inputs)


problem = tptp.parse("""
    tff(sample_type, type, sample: $tType).
    tff(p_type, type, p: sample > $o).
    tff(rule, axiom, ! [X: sample] : p(X)).
""")
grounding = Grounding(
    problem,
    domains={"sample": [ltn.Constant([0.2], False), ltn.Constant([0.8], False)]},
)
grounding.predicates["p"] = ltn.Predicate.FromLogits(Score(), "sigmoid", with_class_indexing=False)
optimizer = torch.optim.SGD(grounding.trainable_variables, lr=1.0)
before = grounding.sat().item()
for _ in range(20):
    optimizer.zero_grad()
    loss = 1 - grounding.sat()
    loss.backward()
    optimizer.step()
after = grounding.sat().item()
assert after > before
print(f"Satisfaction: {before:.6f} -> {after:.6f}")
```

Output with PyTorch 2.15 on CPU:

```text
Satisfaction: 0.499900 -> 0.947696
```

`grounding.sat()` returns a native scalar tensor; formula evaluation exposes one
through `.tensor`. No conversion to NumPy is needed to differentiate. Reevaluate
the formula each optimization step so that PyTorch builds a fresh autograd graph.

## Models and training

The Real Logic API is shared: constants, variables, Cartesian broadcasting,
`ltn.diag`, fuzzy connectives, quantifiers and TPTP groundings use the same
constructors on both backends. `Predicate` and `Function` accept models from the
selected framework: Keras models on TensorFlow or `torch.nn.Module` on PyTorch.
Their `MLP` and `Lambda` factories, and `Predicate.FromLogits`, create the appropriate
native implementation. The weightless `Predicate.Sigmoid` and `Predicate.Softmax` take a term
of logits from either framework. Custom callables must use operations from that same framework.
`trainable_variables` contains native variables or parameters for its optimizer.

On PyTorch, place model parameters and domain tensors on the same device. LTN
copies fixed CPU scalar truths (including reductions with `keepdims=True`) and
fixed CPU quantifier masks to the formula’s accelerator, leaving the originals
unchanged. Other CPU vectors, tensors requiring gradients and frozen
`torch.nn.Parameter` objects keep their explicit placement.

Existing TensorFlow programs continue to use `tf.GradientTape` and Keras
optimizers. Build variables from trainable constants inside the tape, as in the
[tutorials](../tutorials/README.md). PyTorch programs use `.backward()` or
`torch.autograd.grad` and `torch.optim`; build dependent expressions during each
step. The notebook tutorials and existing experiments remain TensorFlow examples.

For parser groundings, `grounding.train(steps, optimizer=...)` maximizes
satisfaction using the selected backend, and `grounding.refute(...)` searches for
a counterexample. Pass a Keras optimizer on TensorFlow or a `torch.optim` optimizer
on PyTorch. Both use the same formula semantics and domain configuration; see the
[parser guide](../ltn/parser/README.md) for their return values and options.

On TensorFlow, `reuse_graph=True` retains the traced training step and optimizer.
On PyTorch, there is no graph to keep: it retains the optimizer, and each step builds
a fresh autograd graph. Replacing trainable parameters requires a new optimizer.
Trainable propositions stay in `[0, 1]` on both backends: Keras optimizers apply the
variable's constraint, and LTN registers a hook that clips them after every
`torch.optim` step, including in custom training loops.

Log-space LTN (`ltn.log`) works on both backends.
