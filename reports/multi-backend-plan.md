# TensorFlow and PyTorch architecture

Internal implementation note for #64. Public installation, backend selection and
an executable PyTorch example are in [Using backends](../docs/backends.md).
The existing notebook tutorials continue to use TensorFlow.

## Boundary and selection

Real Logic has one implementation. The core tracks free variables, broadcasts
arguments, implements diagonal quantification and wraps formulas independently
of the selected tensor framework. Tensor operations, model factories and training
steps have TensorFlow and PyTorch adapters.

| Layer | Files | Responsibility |
| --- | --- | --- |
| Selection | `ltn/backend.py`, `ltn/__init__.py` | Lazy runtime imports; process-wide backend choice |
| Tensor operations | `ltn/ops/{tensorflow,torch}.py` | Native tensors, shape/broadcast/index operations, reductions and differentiation support |
| Models | `ltn/nn/{tensorflow,torch}.py` | Keras or `nn.Module` factories, logits, parameter collection and call-mode handling |
| Real Logic | `ltn/core.py`, `ltn/fuzzy_ops.py`, `ltn/utils.py` | Shared expressions, connectives, dense masked aggregation and equality predicates |
| Log-space LTN | `ltn/log/` | Shared log-space predicates, connectives and quantifiers, through `ltn.ops` |
| Syntax | `ltn/parser/tree.py`, `tptp.py`, `tptp.lark` | Backend-free parsing, types, signatures and reader-specific normalization |
| Grounding | `ltn/parser/grounding.py` | Shared symbol/domain management, evaluation and satisfaction/refutation objectives |
| Optimization | `ltn/training/{tensorflow,torch}.py` | Native optimizers, gradient steps and backend-specific reuse behavior |

TensorFlow remains the default. `ltn.set_backend("torch")` or
`LTN_BACKEND=torch` selects PyTorch before the first runtime access. Importing
`ltn` and parsing a problem do not load a framework. Runtime initialization fixes
the backend; selecting the same backend again is harmless, while changing it
raises an error. This prevents existing tensors, models and imported adapters
from silently mixing frameworks. Backend comparisons run in separate processes.

The shared typed syntax tree still has no framework dependency. TPTP defaults and
excluded numeric constructs remain in its reader's private `_TFFProblem`, not in
the shared validator or tensor adapters. Both engines therefore evaluate the
same prepared AST and use the same typed domains and bounded Herbrand terms.

## Gradients, models and optimization

Expressions keep native tensors attached to the framework's autograd machinery.
Broadcasting, gathering, typed-domain stacking and projection functions must not
round-trip through NumPy. `trainable_variables` exposes TensorFlow variables or
PyTorch parameters, deduplicated where symbols share a parameter.

Model factories use Keras on TensorFlow and `torch.nn.Module` on PyTorch.
Custom modules retain their native parameters. Logits models receive a tensor for
one argument and a list for several, like other models (#75). Evaluation/training mode is
forwarded by the adapter and restored after calls, including heterogeneous
PyTorch submodule modes.

Quantifiers and fuzzy operators use a shared dense mask path. Tests cover empty
guards, mask broadcasting, reduction axes and finite gradients; any native
framework support needed by existing callers belongs in its ops adapter.

Grounding optimization stays behind training adapters. TensorFlow keeps
`GradientTape`, Keras optimizers and traced steps. PyTorch runs eager forward and
backward passes with native optimizers. Default optimizers are created after the
first forward pass so lazily created model parameters participate in learning.
Proposition constraints: Keras optimizers apply `tf.Variable.constraint`. On PyTorch,
`ops.torch.variable` stores the constraint on the parameter, and a global
`register_optimizer_step_post_hook` in `ltn/ops/torch.py` applies it after every
`torch.optim` step, so custom loops behave like Keras.

`reuse_graph=True` preserves the TensorFlow traced step and optimizer. For
PyTorch it preserves only the optimizer state: there is no autograd graph to keep,
and `torch.compile` is not used (#86). Each eager step rereads the
current grounding. Replacing parameter objects requires a fresh optimizer.
Training returns the last pre-update satisfaction; refutation reevaluates its
final satisfaction and query truth after the last update.

## Packaging and CI

NumPy is the only unconditional dependency. `tensorflow` and `torch` are separate
extras, with minimum versions 2.15 and 2.4.1 respectively. `parser` adds Lark and is
usable without a framework. A Torch-only install must neither install TensorFlow
nor import it. The lock contains optional dependencies for both frameworks;
selecting an extra controls which are installed.

The PyTorch minimum covers NumPy 2 wheel compatibility, including the fix tracked
in [PyTorch #131668](https://github.com/pytorch/pytorch/issues/131668). The minimum
and latest versions both run in CI so the advertised lower bound stays exercised.

CI resolves framework versions afresh to catch upstream releases. CPU Torch is
installed from PyTorch's CPU index before installing the project extras. Each
runtime job imports its required frameworks before pytest, so absent dependencies
cannot turn an intended backend check into a successful skip.

| Job | Environment | Coverage |
| --- | --- | --- |
| Lint | Linux, dev group only | Ruff and runner-recovery policy tests |
| TensorFlow latest | Linux Python 3.10–3.13; macOS Python 3.13 | Complete suite, legacy TensorFlow APIs, tutorials and built-wheel parser check |
| TensorFlow 2.15 / Keras 2 | Linux and macOS Python 3.11 | Same suite on the oldest supported TensorFlow generation |
| Torch only | Linux Python 3.12, CPU Torch 2.4.1 and latest; TensorFlow absent | `test_backend*.py`, framework-independent `test_tff.py`, NumPy conversion, installed-wheel runtime and grammar check |
| Backend parity | Linux Python 3.12, TensorFlow and CPU Torch | All backend tests, including values and derivatives against common reference computations |

The legacy tests explicitly import TensorFlow, so they are not collected by the
Torch-only job. New backend tests use isolated processes, skip only an unavailable
framework, and cover selection/import isolation, model calls, native gradients,
masked fuzzy operations, typed grounding, learning and refutation. The dual
framework job ensures both numerical implementations execute. It does not rely
on matching randomized model initializations between frameworks.

## Scope

TensorFlow 2.15/Keras 2 and current Keras remain supported. The backend adapters
avoid a Keras 3 dependency in shared code. JAX, runtime backend switching and a
plugin registration system are outside this change. Existing experiments are not
rewritten, and this package does not promise API identity with the independent
[LTNtorch project](https://github.com/tommasocarraro/LTNtorch).
