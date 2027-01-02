# log-LTN

`ltn.log` grounds formulas with **log truth degrees**, in (-inf, 0], instead of truth degrees in
[0, 1]. Products of many small truth degrees underflow to 0 in float32, and their gradients
vanish or turn into NaN. Their logs are sums, which stay well-behaved. The method is described in
Badreddine et al., [logLTN: Differentiable Fuzzy Logic in the Logarithm
Space](https://arxiv.org/abs/2306.14546).

## Semantics

log-LTN uses the product t-norm and the maximum t-conorm, which are simple in log space:

| | LTN | log-LTN (`ltn.log.fuzzy_ops`) |
|---|---|---|
| `not A` | `1 - A` | `Not_Std`: `log(1 - exp(log A))`, see below |
| `A and B` | `A * B` | `And_Sum`: `log A + log B` |
| `A or B` | `max(A, B)` | `Or_LogMeanExp(alpha)`: a smooth max (or `Or_Max`) |
| `forall x` | product | `Aggreg_Mean`: mean of log truth degrees (or `Aggreg_Sum`, the product) |
| `exists x` | max | `Aggreg_LogMeanExp(alpha)`: a smooth max (or `Aggreg_Max`) |

- **Smooth max.** For positive `alpha`, `LogMeanExp` lies in `[max - log(n)/alpha, max]`.
  Larger values bring it closer to the maximum, with sparser gradients. Negative values
  give a smooth minimum. Both `Or_LogMeanExp` and `Aggreg_LogMeanExp` require a finite,
  nonzero real scalar `alpha`, whether set at construction or supplied to a call.
  A false entry (`-inf`) dominates a smooth minimum. For this case and all-false
  groups the result stays `-inf` and the gradient is zero.
- **Universal quantifier.** `Aggreg_Mean` averages log truth degrees (a geometric mean of truth
  degrees), so a formula weighs the same in the loss whatever the size of its domain.
- **Empty domains.** Over an empty domain (e.g. a mask that guards nothing), `forall` is
  `log(1) = 0` and `exists` is `log(0) = -inf`.

## Negation normal form

Prefer formulas in **negation normal form**: rewrite `A -> B` as `not A or B`, and push negations
down to the predicates with De Morgan's laws. Then ground each predicate with `P.log(...)` or its
negation with `P.nlog(...)`, which returns `log(1 - P(...))` computed exactly from the logits.

The paper shows that, with these semantics, the satisfaction of the rewritten formula is a lower
bound of the satisfaction of the original one.

To negate a formula that is not an atom, use `log.fuzzy_ops.Not_Std()`. It computes
`log(1 - exp(x))` stably (`log.fuzzy_ops.log1mexp`), but cannot recover precision that is already
lost: a formula whose truth degree rounds to 1 has a log truth degree of 0, and nothing tells how
false its negation is. As in `ltn.fuzzy_ops`, `stable=True` (the default) scales truth degrees by
`1 - eps` first, so that the negation stays finite, at `log(eps)` at worst.

## Predicates

`ltn.log.Predicate` is an `ltn.Predicate` with two more methods, `log` and `nlog`. Calling it
directly still returns truth degrees in [0, 1].

For a classifier, compute its logits with an `ltn.Function`, and turn them into truth degrees
with the weightless predicates `ltn.log.Predicate.Softmax()` (exclusive classes) or
`ltn.log.Predicate.Sigmoid()` (independent classes, or one logit per individual), called as
`P([logits(x), class_index])`, or `P(logits(x))` for a single logit. They compute `log` and
`nlog` stably from the logits (with `log_sigmoid`/`log_softmax`, and with the paper's stable
reformulations of the log-negations for `nlog`). See `ltn.Predicate.Softmax` for how the class
index broadcasts. `ltn.log.Predicate.FromLogits` does the same for `ltn.Predicate.FromLogits`.
For other predicates, `log` and `nlog` clip the truth degrees away from 0 and 1 first, as the
stable operators of `ltn.fuzzy_ops` do.

## Example

`ltn.log` works on both backends; this example uses TensorFlow.

```python
import numpy as np
import tensorflow as tf

import ltn
from ltn import log

tf.keras.utils.set_random_seed(0)
x = ltn.Variable("x", np.random.normal(size=(8, 2)))
labels = ltn.Variable("l", [0, 1, 2])
class_logits = ltn.Function(tf.keras.layers.Dense(3))
big_logit = ltn.Function(tf.keras.layers.Dense(1))
C = log.Predicate.Softmax()
Big = log.Predicate.Sigmoid()

And = log.Wrapper_Connective(log.fuzzy_ops.And_Sum())
Or = log.Wrapper_Connective(log.fuzzy_ops.Or_LogMeanExp(alpha=2.0))
Forall = log.Wrapper_Quantifier(log.fuzzy_ops.Aggreg_Mean(), semantics="forall")
Exists = log.Wrapper_Quantifier(log.fuzzy_ops.Aggreg_LogMeanExp(alpha=2.0), semantics="exists")

# forall x: C(x, l) -> Big(x), in negation normal form: forall x: not C(x, l) or Big(x)
phi = Forall(x, Or(C.nlog([class_logits(x), labels]), Big.log(big_logit(x))))
print(phi)
print(phi.sat())
```

```
ltn.LogFormula(tensor=[-0.5271878  -0.58045155 -0.8452102 ], free_vars=['l'])
ltn.Formula(tensor=[0.59026253 0.5596456  0.42946708], free_vars=['l'])
```

`LogFormula.sat()` converts back to truth degrees. Log formulas and LTN formulas don't mix: the
`ltn.log` wrappers only accept `LogFormula`s, and the `ltn` wrappers only accept `Formula`s.

To train, aggregate the closed formulas of the knowledge base, for example with
`log.Wrapper_Formula_Aggregator(log.fuzzy_ops.Aggreg_Mean())`, and minimize the negative log
satisfaction, `-sat_agg.tensor`.
