# Practical impact of Cartesian gradient accumulation

This experiment addresses [Samy's question on #66](https://github.com/logictensornetworks/logictensornetworks/issues/66#issuecomment-7393344972):
do the numerical differences observed in large float32 gradient reductions change
what a neuro-symbolic model learns enough to justify an accuracy intervention?
The original performance comparison established a precision difference, but did
not establish degraded prediction quality or convergence.

## Design fixed before the main comparison

The controlled task learns a ranking relation from sparse comparisons between
entities with eight observed features. A fixed latent linear score defines the
ground-truth order. A 17-parameter sigmoid relation receives the concatenated
features of two entities. Its parameters are unconstrained; transitivity is a
training rule, not enforced by the architecture. This is a synthetic relation
completion task, not a real-world dataset or a universal application benchmark.

Split entities before constructing examples: 4,096 training, 512 validation and
1,024 test entities. Use one fixed data seed, 20261204. Training has 4,096 balanced
positive/negative labeled pairs; validation has 16,384 and test has 32,768.
Learning uses labeled minibatches of 256. No held-out entity, pair or label enters
the training objective. Different training seeds vary initialization and training
schedules, not the data split.

Each update samples a training pivot `z` and applies
`forall x,y: (R(x,z) & R(z,y)) => R(x,y)` over the selected training domain.
Its consequent is evaluated as one dense `N²`-row matrix product. This exercises
the long weight-gradient accumulation identified in the original stress test
without constructing an `N³` truth tensor. Pivots are sampled without consulting
hidden relation labels. Use stable product conjunction, Reichenbach implication,
and p-mean-error aggregation with `p=2`, including equal formula aggregation of
the supervised and transitivity satisfaction values.

Compare native float32 training with an experimental accurate-accumulation arm:
the same float32 forward, parameters and optimizer, with only the linear weight
and bias gradients accumulated in bounded float64 chunks and cast back once.
This does not implement a production chunked quantifier or change any LTN code.
Initialization, supervised minibatches, pivot choices and domain samples are
identical for each paired seed. Input gradients retain native computation.

Three domain sizes: `N=128`, `2048`, and `4096`. The full-domain case uses the
training domain in canonical order; smaller domains sample sorted subsets without
replacement. Supervised/pivot random streams are independent of domain size.
The five prespecified main seeds are `11, 23, 37, 53, 71`. Adam uses learning rate
0.01 for both arms, with the native defaults otherwise. Start with 400 updates,
validating every 50 updates. A separate pilot seed, 101, uses validation only.

Before the main matrix, use the native-arm, ordinary-domain pilot with seed 101
to check genuine learning and convergence. Inspect class recalls and prediction
prevalence as well as AUROC to expose threshold bias or collapsed predictions.
If validation AUROC at 400 is below 0.90, inspect task/test
correctness before interpreting any precision result. If validation AUROC improves
by more than 0.001 between steps 300 and 400, extend **all main arms** to 800
updates. Record the pilot and any design correction explicitly. Do not select
steps, seeds or hyperparameters based on the separation between precision arms.

## Measurements and checks

Evaluate both arms through the same NumPy float64 evaluator using their actual
learned float32 parameter values. Measure validation learning curves and final
held-out test accuracy, AUROC, Brier score, class-specific accuracy and prediction
prevalence. On 65,536 fixed sampled held-out triples, record fuzzy transitivity
satisfaction, crisp violations, and antecedent counts. Conditional violation
rates are undefined if no antecedent is predicted true; report that explicitly.
These diagnostics expose vacuous satisfaction from predicting every relation false.

Report paired differences in final metrics, decision disagreement, probability
differences, and initial gradient differences. Compare those with across-seed
variation in the native arm. Seeds are the independent training replications;
thousands of correlated pairs/triples are not additional training replications.
Five paired seeds provide limited precision. A null result does not prove
equivalence or rule out effects in other tasks, hardware, models or optimizers.

Before application runs, repeat the original large `forall x: exists y: R(x,y)`
gradient calculation as a positive control against the independently checked
float64 analytical reference. Verify identical native/accurate forward values and
that the accurate adapter corrects the known gradient discrepancy. A benign
application result is interpretable only after showing the intervention works.

Tests first cover the custom backward (including finite differences and chunk
boundaries), split/schedule isolation, logical values and gradients against native
LTN wrappers, and independent evaluation metrics including ties and vacuity.
Workers run serially with four CPU threads and have explicit timeout/RSS limits.
These resource observations are not a repeat of the framework speed comparison.

## Pilot decision recorded before the main matrix

The ordinary-domain native pilot reaches validation AUROC **0.999787** and
accuracy **0.992126** at step 400. AUROC increases by **0.000250** from step 300,
below the prespecified 0.001 extension threshold, so the main matrix stays at
400 updates. Positive/negative class accuracy is **0.990845/0.993408**, and
predicted positive prevalence is **0.498718** on a balanced validation set.
The model is learning the relation without collapsed predictions. Brier score
continues to improve (0.038923 at 300, 0.032872 at 400); the stopping criterion
does not establish convergence of every metric.

The numerical positive control passes at both 2,048² and 4,096² pairs. At 4,096²,
native maximum weight-gradient error against the independent float64 reference is
**0.001082912**; accurate accumulation reduces it to **5.44×10⁻⁹**, with identical
forward values and satisfaction. This verifies the intended intervention before
assessing its effect on learned predictions.
