# Learning impact of accurate gradient accumulation — 2026-12-04

All **30 runs completed**, forming 15 native/accurate pairs. Within every pair,
the final models made **identical classification decisions on all 32,768 test
pairs**. The largest probability difference was **8.58465×10⁻⁶**. Correcting
parameter-gradient accumulation produced very small continuous-score changes,
without demonstrating a production learning-accuracy blocker on this task.

This follows [Samy's question on #66](https://github.com/logictensornetworks/logictensornetworks/issues/66#issuecomment-7393344972).
It compares two **PyTorch accumulation paths** on one controlled neuro-symbolic
task, not TensorFlow versus PyTorch predictive quality. The earlier stress-test
precision failures remain valid; their practical learning impact is a separate
question.

## What was compared

The model learns whether one entity ranks above another from eight observed
features. A latent linear score generates the true relation, but the model only
receives sparse positive/negative comparisons. Its sigmoid predicate has 17
unconstrained parameters; transitivity is a learned constraint, not built into
the architecture. This is a synthetic, linearly representable relation-completion
task. It is useful for isolating a numerical effect, and is deliberately not
presented as a real-world dataset or a comprehensive NeSy evaluation.

Training, validation and test entity pools are disjoint: 4,096 / 512 / 1,024
entities, with 4,096 / 16,384 / 32,768 labeled pairs. Each sampled unordered pair
contributes both directed labels, making the evaluation balanced. Training uses
256 labeled examples per update. A randomly selected training pivot supplies
the rule `forall x,y: (R(x,z) & R(z,y)) => R(x,y)`. Its dense consequent evaluates
all `N²` pairs at domain sizes 128, 2,048 and 4,096. Sampling the pivot avoids an
`N³` tensor while retaining the large matrix-product gradient path.

Each native/accurate pair has the same float32 forward calculation, initial
parameters, supervised batches, domain samples, pivots, and Adam optimizer at
learning rate 0.01. The sole numerical intervention accumulates each linear
call's weight and bias gradients in bounded float64 chunks, then casts them
back to float32. Native input gradients and all LTN logical operators remain
unchanged. No production LTN code is modified.

The five paired seeds are 11, 23, 37, 53 and 71; each arm runs 400 updates.
Validation is recorded every 50 updates, and final models are evaluated on the
test split through one common NumPy float64 evaluator. We measure accuracy,
AUROC, Brier score, class recalls, prediction prevalence, fuzzy transitivity and
crisp conditional violations. Antecedent counts expose vacuous satisfaction.
Test prediction disagreement is measured directly between paired learned models.

The [protocol](learning-precision-protocol.md) records choices and the validation-only
pilot decision before the main matrix. The native pilot reaches validation
accuracy 99.213% and AUROC 0.999787. Its AUROC gain from updates 300 to 400 is
0.000250, below the prespecified extension threshold. Brier score is still
improving, so 400 updates should not be described as complete convergence of
every measure.

Hardware is the same CPU allocation as the earlier study: AMD EPYC 9V45, four
CPUs of cgroup quota, 16 GiB memory limit; no GPU. Software: Python 3.12.14,
PyTorch 2.15.0+cpu, NumPy 2.5.4. Fresh workers run serially with four CPU threads,
one inter-op thread, an 8 GiB sampled RSS cap and a 1,200-second timeout.

## Positive control: the intervention corrects the original error

The original `forall x: exists y: R(x,y)` calculation is repeated against the
independent float64 analytical reference. That reference passes finite differences
for every parameter on a small rectangular domain. Forward logits and satisfaction
are exactly identical in the native and accurate arms.

| Cartesian pairs | Native max weight-gradient error | Accurate max weight-gradient error |
| --- | ---: | ---: |
| 2,048² | 2.48×10⁻⁴ | 6.30×10⁻⁹ |
| 4,096² | 1.08×10⁻³ | 5.44×10⁻⁹ |

Accurate accumulation passes the unchanged `rtol=3e-4, atol=3e-6` check against
float64 in both controls. Native accumulation fails it. These are gradient
correctness controls; they make no claim about prediction quality by themselves.

## Main learning results

The table reports native means over five seeds. Accuracy's `±` is the sample
standard deviation in percentage points; accurate-arm accuracy is identical for
every seed. Differences are accurate minus native, and lower Brier is better.

| Domain size | Native test accuracy (%) | Native mean AUROC | Mean Brier difference | Largest test probability difference |
| --- | ---: | ---: | ---: | ---: |
| 128 | 99.1193 ± 0.0751 | 0.999769516 | +2.09×10⁻¹⁰ | 2.38×10⁻⁷ |
| 2,048 | 99.1217 ± 0.0833 | 0.999771155 | −1.82×10⁻⁸ | 1.97×10⁻⁶ |
| 4,096 | 99.1223 ± 0.0822 | 0.999771181 | −4.95×10⁻⁷ | 8.58×10⁻⁶ |

At `N=4096`, the mean Brier decrease is about **0.26% of the native across-seed
standard deviation** of 1.92×10⁻⁴. Its descriptive paired 95% interval is
[−5.06×10⁻⁷, −4.83×10⁻⁷]: a consistent but small change in this experiment.
Mean paired AUROC differences range from −7.45×10⁻¹⁰ to +6.71×10⁻⁹.
The [paired predictions](learning-precision-2026-12-04/paired_predictions.csv)
directly record zero final decision disagreement for every pair.

![Paired final test quality](learning-precision-2026-12-04/paired-final-quality.png)

The models did not satisfy the rule by predicting every relation false. At
`N=4096`, native positive/negative class accuracies average 98.904%/99.341%,
with predicted positive prevalence 49.781% on the balanced test set. Class
accuracies, prediction prevalence and crisp transitivity violation counts are
identical within each final pair. Fuzzy transitivity satisfaction averages
0.969503; its paired mean change is +4.48×10⁻⁷, compared with native seed SD
4.60×10⁻⁴. Full counts and conditional rates are retained in the
[metric summaries](learning-precision-2026-12-04/summary.csv).

### Learning trajectories

The trajectories are close but not numerically identical. The largest recorded
validation-accuracy difference occurs for `N=4096`, seed 23, at update 100:
a difference of two correct classifications out of 16,384, or **0.0122 percentage points**.
This is an accuracy-count difference, not a measurement of per-example
validation disagreement.

At the saved 50-update checkpoints, every arm first reaches validation AUROC
≥0.99 at update 100. Accuracy ≥99% is first recorded at 350 or 400 updates,
or remains unreached for seed 53, with the same outcome within each pair.
This resolution does not establish identical progress between checkpoints or
complete convergence of every metric.

![Validation learning curves](learning-precision-2026-12-04/validation-learning.png)

### Gradient differences on the actual learning objective

The original control corrects a large numerical discrepancy, but the application
has a different objective and much smaller measured gradient differences. At
initialization, the largest native/accurate absolute difference across the
five `N=4096` seeds is 1.14×10⁻⁶.

An [additional learned-weight diagnostic](learning-precision-2026-12-04/final-gradient-diagnostics.json)
restores each of the 15 native final models and evaluates the next deterministic
training batch, indexed 400, through both accumulation paths. All forward
values are exactly identical, and parameters remain unchanged. The largest
absolute gradient difference is **2.75×10⁻⁶**; the largest relative-L2 difference
is **7.42×10⁻⁵**. This is one post-training batch per model, not the historical
maximum during learning. It was added after the main experiment started and
did not change training, stopping or model selection.

## What this changes

Keep [#66](https://github.com/logictensornetworks/logictensornetworks/issues/66)
as a numerical-accuracy investigation. This task provides no demonstrated
production learning-accuracy blocker requiring the experimental backward to
become the default. It also does **not** show that learning tolerates the
original control's approximately 0.93% component error: the measured application
discrepancies are much smaller, and the relative-error measures differ.

The [CPU performance findings](backend-performance.md) still motivate reducing
Torch's Python overhead for large ground-fact collections and preserving
TensorFlow's compiled path. This accumulation study does not rank their held-out
predictive quality. That requires the same learning task on both frameworks;
GPU/device performance also remains unmeasured here.

## Interpretation limits

Five seeds on one fixed dataset quantify a limited amount of training variation.
The thousands of correlated test pairs and triples are not independent training
replications. Descriptive paired intervals are not equivalence tests. Results
do not establish behavior for deep predicates, other optimizers, harder/noisy
relations, other fuzzy objectives, accelerators, or different reduction kernels.

## Verification and reproduction

All 17 targeted tests passed, covering the custom backward, finite differences,
chunk boundaries, data/schedule isolation, native LTN value/gradient agreement,
AUROC ties, and vacuous constraints. Tests were written and observed failing
before the corresponding implementations. Torch-only CI jobs include them.

Numerical training/evaluation code matches revision
`277c7bf7ad89c2b4e247139a9473413a63542d09`. A plot-footer formatting change made
after startup did not change or execute any numerical function in the workers;
the [source verification](learning-precision-2026-12-04/source-verification.json)
records the hashes and verifies identical numerical function syntax trees.
Plot/report formatting fixes are in `63c54ec81702ecd61d6dae0c277811eee8fc3b1c`;
all 11 CI jobs passed at that revision. No numerical training code was changed
to obtain the completed results.

The [reproduction guide](../benchmarks/learning_precision_README.md) gives setup,
controls, pilot, main and summary commands. The
[artifact directory](learning-precision-2026-12-04/) retains positive controls,
pilot/capacity/smoke checks, complete main records, paired summaries and figures.

- [Complete raw records and derived summaries](learning-precision-2026-12-04/combined_results.json)
  preserve all 30 runs, parameters, first gradients and learning curves.
- [Per-seed metric differences](learning-precision-2026-12-04/paired_metrics.csv)
  and [prediction/gradient summaries](learning-precision-2026-12-04/prediction_summary.csv)
  retain the unrounded measurements.
- Positive-control records: [2,048² pairs](learning-precision-2026-12-04/positive-control-2048.json)
  and [4,096² pairs](learning-precision-2026-12-04/positive-control-4096.json).
- Vector figures: [final quality](learning-precision-2026-12-04/paired-final-quality.svg)
  and [validation curves](learning-precision-2026-12-04/validation-learning.svg).
