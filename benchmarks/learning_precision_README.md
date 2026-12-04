# Reproducing the learning-precision comparison

This experiment asks whether the Cartesian float32 gradient differences observed
in [the backend comparison](../reports/backend-performance.md) affect learned
prediction quality. Its design and pilot stopping rule are fixed in the
[experiment protocol](../reports/learning-precision-protocol.md). The task is one
synthetic ranking-relation problem; it does not represent every LTN application.
The [completed learning-impact report](../reports/learning-precision.md) presents
the 30-run results, plots and raw artifacts. Its comparison is between native
and accurate PyTorch accumulation, not TensorFlow/PyTorch predictive equivalence.

The recorded experiment uses source revision
`277c7bf7ad89c2b4e247139a9473413a63542d09`, Python 3.12.14, PyTorch 2.15.0 CPU and
NumPy 2.5.4. Run commands from the checkout root. Training workers and the positive
controls run sequentially; do not overlap them with other CPU experiments or plot
generation. The worker supervisor uses Linux procfs and cgroups.

## Environment and checks

Create a separate checkout and an environment containing PyTorch, NumPy, plotting
dependencies and pytest. TensorFlow is not needed.

```bash
LTN_STUDY_CHECKOUT="$PWD"
git worktree add --detach ../ltn-learning-repro 277c7bf7ad89c2b4e247139a9473413a63542d09
cd ../ltn-learning-repro
uv venv --python 3.12.14 .venv-learning
uv pip install --python .venv-learning/bin/python "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-learning/bin/python -e ".[torch]" "numpy==2.5.4" matplotlib pytest

LTN_BACKEND=torch .venv-learning/bin/python -m pytest \
  test/test_learning_precision_ops.py \
  test/test_learning_precision_task.py \
  test/test_learning_precision_metrics.py
```

These tests cover the custom backward, finite differences and chunk boundaries,
split and schedule isolation, logical values and gradients against native LTN,
and the independent evaluation metrics. They also check tied AUROC rankings and
undefined conditional violations when no antecedent is predicted true.

## Positive controls and pilot

Use fresh output paths. The training runner refuses to reuse a nonempty output
directory. Keep control JSON files alongside the learning results so that an
application comparison can be interpreted together with evidence that the
precision intervention works.

```bash
.venv-learning/bin/python benchmarks/learning_precision_control.py \
  --n 2048 --threads 4 --output /tmp/ltn-learning-repro-controls/2048.json

.venv-learning/bin/python benchmarks/learning_precision_control.py \
  --n 4096 --threads 4 --output /tmp/ltn-learning-repro-controls/4096.json

.venv-learning/bin/python benchmarks/learning_precision.py run \
  --profile pilot --sizes 128 --seeds 101 --steps 400 \
  --output /tmp/ltn-learning-repro-pilot
```

The controls reproduce the original `forall x: exists y: R(x,y)` gradient
calculation and compare it with an independently checked float64 analytical
reference. They verify identical native/accurate forward values and satisfaction,
and check the accurate parameter gradients against the reference. A failed check
exits with an error. The size of the native discrepancy can vary with hardware
and numerical libraries; the controls are correctness checks, not timing tests.

The pilot command runs both precision arms, but the prespecified stopping
decision uses only the native arm's validation AUROC at steps 300 and 400. It
does not evaluate the test split. Class accuracies and predicted prevalence help
detect collapsed predictions. The recorded pilot retained 400 updates; see the
protocol for its measurements, extension threshold and limits on that decision.

## Main matrix

```bash
.venv-learning/bin/python benchmarks/learning_precision.py run \
  --profile main --output /tmp/ltn-learning-repro-main
```

The defaults run 30 isolated workers: domain sizes `128,2048,4096`, seeds
`11,23,37,53,71`, and the two modes `native` and `accurate`. Each worker uses Adam
with learning rate 0.01, 400 updates, validation every 50 updates and four CPU
threads. The supervisor caps each worker at 1,200 seconds and sampled RSS at
8 GiB. It records failed workers and exits unsuccessfully if any worker fails.
`--sizes`, `--seeds`, `--steps`, `--threads`, `--timeout` and `--rss-limit-gib`
override these settings; record deviations from the fixed protocol explicitly.

Both arms use the same float32 forward calculation, trainable parameters and
optimizer. Their initial weights, labeled minibatches, pivots and sampled domains
match within each seed. Only accumulation of the linear **weight and bias
gradients** changes: accurate mode sums bounded float64 chunks and casts back to
float32 once. Input gradients retain native computation. The adapter is confined
to the experiment; it does not modify the LTN runtime or implement chunked
quantifiers.

[The task generator](learning_precision_task.py) constructs the data without
downloads. The runner fixes data seed `20261204`, with disjoint pools of 4,096
training, 512 validation and 1,024 test entities, each with eight features. A fixed
latent linear score labels balanced ordered pairs. There are 4,096 training,
16,384 validation and 32,768 test pairs. Labeled batches contain 256 pairs.
Training also applies a stochastic-pivot transitivity rule over the selected
training domain's Cartesian product. Held-out entities and labels do not enter
the objective.

Both learned models are evaluated through the same NumPy float64 code using
their actual learned float32 parameter values. Evaluation uses fixed held-out
pairs and 65,536 fixed sampled triples. The main profile evaluates the test split
only after training; validation supplies the learning curves.

## Additional learned-weight diagnostic

After the complete matrix finishes, compare native and accurate gradients again
at each saved native model's final parameters, on the next deterministic training
batch. This check was added after the main experiment started. It does not update
parameters, select models or change the stopping rule.

```bash
.venv-learning/bin/python "$LTN_STUDY_CHECKOUT/benchmarks/learning_precision_diagnostics.py" \
  --results /tmp/ltn-learning-repro-main --threads 4 \
  --output /tmp/ltn-learning-repro-main/final-gradient-diagnostics.json
```

The saved checkout path selects this additional script from the final PR;
the pinned numerical training revision predates it. The diagnostic verifies the task/adapter
hashes against the run metadata, requires every matrix job to have succeeded,
and checks exact forward equality at the restored parameters. It records both
complete gradients and the maximum absolute/relative-L2 differences. This is a
single additional batch per model, not a maximum over its training history.

## Summaries and plots

Run the summarizer after all workers finish and `paired_predictions.json` has
been written:

```bash
MPLCONFIGDIR=/tmp/ltn-learning-mpl .venv-learning/bin/python \
  benchmarks/learning_precision_metrics.py /tmp/ltn-learning-repro-main \
  --output /tmp/ltn-learning-repro-summary
```

The run directory retains `metadata.json`, every worker's stdout/stderr under
`logs/`, all success/failure records in `results.jsonl`, and common-evaluator
prediction/initial-gradient comparisons in `paired_predictions.json`. Successful
records include learning curves, initial/final parameters, the first gradient,
final metrics and resource observations. Preserve these raw files with the
control JSON files and the optional learned-weight diagnostic JSON.

The summary directory contains:

- `summary.csv`: matched-seed final metric differences, native/accurate seed
  standard deviations, paired-difference standard errors and descriptive
  Student-t intervals.
- `paired_metrics.csv` and `unavailable_pairs.csv`: individual paired differences
  and missing/failed pairs, respectively.
- `paired_predictions.csv` and `prediction_summary.csv`: decision disagreement,
  probability differences and initial-gradient differences.
- `combined_results.json`: source metadata, complete raw records and derived
  summaries, with definitions of units and statistical limits.
- `validation-learning.svg`/`.png` and `paired-final-quality.svg`/`.png`: validation
  curves and paired final quality with seed differences.

Accuracy and rates use a probability threshold of `>=0.5`. AUROC gives half
credit to ties. Lower Brier score is better. Transitivity diagnostics include
fuzzy satisfaction, crisp violation counts and antecedent counts; a conditional
violation rate is `null` when there are no true antecedents. Class-specific
accuracy and prediction prevalence expose vacuous satisfaction from predicting
every relation false.

Differences are **accurate minus native**. Multiplying accuracy/rate differences
by 100 gives percentage points; multiplying AUROC or Brier differences by 100
gives scaled score units. Seeds are the training replications, not the thousands
of correlated held-out pairs or triples. The five paired seeds share one fixed
dataset and task. Their descriptive intervals have limited precision and are
not a formal equivalence test. Resource observations describe this experiment;
they are not a new framework speed comparison.
