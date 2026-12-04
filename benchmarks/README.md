# Backend performance comparisons

For Apple GPU checks, use the [Mac validation guide](accelerators_README.md).
It runs TensorFlow Metal and PyTorch MPS alongside CPU controls and packages
results and failures into ZIP files. For NVIDIA GPUs, use the
[CUDA validation guide](accelerators_CUDA_README.md), which runs the same workloads
with separate framework environments and explicit CUDA precision controls.
The scripts below remain CPU-only.

See the [recorded CPU comparison and stress-test results](../reports/backend-performance.md)
for timings, memory use, numerical limitations and architecture recommendations.

These scripts compare the same float32 LTN workloads with identical data, model
weights, fuzzy operators and SGD settings. They benchmark the implementation in a
specified checkout; installing a different `ltn` into the Python environment is
unnecessary. The worker verifies its import path and records the source commit.

The initial comparison uses these revisions:

| Name | Revision | Purpose |
| --- | --- | --- |
| Previous TensorFlow | `a207b1f` | Immediately before the backend refactor; includes TFF |
| New TensorFlow/PyTorch | `73a6bd3` | Backend implementation in PR #65 |
| Previous master | `9aaa6e6` | Additional native/FOF reference; does not support TFF |

Use one Python environment containing both frameworks and the parser dependency.
The recorded experiment uses Python 3.12.14, TensorFlow 2.21.0, PyTorch 2.15.0 CPU,
and NumPy 2.5.4. To reproduce its dependencies in a fresh environment:

```bash
uv venv --python 3.12 .venv-perf
uv pip install --python .venv-perf/bin/python "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-perf/bin/python "tensorflow==2.21.0" "numpy==2.5.4" "lark==1.3.1" matplotlib
git worktree add --detach ../ltn-perf-before a207b1f
git worktree add --detach ../ltn-perf-current 73a6bd3
git worktree add --detach ../ltn-perf-master 9aaa6e6
```

Run a pilot before the main and stress profiles. Run profiles sequentially;
concurrent benchmark processes would compete for the same CPU allocation.

```bash
.venv-perf/bin/python benchmarks/performance.py run \
  --baseline ../ltn-perf-before --current ../ltn-perf-current \
  --profile pilot --repeats 1 --output /tmp/ltn-perf-pilot

.venv-perf/bin/python benchmarks/performance.py run \
  --baseline ../ltn-perf-before --current ../ltn-perf-current \
  --profile main --repeats 3 --output /tmp/ltn-perf-main

.venv-perf/bin/python benchmarks/performance.py run \
  --baseline ../ltn-perf-before --current ../ltn-perf-current \
  --profile stress --repeats 1 --output /tmp/ltn-perf-stress

.venv-perf/bin/python benchmarks/performance.py run \
  --baseline ../ltn-perf-before --current ../ltn-perf-current \
  --legacy ../ltn-perf-master --profile reference --repeats 2 \
  --output /tmp/ltn-perf-reference

.venv-perf/bin/python benchmarks/summarize_performance.py \
  /tmp/ltn-perf-main /tmp/ltn-perf-stress /tmp/ltn-perf-reference \
  --output /tmp/ltn-perf-report
```

Output directories must be fresh. `--only` accepts comma-separated case IDs for
focused repetitions. The defaults fix intra-op/BLAS thread counts at four and
inter-op threads at one, disable GPU visibility, and stop a worker after 240
seconds or sampled RSS exceeds 8 GiB. The supervisor records failures and their
last phase; it does not silently drop them from the results. Linux procfs and
cgroups are used to record the host allocation and monitor worker memory.

## Workloads

- **Neural training:** binary classification of fixed examples with a
  32→128→128→1 ELU network, diagonal sample/label pairing and stable p-mean error.
  Batches range from 32 to 65,536. The sustained profile runs 10,000 updates over
  8,192 examples, or 81.92 million example visits; it is not a generalization test.
- **Relations:** a learned linear relation with nested universal/existential
  quantification, Cartesian domains up to 4,096×4,096, and diagonal pairing as a
  comparison. Optional 1%/50% masks retain the same dense predicate evaluation.
- **Large KB:** 128, 1,024 or 4,096 distinct binary ground facts over 128 named
  individuals, sharing one learned relation. The sustained profile trains the
  1,024-fact KB for 1,000 updates. Facts are unique; numeric literals and distinct
  object literals are avoided so they do not introduce implicit extra constraints.
- **Typed domains:** one `forall sample: exists label: relation(sample,label)`
  rule, up to 8,192 samples and 64 labels, exercising typed domain construction.
- **Transitivity:** a quantified implication over three variables, up to
  256³ = 16,777,216 logical groundings. This expands truth tensors cubically;
  the three binary predicate applications each evaluate only 256² pairs.

## What each measurement means

Every configuration uses a fresh process. Jobs are shuffled with a fixed seed and
executed one at a time. Main results have three independent process repetitions;
stress results have one and do not support a variability estimate. Within each
process, three or five timed training blocks give warmed step times.

The default path uses `tf.function` for native TensorFlow training and the public
`Grounding.train(..., reuse_graph=True)` helper for KBs. PyTorch uses its shipped
eager behavior. Separate neural eager cases compare Python execution paths with
both frameworks eager. These are implementation comparisons, not claims about
every possible TensorFlow or PyTorch compilation strategy.

Import and workload construction are timed separately. `cold_step_s` is the
**first traced/public training call after eager correctness validation and
optimizer initialization**. It includes tracing when applicable, but is not a
cold process startup time. Two further warmup steps run before measurements.
Weights are then restored to their identical starting arrays. Momentum-free,
constant-rate SGD has no accumulated optimizer state that needs restoring.

Correctness checks compare complete initial weights, gradients, one SGD update
and final weights, with float32 tolerances (`rtol=3e-4`, `atol=3e-6`). Workers also
check finite, nonzero gradients and nondecreasing satisfaction. The report
retains numerical errors and failed comparisons, rather than treating timing
success alone as sufficient.

Peak RSS covers the **full validated worker**, including eager validation,
tracing, training and final graph metadata collection. It is not training-only
memory. Import RSS and RSS after each timed block are separate. Native allocators
can retain buffers; retained RSS alone is not evidence of a leak. A timeout or
memory stop during validation does not establish compiled-training capacity.

Each run directory contains metadata, per-worker progress/error logs, timing
JSONL, compressed correctness checkpoints and parity results. The summarizer
exports raw JSON, CSV and static SVG/PNG figures without pooling independent
profiles or excluding failed runs from the accounting.

## Diagnosing large-domain precision

The recorded runs expose strict gradient-parity failures in large Cartesian and
typed domains. After generating the corresponding checkpoints above, reproduce
the independent float64 derivative checks and native float32 accumulation probe:

```bash
.venv-perf/bin/python benchmarks/performance_precision.py \
  --results /tmp/ltn-perf-main --n 2048 --matmul-probe \
  --output /tmp/ltn-perf-main/precision.json

.venv-perf/bin/python benchmarks/performance_precision.py \
  --results /tmp/ltn-perf-stress --n 4096 --matmul-probe \
  --output /tmp/ltn-perf-stress/precision-relations.json

.venv-perf/bin/python benchmarks/performance_precision.py \
  --results /tmp/ltn-perf-stress --kind typed --n 8192 --labels 64 \
  --matmul-probe --output /tmp/ltn-perf-stress/precision-typed.json
```

Each diagnostic checks all analytical derivatives against finite differences on
a small rectangular problem before checking the large case. The optional matrix
probe compares one full native Torch dot product with accumulation in chunks of
64 domain rows, using the same upstream derivatives. It diagnoses accumulation
error; it does not change production evaluation or benchmark tolerances.
