# CPU performance and scale checks — 2026-12-02

This compares the previous TensorFlow implementation with TensorFlow and PyTorch
in PR #65. The main results show similar compiled TensorFlow throughput before
and after the refactor, with workload-specific differences. PyTorch starts KB
training much sooner, but its current eager interpreter is substantially slower
for repeated evaluation of many ground facts. Native eager neural performance is
competitive; compilation explains much of TensorFlow's sustained advantage.

The benchmark also exposes a numerical limit: strict float32 gradient parity
fails for a relation with millions of Cartesian pairs. An independent float64
reference and a native matrix-product probe isolate accumulation error, rather
than a different logical derivative. Those failures remain in the recorded data.

**Follow-up, 2026-12-04:** a [paired learning study](learning-precision.md) completed
30 PyTorch runs with native or more accurate parameter-gradient accumulation.
All 15 pairs made identical final decisions on 32,768 held-out examples, with
small continuous-score changes. This did not reveal a learning-accuracy blocker
for that task; it does not erase the original numerical failures or establish
TensorFlow/PyTorch predictive-quality equivalence.

## Experiment

| Configuration | Revision |
| --- | --- |
| Previous TensorFlow, immediately before the backend refactor | `a207b1f7dc3fdf0549ee6ad9fe59cb031663f853` |
| New TensorFlow and PyTorch | `73a6bd34aa10e78902c95f897c20915455bb2d17` |
| Earlier master, additional native/FOF reference | `9aaa6e68743e12ba699fa715572e85e0e2ad903d` |

Hardware: AMD EPYC 9V45, four CPUs of cgroup quota, 16 GiB memory limit, CPU only.
Software: Python 3.12.14, TensorFlow 2.21.0, PyTorch 2.15.0+cpu, NumPy 2.5.4.
Every worker uses four intra-op/BLAS threads and one inter-op thread. Workers run
serially in shuffled order; source imports are checked against the requested
checkout. The framework versions are identical for old and new TensorFlow.

Models use explicit identical float32 arrays, ELU activations and SGD with
learning rate 0.05, zero momentum and no weight decay. Before timing, complete
gradients and one optimizer update are recorded. Two warmup steps precede the
measured blocks, then weights are restored. Final weights and satisfaction are
also checked. Three fresh-process repetitions support the main comparisons;
single-process stress measurements have no variability estimate.

The default TensorFlow path compiles the training step with `tf.function`;
PyTorch uses the current eager implementation. KB workloads use public
`Grounding.train(..., reuse_graph=True)`. Separate eager-only neural cases expose
the difference between Python execution overhead and graph execution. These
measurements do not compare TensorFlow against an optimized `torch.compile`
implementation, which this LTN backend does not currently provide.

The first training-path call is measured **after eager correctness validation and
optimizer setup**. It includes tracing but is not process startup. Import,
construction and parsing have separate fields. Peak RSS covers the full validated
worker, including tracing, eager checks and graph metadata collection; it is not
training-only memory. Each worker is bounded by 240 seconds and sampled RSS of
8 GiB. Failure stages are retained.

In total, 224 workers completed: 18 pilot, 153 main, 21 stress and 32 earlier-master
reference runs. None raised an exception or reached a resource cap. The main
data bundle and figures cover 206 workers; pilot data is published separately.
Runtime completion does not mean every numerical comparison passed; the failures
are detailed below.

## Main throughput comparisons

Times are milliseconds per warmed training step: the median of three process
measurements, each itself the median of three blocks. The CSV and figures retain
the process min–max ranges. Smaller differences and overlapping ranges should not
be interpreted as reliable implementation speedups.

| Workload | Previous TF | New TF | New Torch |
| --- | ---: | ---: | ---: |
| Neural, 32 examples, default execution | 0.109 | 0.118 | 0.415 |
| Neural, 1,024 examples, default execution | 0.772 | 0.794 | 1.296 |
| Neural, 8,192 examples, default execution | 3.321 | 2.909 | 9.333 |
| Neural, 65,536 examples, default execution | 26.493 | 22.644 | 79.005 |
| Neural, 32 examples, all eager | 3.427 | 3.398 | 0.479 |
| Neural, 1,024 examples, all eager | 4.595 | 4.703 | 1.397 |
| Neural, 8,192 examples, all eager | 9.407 | 9.404 | 9.689 |
| Cartesian relation, 512² pairs | 5.755 | 5.464 | 7.915 |
| Cartesian relation, 2,048² pairs | 92.639 | 94.975 | 113.557 |
| Diagonal relation, 65,536 aligned pairs | 1.051 | 0.877 | 0.740 |
| Masked relation, 1,024² pairs, 1% selected | 20.431 | 22.885 | 35.996 |
| Masked relation, 1,024² pairs, 50% selected | 31.723 | 23.280 | 41.645 |
| KB with 128 distinct ground facts | 0.883 | 0.907 | 8.264 |
| KB with 1,024 distinct ground facts | 5.297 | 6.632 | 68.151 |
| Typed sample/label domains, 2,048×64 | 6.384 | 5.604 | 7.155 |
| Transitivity, 64³ triples | 1.796 | 1.961 | 6.772 |

New TensorFlow's step time is about 27% lower in the 50%-selected case,
but about 12% higher in the 1%-selected case. A mask filters aggregation after
dense predicate evaluation; it does not avoid computing unselected pairs.

The 1,024-fact short run measures new TensorFlow about 25% slower than the previous
version, although both traced graphs contain exactly 38,079 nodes. This difference
does not persist in the sustained run: previous/new TensorFlow measure 3.98/3.93
ms per step over 1,000 updates. Short blocks are insufficient evidence of a
lasting regression. PyTorch's eager AST traversal and per-fact model calls are the
clearer scaling cost on this workload.

![Warmed step times with process ranges](backend-performance-2026-12-02/01-main-default-warm.png)

![Eager-only neural step times](backend-performance-2026-12-02/01-main-eager-warm.png)

## Sustained training and larger domains

All 21 stress workers completed without exceptions, timeout or memory-limit
termination. These are single-process observations per configuration, intended to
exercise scale and sustained execution rather than establish precise speed ratios.

| Stress workload | Updates | Previous TF ms/step | New TF ms/step | New Torch ms/step |
| --- | ---: | ---: | ---: | ---: |
| Neural, 8,192 examples per update | 10,000 | 2.646 | 2.451 | 9.174 |
| KB with 1,024 facts | 1,000 | 3.977 | 3.928 | 67.096 |
| KB with 4,096 facts | 3 | 30.827 | 28.354 | 280.167 |
| Cartesian relation, 4,096² pairs | 9 | 376.037 | 367.791 | 476.871 |
| Transitivity, 256³ triples | 9 | 87.047 | 88.839 | 292.376 |
| Typed domains, 8,192×64 | 9 | 27.188 | 23.086 | 25.699 |
| Masked relation, 2,048² pairs, 1% selected | 9 | 85.259 | 93.962 | 117.050 |

Neural satisfaction rises from 0.498017 to 0.999039 on all three engines. The
1,024-fact KB rises from 0.416738 to 0.976830. These are fixed synthetic training
sets, not held-out accuracy measurements. After warmup, sampled RSS remains flat
in TensorFlow's sustained runs and approximately 324–328 MiB in Torch's long
neural run. No monotonic memory growth is apparent at these sampling points;
this is not a proof that every application is leak-free.

The larger KB demonstrates why both first-call cost and repeated throughput
matter:

| 4,096-fact KB | First training-path call | Warm step | Full-run peak RSS |
| --- | ---: | ---: | ---: |
| Previous TF | 81.57 s | 30.83 ms | 3.63 GiB |
| New TF | 88.10 s | 28.35 ms | 4.04 GiB |
| New Torch | 0.47 s | 280.17 ms | 0.33 GiB |

Based only on these first-call and warmed-step measurements, new TensorFlow
recovers its tracing cost after roughly 350 updates on this particular KB. This
estimate excludes import/build and the benchmark's validation/warmup work. For
short runs or frequently replaced KB structures, Torch's low setup cost matters;
for many updates to one fixed KB, TensorFlow's cached graph matters.

New TensorFlow uses about 3.58 GiB full-run peak RSS for 16.8 million Cartesian
pairs; Torch uses about 2.92 GiB. For transitivity over 16.8 million triples, the
peaks are about 2.01 GiB and 0.88 GiB. The relation model is linear with only 17
parameters. Deeper predicates would require additional activation/gradient
storage, so these sizes are not universal capacity limits.

The 4,096-fact new TensorFlow graph contains 151,743 nodes. Its full-run peak RSS
is about 11% higher than the previous implementation, and first tracing is about
8% slower in this single observation, despite equal node counts. These are useful
follow-up profiling targets, not evidence that steady-state TensorFlow training
became uniformly slower.

![KB first-call cost and warmed step time](backend-performance-2026-12-02/02-stress-default-first-vs-warm.png)

## Earlier-master reference

This smaller matrix also compares master after #51, before the TFF work. Times
below are warmed milliseconds per step, with two fresh-process repetitions.

| Workload | Earlier master TF | Pre-backend TF | New TF | New Torch |
| --- | ---: | ---: | ---: | ---: |
| Neural, 1,024 examples | 0.796 | 0.813 | 0.828 | 1.558 |
| Cartesian relation, 512² pairs | 5.485 | 5.741 | 5.098 | 8.380 |
| KB with 128 facts | 0.863 | 0.855 | 0.845 | 8.686 |
| KB with 1,024 facts | 6.824 | 6.398 | 5.781 | 64.832 |

All gradient, parameter and satisfaction comparisons pass in this matrix.
The ordering of the short KB timings changes between profiles, reinforcing the
need for longer blocks before attributing small differences to a revision.

## Numerical accuracy at large Cartesian sizes

At 2,048² pairs, all three initial satisfaction values are 0.5733582973; the
independent float64 value is 0.5733582901. Nevertheless, one weight-gradient
component differs enough to fail the unchanged `rtol=3e-4, atol=3e-6` gate in all
three PyTorch repetitions:

| Gradient component | Value | Absolute error against float64 |
| --- | ---: | ---: |
| Independent float64 reference | 0.114363007603 | — |
| Previous/new TensorFlow | 0.114403218031 | 0.000040210428 |
| PyTorch | 0.114611178637 | 0.000248171034 |

The same issue appears at 4,096² pairs and in the largest typed-domain case.
The following values are maximum absolute errors across all weight-gradient
components against the independent float64 reference:

| Workload | Previous/new TF | Torch | Chunked native Torch matrix product |
| --- | ---: | ---: | ---: |
| Relation, 2,048² pairs | 4.02×10⁻⁵ | 2.48×10⁻⁴ | 2.69×10⁻⁶ |
| Relation, 4,096² pairs | 2.12×10⁻⁴ | 1.08×10⁻³ | 6.00×10⁻⁶ |
| Typed domains, 8,192×64 | 9.79×10⁻⁶ | 6.16×10⁻⁵ | 8.96×10⁻⁸ |

At 4,096², Torch's largest erroneous component has about 0.93% relative error.
Nine SGD updates also fail final-weight parity against TensorFlow, with maximum
difference 0.000365. The five affected Torch workers produce six failed
checkpoint-stage comparisons: three main gradients, two stress gradients and one
stress final-weight comparison. All 140 matched initial/final satisfaction
comparisons in the main, stress and reference profiles pass. All initial-weight
and one-update checks pass, as do all previous/new TensorFlow comparisons.

The reference's analytical derivatives pass central finite differences on a
small unequal-domain problem, with maximum error below 4.75×10⁻¹¹. A native Torch
`features.T @ upstream_gradient` reproduces the saved Torch gradients within
2.24×10⁻⁸ across these cases, without LTN or autograd. Chunking that same float32
product by 64 domain rows meets the original tolerance against float64 in all
three diagnostics. These are isolated matrix-product probes, not an implemented
chunked LTN evaluator or a measurement of its end-to-end performance.

This supports investigating chunked evaluation or more accurate accumulation.
Both frameworks have float32 accumulation error here; the logical derivative is
not the source of their difference. The benchmark tolerances remain unchanged.
The reproduction and acceptance criteria are tracked in
[#66](https://github.com/logictensornetworks/logictensornetworks/issues/66).

## Architecture implications

- Keep TensorFlow's cached compiled training path for repeated updates to a fixed
  KB. Its sustained throughput is similar to the previous implementation.
- Keep the native Torch API: small eager neural workloads are competitive and
  large KBs have much lower first-call and memory costs. Large fact collections
  need fewer Python/model calls, through batched predicate evaluation or a
  compiled execution plan shared by the parser frontends.
- Keep accurate accumulation as the [#66 investigation](learning-precision.md),
  rather than an established production learning-accuracy blocker. Prioritize
  the measured scaling and execution bottlenecks. Bounded Cartesian evaluation
  must preserve global quantifiers and mask semantics; averaging independently
  quantified chunks is generally not equivalent.
- Profile graph construction and full-worker memory separately from warmed
  training. A 151,743-node graph for 4,096 facts is itself a scaling concern,
  even when the warmed step is fast.

These CPU synthetic workloads establish behavior for the tested sizes and
models. They do not establish GPU performance, held-out learning quality,
capacity for deep relational predicates, or a universal framework ranking.

## Reproduction and data

The [benchmark guide](../benchmarks/README.md) describes the workload definitions,
revision setup, commands, measurement boundaries and output schema. The scripts
do not modify production LTN code.

- [Summary CSV](backend-performance-2026-12-02/summary.csv): 88 configuration rows,
  including process ranges, startup, throughput, memory and parity status.
- [Raw results](backend-performance-2026-12-02/raw_results.json): metadata, all 206
  main/stress/reference worker records, recorded checkpoint comparisons and
  derived scalar comparisons. [Pilot results](backend-performance-2026-12-02/pilot-results.json)
  retain the additional 18 workers and their checkpoint comparisons.
- Float64 precision diagnostics: [2,048²](backend-performance-2026-12-02/precision-relations-2048.json),
  [4,096²](backend-performance-2026-12-02/precision-relations-4096.json),
  [typed 8,192×64](backend-performance-2026-12-02/precision-typed-8192x64.json).
- The [artifact directory](backend-performance-2026-12-02/) contains SVG and PNG
  versions of the throughput, first-call and memory charts for each profile.
  Full parameter checkpoint archives are regenerated by the benchmark commands;
  they are not committed to the repository.
