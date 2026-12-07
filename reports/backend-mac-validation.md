# Apple M5 Max backend validation

The user's second smoke and standard runs passed **88/88 workers, 84/84 numerical
comparisons and 20/20 behavior probes** on an Apple M5 Max. TensorFlow used
explicit mixed CPU/Metal placement; PyTorch used MPS with CPU fallback disabled.
The smoke run also verified the fixed-scalar placement fix on the actual Mac.

| Profile | Successful workers | Passing numerical comparisons | Behavior probes |
| --- | ---: | ---: | ---: |
| Smoke | 16/16 | 12/12 | 20/20 |
| Standard | 72/72 | 72/72 | — |

The standard bundle contains nine workloads, four backend/device combinations,
and two process repetitions. All observed training trajectories increased strictly.

Hardware: Apple M5 Max, 128 GiB unified memory, macOS 27.2.1. Python 3.12.15; TensorFlow 2.18.1 with tensorflow-metal 1.2.0; PyTorch 2.15.0; NumPy 2.0.2.
Measured source revision: `87cb52f6c6101c51c6af76690a9d452184d00578`, a clean
checkout. The five recorded benchmark source hashes match that revision. These
are the user's original uploaded results, published later without rerunning the
workloads or replacing their metadata with fields from a newer runner. The Mac
archive did not record its Keras version or a complete dependency freeze.

## Timing

Milliseconds per training update, arithmetic mean of two repetitions; lower is better. Each process executes a first training call and two warmup steps, resets to the same initial parameters, and then executes 20 measured SGD updates. Model/data initialization and parsing are outside the timed region. GPU work is synchronized before timing stops. Both frameworks execute eagerly; these are not compiled execution benchmarks.

| Workload | TF CPU | TF mixed Metal | Torch CPU | Torch MPS |
|---|---:|---:|---:|---:|
| Neural, 8,192 examples | 9.62 | 13.24 | 2.96 | 2.52 |
| Relations, 512 × 512 | 6.00 | 9.87 | 2.58 | 3.73 |
| Relations, 2,048 × 2,048 | 53.64 | 17.17 | 34.58 | 23.39 |
| Masked relations, 512 × 512 | 7.11 | 12.18 | 3.06 | 4.21 |
| Diagonal relations, 65,536 pairs | 3.22 | 4.83 | 0.75 | 2.25 |
| Knowledge base, 128 facts | 63.94 | 117.61 | 6.74 | 121.66 |
| Knowledge base, 1,024 facts | 510.17 | 883.73 | 51.94 | 966.69 |
| Typed TFF, 2,048 × 64 | 5.90 | 59.36 | 4.37 | 10.52 |
| Transitivity, 64³ assignments | 11.06 | 77.37 | 1.81 | 5.44 |

- The 4,194,304-pair relation workload benefits from both GPUs: TensorFlow mixed Metal is 3.12× faster than TF CPU, while Torch MPS is 1.48× faster than Torch CPU. TF mixed Metal is 1.36× faster than MPS on that case.
- Neural training is 1.17× faster on Torch MPS than Torch CPU. This is a modest gain in two short repetitions.
- Torch CPU is fastest overall in seven of nine workload categories. MPS is fastest for the neural case; TF mixed Metal is fastest for the largest relation case.
- The 1,024-fact KB takes 51.94 ms/update on Torch CPU versus 966.69 ms on MPS, an 18.61× slowdown on MPS. Those facts make separate small predicate calls; dispatch and framework overhead are plausible causes, but this run is not an operation-level profile.
- Typed TFF and transitivity also favor CPU at the measured sizes. These measurements should guide backend/device selection by workload, rather than suggest a universal GPU speedup.
- Across the 36 workload/target combinations, the full two-repeat timing spread divided by their mean has median 2.13% and maximum 16.48% (TensorFlow CPU diagonal case). Two repetitions do not establish a statistical confidence interval. Neural Torch CPU and MPS spreads are 10.04% and 6.71%, so the modest neural speedup deserves more repetitions before treating it as a stable benchmark.

## Numerical agreement

Each of 72 comparisons checks matching initial parameters, initial gradients, one-update parameters, final parameters, and initial/one-update/final satisfaction. The original symmetric criterion is unchanged: abs(a-b) <= 3e-6 + 3e-4 * max(abs(a), abs(b)).

An independent recomputation from the full saved arrays reproduced all 504 field checks and their maximum differences exactly. All 36 pairs of process repetitions produced identical saved numerical arrays and satisfaction trajectories. Every saved training trajectory was strictly increasing; satisfaction gains ranged from 0.00557 for transitivity to 0.17038 for the 128-fact KB. This repeatability applies to the fixed seed and recorded runs.

| Comparison | Max gradient difference | Max final parameter difference | Max final satisfaction difference |
|---|---:|---:|---:|
| tensorflow-cpu vs tensorflow-metal-mixed | 1.62e-06 | 4.77e-07 | 5.96e-08 |
| tensorflow-cpu vs torch-cpu | 1.8e-05 | 1.53e-05 | 2.92e-06 |
| tensorflow-metal-mixed vs torch-mps | 9.46e-07 | 9.54e-07 | 1.19e-07 |
| torch-cpu vs torch-mps | 1.83e-05 | 1.48e-05 | 2.8e-06 |

Across these workloads, all frameworks/devices start from identical parameters, have finite float32 gradients, match the expected SGD update, reset after warmup correctly, and improve satisfaction. The maximum final satisfaction discrepancy is 2.93e-6 or less. This is close numerical agreement, not bitwise identity or a held-out predictive-accuracy measurement.

## Device verification and limits

- All observed model MatMul outputs, model parameters, initial gradients, and initial/final outputs for GPU workers were on the requested GPU. Observation is limited to the initial eager evaluation and disabled during timing.
- TensorFlow soft placement remains explicitly enabled. Its unsupported intermediate operations may execute on CPU; the timings represent mixed CPU/Metal execution. PyTorch MPS fallback and fast math are disabled.
- The separate smoke archive has now been verified on the same clean source revision. All 16 workers, 12 numerical comparisons, and 20 behavior probes passed, including both previously failing Torch MPS parser-literal probes.
- There are two repetitions, one fixed data/initialization seed per case, and only 20 training updates. This supports the tested workload/device combinations, not long-run convergence, all LTN operations, all numerical regimes, maximum memory capacity, or NVIDIA CUDA.
- CPU performance is measured under the runner's thread settings, not tuned use of the entire CPU. Torch uses four compute threads and one interop thread. TensorFlow defaults to four intra-op and one inter-op thread, but pre-existing TensorFlow environment overrides are not captured in the bundle. Timing includes the end-of-block synchronization: native MPS synchronization for Torch, and parameter reductions/readback for TensorFlow, amortized over 20 updates.
- The largest relation case evaluates 4.19 million pairs per update; typed TFF evaluates 131,072 combinations; transitivity evaluates 262,144 assignments. This is not a saturation test of the 128 GiB machine.
- TensorFlow reports zero current/peak memory on Metal here, which is not usable for memory comparisons. Torch allocation readings are end-of-run snapshots rather than measured peaks.
- No legacy LTN baseline ran on this Mac. Older CPU-host timings should not be compared directly with these hardware-specific results.

The [timing CSV](backend-mac-m5-max/timings.csv) preserves both repetitions;
[analysis JSON](backend-mac-m5-max/analysis.json) contains machine/version
provenance, means, speed ratios and numerical maxima. The complete original
logs and checkpoints are retained in the [raw evidence](backend-mac-m5-max/raw/README.md).

## Smoke regression verification

The smoke archive completes the Apple GPU validation evidence for revision `87cb52f`. All five behavior probes passed on TensorFlow CPU, TensorFlow mixed Metal, Torch CPU, and Torch MPS: Cartesian/diagonal values and gradients; masked quantification and empty gradients; FromLogits class indexing; parser `$true`; and parser `$false`.

The two Torch MPS literal probes explicitly clear the default device context. Both literal tensors remain on CPU, while the model/domain, observed matrix multiplications, explicit predicate and aggregate result are on `mps:0`. The `$true` aggregate is 0.700731098651886; the `$false` aggregate is 0.23217064142227173. These are whole-knowledge-base satisfaction values, not the literal truth values. Neither probe has a device-mismatch failure. This confirms the fix for the original fixed-scalar placement regression on the actual Mac, tracked in [#79](https://github.com/logictensornetworks/logictensornetworks/issues/79) and fixed by [#80](https://github.com/logictensornetworks/logictensornetworks/pull/80).

The [smoke verification](backend-mac-m5-max/smoke-verification.json) preserves
the original archive hash and the literal regression results. This establishes
the tested mixed TensorFlow/Metal and Torch MPS behavior; it does not establish
strict TensorFlow GPU kernel coverage or exhaustive backend/device support.

## Evidence and reproduction

The derived JSON files linked above are unchanged copies of the original
analysis. The timing CSV preserves every value, with line endings normalized
to LF for repository consistency. The [raw evidence and verification guide](backend-mac-m5-max/raw/README.md)
provide every original worker JSON, log, metadata file and summary, including
the complete numerical checkpoints used to check agreement.

To reproduce the measured code, start from the current PR checkout and create
a fresh worktree at the measured revision:

```bash
git worktree add --detach "$HOME/ltn-mac-measured" \
  87cb52f6c6101c51c6af76690a9d452184d00578
cd "$HOME/ltn-mac-measured"

uv venv --python cpython-3.12-macos-aarch64-none .venv-mac-gpu
uv pip install --python .venv-mac-gpu/bin/python \
  --requirement benchmarks/requirements-mac-gpu.txt \
  --editable '.[tensorflow,torch,parser]'

.venv-mac-gpu/bin/python benchmarks/accelerators.py \
  --profile smoke --tf-placement mixed \
  --output "$HOME/Desktop/ltn-mac-smoke-reproduction"
```

Use a different worktree/output path if one already exists. Follow the
[Mac setup guide](../benchmarks/accelerators_README.md) for native ARM64 Python,
developer tools, power and environment checks. The requirements pin the main
framework packages; without the original complete dependency freeze, a new
installation does not recreate every transitive package version.

Run the standard profile only after smoke prints `Result: ok`:

```bash
.venv-mac-gpu/bin/python benchmarks/accelerators.py \
  --profile standard --tf-placement mixed \
  --output "$HOME/Desktop/ltn-mac-standard-reproduction"
```

The measured source defaults to strict TensorFlow placement when the option is
omitted, so both commands explicitly select `mixed`. The commands describe a
new reproduction run; they did not generate the historical evidence published
here. Preserve its generated archives even if results differ from this report.
