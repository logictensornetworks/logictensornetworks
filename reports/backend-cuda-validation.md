# NVIDIA CUDA backend validation

On 2026-12-07, both LTN backends executed the smoke and standard workloads on
one NVIDIA A40. All 88 workers completed successfully, and all 20 behavior
probes passed. The two GPU backends agree closely. The full CPU/GPU matrix is
**not entirely green**: 82 of 84 numerical comparisons pass. Two repeat the
previously observed TensorFlow CPU accumulation error at 2,048² relation pairs.
The unchanged comparison gate correctly preserves those failures.

## Machine and method

- Tested source: `40ad801827c18722628f96943e043a9282923f66`, clean checkout.
- RunPod Secure Cloud, one NVIDIA A40, nominal 48 GB; driver 595.112.07.
- Intel Xeon Gold 6342 host, 9 allocated vCPUs and 50 GB system RAM. `lscpu`
  exposes the host's 96 logical CPUs; benchmarks use four compute threads.
- Linux x86_64, Python 3.12.3, NumPy 2.0.2 and Lark 1.3.1.
- Separate environments: TensorFlow 2.18.1 / Keras 3.8.0 and Torch 2.14.1+cu126.
- Float32 eager execution, momentum-free SGD, TF32 disabled. TensorFlow uses
  strict placement; no mixed CPU/GPU retry or tolerance adjustment was used.
- Smoke: 16 workers, three updates per training case. Standard: nine workloads,
  four backend/device combinations, two fresh-process repetitions and 20
  measured updates per worker. Workers run serially and synchronize CUDA.

Observed parameters, model matrix multiplications, gradients and outputs are
on GPU 0 in both GPU lanes. TensorFlow soft placement is disabled. Saved
precision settings confirm TF32 is disabled in TensorFlow and Torch matmul and
cuDNN. Model observations cover the initial eager evaluation, with the final
output also checked; observation is disabled during timing, so this is not a
complete trace of every training operation. Benchmark file hashes match the
tested checkout.

The first installation attempt timed out while extracting packages on the
provider's network-backed volume. The successful retry used local container
disk for the checkout, environments and cache, with a 300-second download
timeout and four simultaneous downloads. This changed installation only.

## Numerical results

| Profile | Successful workers | Behavior probes | Passing comparisons |
| --- | ---: | ---: | ---: |
| Smoke | 16/16 | 20/20 | 12/12 |
| Standard | 72/72 | — | 70/72 |

An independent analyzer recomputed all seven comparison fields, checked SGD
updates, source hashes, recorded devices and precision settings. All standard
training trajectories increase satisfaction. The two repetitions have identical
saved numerical values in all 36 backend/device/workload combinations.

All 18 standard TensorFlow-CUDA versus Torch-CUDA comparisons pass. Across those
comparisons, the largest initial-gradient difference is `4.84288e-8`, final
parameter difference `2.98023e-8`, and final satisfaction difference `5.96046e-8`.
All initial/final satisfaction and parameter comparisons pass, including CPU.

The two failures are the same initial weight-gradient component, index `[14,0]`,
for TensorFlow CPU versus TensorFlow CUDA at 2,048² pairs:

| Execution | Gradient component | Error against float64 reference |
| --- | ---: | ---: |
| Independent float64 reference | 0.114363007602876 | — |
| TensorFlow CPU | 0.114403203129768 | 4.01955e-5 |
| TensorFlow CUDA | 0.114363022148609 | 1.45457e-8 |
| Torch CPU | 0.114377871155739 | 1.48636e-5 |
| Torch CUDA | 0.114363022148609 | 1.45457e-8 |

The CPU/CUDA difference is `4.01809812e-5`, just above the original symmetric
limit `3e-6 + 3e-4 * max(abs(a), abs(b)) = 3.73209609e-5` for that component.
Only these two of 504 standard comparison-field checks fail. Both CUDA
implementations are substantially closer to the analytical reference.

The reference reconstructs the same seeded float32 inputs and verifies its
initial parameters against the saved snapshots, then evaluates the formula and
derivatives independently in float64. It passes central finite differences on a
small unequal 9 × 7 domain with maximum error `4.74e-11`. Changing its chunk size
from 16 to 64 or 256 rows changes the large-case reference gradient by at most
`8.33e-17`.
[Earlier results](backend-performance.md#numerical-accuracy-at-large-cartesian-sizes)
record essentially the same TensorFlow CPU error, including the previous
implementation. This remains part of
[#66](https://github.com/logictensornetworks/logictensornetworks/issues/66).

### Native operation and oneDNN controls

A focused probe materializes the same Cartesian feature matrix and analytical
upstream derivatives, rounded once to float32, then evaluates native TensorFlow
`features.T @ upstream`. It uses no LTN evaluation or autograd. Maximum errors
against the analytical float64 weight-gradient reference are:

| Native operation | Default oneDNN | `TF_ENABLE_ONEDNN_OPTS=0` |
| --- | ---: | ---: |
| Full CPU float32 matrix product | 4.01881e-5 | 1.57739e-6 |
| Full GPU float32 matrix product | 1.45457e-8 | 1.45457e-8 |
| Full CPU float64 matrix product | 1.75453e-11 | 1.75453e-11 |
| CPU float32, 64-domain-row chunks | 3.34921e-7 | 1.70317e-8 |

Only the default full CPU float32 product fails the original tolerance. A second
float64 control uses the identical rounded upstream values; its difference
from the CPU float64 product is `2.18e-15`, isolating accumulation rather than
upstream rounding. This reproduces the discrepancy in TensorFlow's CPU matrix
product and identifies a CPU-kernel configuration that avoids it for this case.

A separate **20-step LTN rerun of relations2048** with oneDNN disabled passes
all seven fields against both saved CUDA backends and Torch CPU. Against
TensorFlow CUDA, maximum initial-gradient difference drops to `1.58325e-6` and
final-parameter difference to `5.36442e-7`. This diagnostic does not replace the
original standard results: that matrix still reports `needs_review`. Its one
timing sample is 447 ms/update, versus the default CPU median of 185 ms, so
disabling oneDNN is not a cost-free default. No production backend setting or
numerical tolerance was changed. Native matrix chunking here is a diagnostic,
not an implemented chunked LTN evaluator.

## Performance

Milliseconds per update below are medians of the two process-level mean update
times. Parsing, model construction, checks and warmup are outside warm timing.

| Workload | TensorFlow CPU | TensorFlow CUDA | Torch CPU | Torch CUDA |
| --- | ---: | ---: | ---: | ---: |
| Neural, 8,192 individuals | 50.017 | 11.652 | 12.465 | 3.351 |
| Relations, 512² pairs | 63.067 | 15.794 | 9.505 | 3.473 |
| Relations, 2,048² pairs | 185.326 | 15.240 | 207.511 | 5.795 |
| Masked relations, 512² pairs | 77.232 | 20.979 | 8.619 | 5.017 |
| Diagonal relations, 65,536 pairs | 11.717 | 8.883 | 1.939 | 2.298 |
| 128 facts | 219.015 | 265.061 | 34.573 | 82.643 |
| 1,024 facts | 1759.908 | 2214.409 | 287.963 | 553.461 |
| Typed domains, 2,048 × 64 | 31.863 | 21.557 | 18.302 | 13.243 |
| Transitivity, 64 individuals | 67.177 | 41.422 | 6.304 | 7.370 |

CUDA speeds up the largest Cartesian relation case by **12.16× for TensorFlow**
and **35.81× for Torch** relative to their same-machine CPU runs. The neural
case improves by 4.29× and 3.72×. Torch CUDA is faster than TensorFlow CUDA in
all nine cases here, by 1.63× to 5.62×. The fact collections remain faster on
CPU: many small predicate calls do not become an efficient GPU workload merely
by changing the device.

Two repetitions do not establish confidence intervals. The median relative
spread between repetitions is 8.77%, with an 86.34% worst case for Torch CPU
relations512 (5.402 versus 13.608 ms). The large relations2048 result is much
clearer: Torch CPU takes 200–215 ms, versus 5.69–5.90 ms on CUDA.

These results establish the tested eager float32 operations and short training
trajectories, rather than held-out predictive accuracy, long-run convergence,
compiled performance or all NVIDIA architectures. Peak framework GPU allocation
is about 832 MiB, so this is not a GPU-memory saturation test. CPU/GPU speedups
are measured on the same machine. Comparisons with the Mac also change hardware,
platform and Torch version; the Mac used Torch 2.15.0.

## Evidence and reproduction

The benchmark measurements used `40ad801`; the diagnostic script and this report
were added later in `cefac4c`. Later review changes add runner metadata and
failure-handling guards. To reproduce the measured code exactly, create a
separate checkout from the current PR checkout:

```bash
git worktree add --detach /tmp/ltn-cuda-measured \
  40ad801827c18722628f96943e043a9282923f66
```

Use a fresh path if that directory exists. Follow the
[CUDA installation instructions](../benchmarks/accelerators_CUDA_README.md), then
run `/tmp/ltn-cuda-measured/benchmarks/accelerators.py` with absolute paths to
the two Python environments. Keep the diagnostic script in the current PR
checkout and point it at the measured checkout, as shown below.

Retained evidence includes:

- [Independent analysis](backend-cuda-2026-12-07/analysis.json), including the
  complete comparison results, metadata, device settings and archive hashes.
- [Per-worker timings](backend-cuda-2026-12-07/timings.csv).
- Complete [smoke raw results](backend-cuda-2026-12-07/raw/ltn-cuda-smoke-1.tar.xz)
  and [standard raw results](backend-cuda-2026-12-07/raw/ltn-cuda-standard-1.tar.xz),
  with [verification instructions](backend-cuda-2026-12-07/raw/README.md).
- [Float64 reference diagnostic](backend-cuda-2026-12-07/relations2048-float64-reference.json).
- [Native TensorFlow probe](backend-cuda-2026-12-07/native_accumulation.py), its
  [default results](backend-cuda-2026-12-07/ltn-native-accumulation-default.json)
  and [oneDNN-disabled results](backend-cuda-2026-12-07/ltn-native-accumulation-onednn-off.json).
- [Focused oneDNN-disabled LTN worker](backend-cuda-2026-12-07/ltn-tf-cpu-onednn-off-relations2048.json)
  and its [unchanged-tolerance comparisons](backend-cuda-2026-12-07/ltn-onednn-focused-comparisons.json).
- [TensorFlow packages](backend-cuda-2026-12-07/tensorflow-freeze.txt) and
  [Torch packages](backend-cuda-2026-12-07/torch-freeze.txt).

Run the native probe from the **current PR checkout**, with the TensorFlow CUDA
environment and the measured checkout created above:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 NVIDIA_TF32_OVERRIDE=0 \
  .venv-cuda-tensorflow/bin/python \
  reports/backend-cuda-2026-12-07/native_accumulation.py \
  --repo-root /tmp/ltn-cuda-measured --output /workspace/native-default.json
```

Repeat in a new process with `TF_ENABLE_ONEDNN_OPTS=0` and a distinct output
path for the CPU-kernel control. The probe's `status: ok` means execution
completed; each variant separately records whether it meets the unchanged
tolerance.

The published `tar.xz` archives retain every worker JSON, log, metadata and
summary file from the downloaded ZIPs byte for byte, including the failed
comparisons. Solid compression reduces the combined storage from about 13 MB
to 1.5 MB. The [manifest](backend-cuda-2026-12-07/raw/manifest.json) records both
archive digests and each member's size and SHA-256. The original ZIP digests
remain available for matching separately downloaded originals:

```text
ltn-cuda-smoke-1.zip
c773d234c106d3bfd58ead726057cbac0dd8734835126c2a6a422bb290cc358d
ltn-cuda-standard-1.zip
15c3b175ca2a436af96789858c419a67ce6499d0d04dd179001beb2fb71272db
```

Both rented pods were terminated after downloading and verifying their
artifacts; a final account query returned zero pods. Estimated compute cost
for the installation attempt and successful rental together was $0.24, based
on elapsed time at $0.59/hour; storage is additional. This is an estimate,
not the provider's invoice.

## Subsequent runner review

The PR review found and fixed three validation/reproducibility gaps after the
hardware measurements: missing oneDNN/thread metadata, acceptance of entirely
zero initial model gradients, and POSIX timeout cleanup that could leave a
SIGTERM-ignoring descendant alive after its parent exited. Regression tests
reproduced the failures before the fixes. The nonzero-gradient guard applies
across the model; individual zero tensors/components remain valid. All 84
training records in the saved smoke/standard evidence satisfy the new guard.

Additional end-to-end regressions check that numerical mismatches return a
failure and preserve the archive, and that interruption retains completed,
interrupted and unstarted job records. The targeted local suite passes 34
tests and nine subtests, with two native-CUDA tests skipped on the CPU host.
A real CPU-host CUDA-mode smoke run passes all eight CPU workers and three CPU
comparisons, explicitly rejects all eight GPU requests, and preserves all 35
archive files. Its overridden oneDNN/thread controls are recorded correctly.

These changes do not alter workload mathematics, optimization or comparison
tolerances. They do not replace the recorded A40 run or make its two original
numerical comparisons pass. The raw archives above preserve the original data.
