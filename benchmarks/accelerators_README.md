# Validate LTN on an Apple Silicon Mac

Run a small check first, then the larger benchmark, and return the generated ZIP
files. This compares two LTN backends, TensorFlow and PyTorch, on two devices each:
CPU and Apple GPU. PyTorch calls its Apple GPU device `mps`; it is not a third LTN
backend. Each worker runs in a fresh process, with both frameworks executing eagerly.

The second M5 Max smoke and standard runs, from clean revision `87cb52f`, passed
**88/88 workers, 84/84 numerical comparisons and 20/20 behavior probes**. They
used explicit TensorFlow **mixed CPU/GPU placement** and verified the
scalar-placement fix on Torch MPS. The [Mac validation report](../reports/backend-mac-validation.md)
contains the results, performance limits and complete raw evidence. This
validates the tested configuration; it does not establish strict TensorFlow
Metal kernel coverage or universal GPU speedups.

The first M5 Max smoke run, from revision `3762b`, completed all 16 workers:
11 passed and five failed. TensorFlow detected the Metal GPU, but strict placement
encountered missing GPU kernels for `Elu`, `Any`, `Fill` and `FloorMod`. This does
not mean TensorFlow cannot use the GPU: some operations need CPU placement. All
three PyTorch GPU training cases passed; maximum CPU/MPS differences were
`2.98e-8` for initial gradients and `1.49e-8` for final parameters. Two Torch parser
literal checks exposed a separate scalar-placement bug tracked in
[#79](https://github.com/logictensornetworks/logictensornetworks/issues/79), which
the second smoke run verifies as fixed.

## Retry an existing checkout

In Terminal, change into your existing `ltn-mac-gpu-validation` directory, then run:

```bash
git pull --ff-only
```

Keep the existing `.venv-mac-gpu`: the dependency pins have not changed, so no
reinstallation or new clone is needed. Continue at **step 3** below, which uses
fresh `-2` output names. Steps 1 and 2 are for a new setup only.

## 1. Prepare the Mac

Use **macOS 15 or later**, connect power, and close other heavy workloads. Open a
native Terminal and check:

```bash
uname -m
sw_vers -productVersion
xcode-select -p
```

The architecture should be `arm64`. If it is `x86_64`, reopen Terminal with
"Open using Rosetta" disabled in its Finder Get Info window. If the last command
reports that developer tools are missing, run:

```bash
xcode-select --install
```

Finish the installation, reopen Terminal, and repeat the checks before continuing.

Check whether `uv` is installed:

```bash
uv --version
```

If the command is missing, install it and load its default shell setup:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

## 2. Get the branch and create an isolated environment

Use a fresh directory; if this name already exists, choose another name for both
the clone destination and the following `cd` command.

```bash
cd "$HOME"
git clone --branch test/mac-gpu-validation --single-branch \
  https://github.com/logictensornetworks/logictensornetworks.git ltn-mac-gpu-validation
cd ltn-mac-gpu-validation

uv venv --python cpython-3.12-macos-aarch64-none .venv-mac-gpu
uv pip install --python .venv-mac-gpu/bin/python \
  --requirement benchmarks/requirements-mac-gpu.txt \
  --editable ".[tensorflow,torch,parser]"

.venv-mac-gpu/bin/python -c \
  'import platform; print(platform.machine()); assert platform.machine() == "arm64"'
```

The requirements pin TensorFlow 2.18.1, tensorflow-metal 1.2.0, PyTorch 2.15.0,
NumPy 2.0.2 and Lark 1.3.1. These versions provide wheels compatible with native
ARM64 Python 3.12; NumPy satisfies TensorFlow 2.18's requirement. The TensorFlow/Metal
pair was validated on the M5 Max configuration in the report with mixed placement;
that result is not a guarantee for other system or package versions. Do not replace
it with the latest TensorFlow during a controlled reproduction.

If installation fails, stop and send the failed command and its terminal output.
There will be no benchmark ZIP yet. Do not send a full environment-variable dump.

## 3. Run the smoke check

From the checkout directory:

```bash
.venv-mac-gpu/bin/python benchmarks/accelerators.py \
  --profile smoke --tf-placement mixed --output "$HOME/Desktop/ltn-mac-smoke-2"
```

This runs **16 workers**: behavior checks and three small training workloads on
each backend/device combination. Training workloads take three updates. GPU
availability, device placement, values, gradients and parameter updates are checked.
PyTorch MPS fallback remains disabled. For TensorFlow GPU workers,
`--tf-placement mixed` enables soft placement: unsupported operations may run on
CPU, while model parameters and actual model matrix multiplications must remain on
GPU. Output and gradient locations are recorded, including CPU locations. These
runs are labeled `tensorflow-metal-mixed`; they are not pure GPU execution.

The final output prints `Result: ok` or `Result: needs_review` and the ZIP path.
Worker errors, unavailable GPUs, timeouts and numerical mismatches still produce
an archive. A successful run exits with code zero only when every requested worker
and comparison passes.

**If the result is `needs_review`, stop here and attach
`Desktop/ltn-mac-smoke-2.zip`.** Its logs are useful even if a framework cannot import.

## 4. Run the standard benchmark after smoke passes

```bash
.venv-mac-gpu/bin/python benchmarks/accelerators.py \
  --profile standard --tf-placement mixed --output "$HOME/Desktop/ltn-mac-standard-2"
```

This runs **72 workers**: nine workloads, four backend/device combinations and two
fresh-process repetitions, with 20 updates per training run. Workloads cover neural
predicates, Cartesian/masked/paired relations, fact collections, typed domains and
transitivity. Progress is printed as each worker finishes; workers run serially.

Attach these two files in the conversation, including the standard ZIP if it fails:

- `Desktop/ltn-mac-smoke-2.zip`
- `Desktop/ltn-mac-standard-2.zip`

The runner creates both archives automatically. It refuses to overwrite an existing
directory or ZIP; use a new output name such as `ltn-mac-smoke-3` for another run.

## What the results establish

The bundle contains source identifiers, OS/architecture and package versions, device
information, workload results, checkpoint comparisons, timings and worker logs.
Tracebacks may include local file paths. It does not collect environment-variable
dumps, hardware serial numbers or a full system profiler report, and does not upload
anything automatically.

This is **FP32** behavior and throughput validation, not a TF32 experiment or a
held-out predictive-accuracy study. Both frameworks run eagerly, so these timings
are not directly comparable to the earlier compiled TensorFlow results. Correctness
checks precede timing; the first measured training call is not cold startup. A
numerical mismatch remains visible even if its timing is fast. Double-precision
reference work would run separately on CPU: MPS does not support float64.

`--tf-placement strict` remains the CLI default when the option is omitted. It
disables TensorFlow soft placement and is useful for probing GPU kernel coverage;
the recommended commands explicitly select `mixed` to measure practical execution.
Compare mixed TensorFlow timings as CPU/GPU timings, not as evidence that every
TensorFlow operation ran on Metal.

For a targeted follow-up, the runner also accepts space-separated selections such
as `--backends torch --devices cpu --repeats 1`. The default commands above retain
all four combinations for the initial comparison.

Setup references: [Apple's TensorFlow Metal guide](https://developer.apple.com/metal/tensorflow-plugin/),
[tensorflow-metal release files](https://pypi.org/project/tensorflow-metal/),
[PyTorch 2.15 MPS requirements](https://docs.pytorch.org/docs/2.15/notes/mps.html),
and [uv Python architecture selection](https://docs.astral.sh/uv/concepts/python-versions/).
