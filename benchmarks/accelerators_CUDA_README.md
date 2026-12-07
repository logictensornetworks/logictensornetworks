# Validate LTN on an NVIDIA GPU

Use one Linux NVIDIA GPU machine to compare TensorFlow CPU/CUDA and PyTorch
CPU/CUDA. Run the smoke check first, then the standard benchmark. Each worker
runs in a fresh process, and workers run serially. Both frameworks execute
eagerly with float32 tensors and momentum-free SGD.

The [NVIDIA A40 validation report](../reports/backend-cuda-validation.md) records
real CUDA execution with both backends. Smoke passed; all 72 standard workers
completed, with two numerical comparisons flagging the previously observed
TensorFlow CPU accumulation error. The report preserves those failures and
compares the gradients with an independent float64 reference.

## 1. Check the machine

Use Linux x86_64, such as Ubuntu 22.04 or 24.04, with an NVIDIA GPU exposed to the
container. An RTX A5000 with 24 GB VRAM is a suitable first test target. Use the
provider's existing NVIDIA driver, version **560.35.05 or newer** for this setup.
This is a conservative driver choice for the CUDA 12.6 packages, rather than a
claim about the lowest driver supported through CUDA compatibility modes.

In the machine's terminal, run:

```bash
uname -m
nvidia-smi
uv --version
```

The architecture must be `x86_64`; `nvidia-smi` must show the assigned GPU and its
driver. If the GPU is missing or the driver is too old, fix the provider's machine
selection or GPU exposure before continuing. Do not install a kernel driver
inside the container. The Python packages below supply their CUDA libraries;
they do not require a system CUDA toolkit installation. The CUDA version shown
by `nvidia-smi` describes driver compatibility, not the version of each Python
environment's libraries.

If `uv` is missing, install it and load its shell setup:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

## 2. Get the branch and install separate environments

Use a fresh checkout name. If it already exists, choose another name or update
your existing checkout explicitly.

Install on the container's local disk. On providers where `/workspace` is a
network-backed volume, extracting the CUDA wheels there can time out. The
commands below use `/tmp` for the checkout, environments and package cache,
and `/workspace` for result files. Allow enough local disk space for both
framework environments and their CUDA packages; the validated container used
60 GB. The longer download timeout also helps with large wheels.

```bash
export UV_HTTP_TIMEOUT=300
export UV_CACHE_DIR=/tmp/ltn-uv-cache
export UV_CONCURRENT_DOWNLOADS=4

cd /tmp
git clone --branch test/cuda-validation --single-branch \
  https://github.com/logictensornetworks/logictensornetworks.git ltn-cuda-validation
cd ltn-cuda-validation

uv venv --python 3.12 .venv-cuda-tensorflow
uv venv --python 3.12 .venv-cuda-torch

uv pip install --python .venv-cuda-tensorflow/bin/python \
  --requirement benchmarks/requirements-cuda-tensorflow.txt \
  --editable '.[parser]'

uv pip install --python .venv-cuda-torch/bin/python \
  --requirement benchmarks/requirements-cuda-torch.txt \
  --editable '.[parser]'

uv pip check --python .venv-cuda-tensorflow/bin/python
uv pip check --python .venv-cuda-torch/bin/python
```

The TensorFlow environment pins TensorFlow 2.18.1, Keras 3.8.0, NumPy 2.0.2 and
Lark 1.3.1. Keras is pinned to avoid changing its version between installations.
The Torch environment pins the official **Torch 2.14.1 + CUDA 12.6** wheel for
CPython 3.12 on Linux x86_64, with the same NumPy and Lark versions. TensorFlow and
Torch require different CUDA-library versions, so keep these environments
separate. No `tensorflow-metal` package is used on Linux.

The Mac benchmark used Torch 2.15.0. This CUDA setup deliberately uses 2.14.1
because its CUDA 12.6 wheel supports a wider range of provider drivers than the
2.15.0 CUDA 13.2 wheel. Thus the Mac and CUDA runs differ in framework version as
well as hardware and platform; they are not a controlled hardware-only
comparison. The Mac archive also did not record its Keras version.

Verify GPU discovery in each environment:

```bash
.venv-cuda-tensorflow/bin/python -c \
  'import tensorflow as tf; devices = tf.config.list_physical_devices("GPU"); print(tf.__version__, devices); assert devices'

.venv-cuda-torch/bin/python -c \
  'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

Discovery is only an initial check. The smoke workload verifies actual operation
placement, values, gradients and updates. If installation or discovery fails,
preserve the failed command and its output before starting the benchmark.

The result ZIP records installed package names and versions for both selected
interpreters. New runs also record the oneDNN and CPU thread environment controls,
plus each framework's native thread configuration. TensorFlow's native value
`0` means automatic/default configuration; consult the recorded environment
settings as well. An unset oneDNN variable preserves the framework's default.
Only these named controls are recorded, not the complete environment.

The requirement files pin the main packages, not every transitive
dependency. For pip-compatible installation snapshots, also save separate freezes:

```bash
uv pip freeze --python .venv-cuda-tensorflow/bin/python \
  > /workspace/ltn-cuda-tensorflow-freeze-1.txt
uv pip freeze --python .venv-cuda-torch/bin/python \
  > /workspace/ltn-cuda-torch-freeze-1.txt
```

These files are separate from the benchmark ZIPs; return them alongside the ZIPs.

## 3. Run the smoke check

From the checkout directory:

```bash
.venv-cuda-tensorflow/bin/python benchmarks/accelerators.py \
  --accelerator cuda --tf32 disabled --tf-placement strict \
  --tensorflow-python .venv-cuda-tensorflow/bin/python \
  --torch-python .venv-cuda-torch/bin/python \
  --profile smoke --output /workspace/ltn-cuda-smoke-1
```

This runs 16 workers: behavior checks and three small training workloads on each
backend/device combination. Training workloads take three updates. The runner
checks GPU availability and placement, finite float32 values and gradients,
expected SGD updates, and numerical agreement with matched CPU runs. CUDA work
is synchronized before timing stops. `--tf32 disabled` explicitly disables TF32
for the controlled float32 comparison; it does not promise bitwise equality.

The command prints `Result: ok` or `Result: needs_review` and the ZIP path. A
successful exit requires all workers and comparisons to pass. Errors and
numerical mismatches still produce an archive with logs and available results.

**If smoke reports `needs_review`, stop and return
`/workspace/ltn-cuda-smoke-1.zip` before running the standard benchmark.**

TensorFlow strict placement is the default and is explicit above. If an
unsupported GPU kernel requires CPU placement, an intentional retry can use
`--tf-placement mixed` with a new output name. Mixed placement must still verify
GPU model parameters and model matrix multiplications, but allows intermediate
CPU operations. Its results are labeled separately and measure mixed CPU/GPU
execution. Do not silently substitute mixed placement for a failed strict run.

## 4. Run the standard benchmark after smoke passes

```bash
.venv-cuda-tensorflow/bin/python benchmarks/accelerators.py \
  --accelerator cuda --tf32 disabled --tf-placement strict \
  --tensorflow-python .venv-cuda-tensorflow/bin/python \
  --torch-python .venv-cuda-torch/bin/python \
  --profile standard --output /workspace/ltn-cuda-standard-1
```

This runs 72 workers: nine workloads, four backend/device combinations and two
process repetitions, with 20 measured SGD updates per training worker. Workloads
cover neural predicates, Cartesian/masked/paired relations, fact collections,
typed domains and transitivity. Correctness checks and warmup precede timing;
parameters reset to their initial values before the measured updates. Parsing,
model construction and data preparation are outside the warm training timing.

The runner refuses to overwrite an existing results directory or ZIP. Use new
names, such as `ltn-cuda-smoke-2`, for retries. Return the standard ZIP even if
that run fails.

Download these files before releasing the remote machine:

- `/workspace/ltn-cuda-smoke-1.zip`
- `/workspace/ltn-cuda-standard-1.zip`, if the standard run was started
- `/workspace/ltn-cuda-tensorflow-freeze-1.txt`
- `/workspace/ltn-cuda-torch-freeze-1.txt`

The runner packages results locally; it does not upload them or shut down the
machine. Once the downloads are verified, stop or terminate the rented machine
using the provider's controls and check any separately retained storage.

## Interpretation and setup references

Use CPU/CUDA comparisons from this same machine to assess acceleration. These
are eager training measurements, not compiled TensorFlow benchmarks, maximum
GPU-memory tests or held-out learning-accuracy measurements. They do not establish
performance on every NVIDIA architecture. Preserve failures rather than relaxing
the numerical tolerance to obtain a passing result.

Package references: [TensorFlow's CUDA installation guide](https://www.tensorflow.org/install/pip),
[TensorFlow 2.18.1 metadata](https://pypi.org/pypi/tensorflow/2.18.1/json),
[Keras 3.8.0](https://pypi.org/project/keras/3.8.0/),
[PyTorch's version-specific installation commands](https://pytorch.org/get-started/previous-versions/),
and [NVIDIA's CUDA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/).
