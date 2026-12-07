"""Validate one matched workload on CPU, Apple GPU or CUDA in an isolated process.

Both backends run eagerly with float32 and constant-rate, momentum-free SGD.
Correctness probes precede timing, so the first training call is not a cold import
or a cold-kernel measurement. Warmup updates are reset before the measured run.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _execution_environment() -> dict[str, str | None]:
    """Record numerical and thread settings without exposing unrelated environment data."""
    names = (
        "TF_ENABLE_ONEDNN_OPTS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    )
    return {name: os.environ.get(name) for name in names}


def _threading_configuration(native: Any, backend: str) -> dict[str, Any]:
    """Read native thread configuration without changing the framework's settings."""
    if backend == "torch":
        return {
            "intra_op_threads": native.get_num_threads(),
            "inter_op_threads": native.get_num_interop_threads(),
            "interpretation": "Native thread configuration reported by PyTorch",
        }
    return {
        "intra_op_threads": native.config.threading.get_intra_op_parallelism_threads(),
        "inter_op_threads": native.config.threading.get_inter_op_parallelism_threads(),
        "interpretation": (
            "Native TensorFlow configuration: 0 means automatic/default, not zero execution "
            "threads; consult execution_environment for inherited thread settings"
        ),
    }


def _stage(record: dict, name: str) -> None:
    record["stage"] = name
    print(json.dumps({"stage": name}), flush=True)


def _cuda_precision(native: Any, backend: str, requested: str) -> dict:
    precision = {
        "requested_tf32": requested,
        "applicable": True,
        "scope": "configured native settings; not a profile of executed kernel algorithms",
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
    }
    if backend == "tensorflow":
        if requested == "disabled":
            native.config.experimental.enable_tensor_float_32_execution(False)
        precision.update(
            api="tensorflow_tf32",
            tf32_execution_enabled=native.config.experimental.tensor_float_32_execution_enabled(),
        )
        return precision
    precision["torch_allow_tf32_cublas_override"] = os.environ.get(
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"
    )
    matmul, cudnn = native.backends.cuda.matmul, native.backends.cudnn
    # New Torch versions prohibit mixing this API with legacy allow_tf32 controls.
    if hasattr(matmul, "fp32_precision") and hasattr(cudnn, "fp32_precision"):
        # Per-operation "none" values inherit this setting in the default lane.
        precision["global_fp32_precision"] = getattr(native.backends, "fp32_precision", None)
        settings = {"matmul": matmul, "cudnn": cudnn}
        for name in ("conv", "rnn"):
            operation = getattr(cudnn, name, None)
            if operation is not None and hasattr(operation, "fp32_precision"):
                settings["cudnn_" + name] = operation
        for name, setting in settings.items():
            if requested == "disabled":
                setting.fp32_precision = "ieee"
            precision[name + "_fp32_precision"] = setting.fp32_precision
        precision["api"] = "fp32_precision"
    else:
        if requested == "disabled":
            matmul.allow_tf32 = False
            cudnn.allow_tf32 = False
        precision.update(
            api="allow_tf32",
            matmul_allow_tf32=matmul.allow_tf32,
            cudnn_allow_tf32=cudnn.allow_tf32,
        )
    return precision


def _configure(
    backend: str,
    requested: str,
    tf_placement: str = "strict",
    *,
    accelerator: str = "apple",
    tf32: str = "disabled",
) -> tuple[Any, str, dict]:
    """Configure before creating tensors; a GPU request always requires an available GPU."""
    os.environ["LTN_BACKEND"] = backend
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    os.environ["PYTORCH_MPS_FAST_MATH"] = "0"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "4")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    cuda_gpu = accelerator == "cuda" and requested == "gpu"
    if accelerator == "cuda" and requested == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if cuda_gpu and tf32 == "disabled":
        # These overrides act below the normal framework precision controls.
        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
        if backend == "torch":
            os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    if accelerator == "apple" and requested == "gpu" and platform.system() != "Darwin":
        raise RuntimeError("Apple GPU validation requires macOS; CPU fallback is disabled.")
    if backend == "torch":
        import torch as native

        native.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
        native.set_num_interop_threads(1)
        native.set_default_dtype(native.float32)
        native.manual_seed(20261202)
        if accelerator == "cuda":
            if cuda_gpu and native.version.cuda is None:
                raise RuntimeError("PyTorch was not built with CUDA.")
            if cuda_gpu and not native.cuda.is_available():
                raise RuntimeError("No available CUDA GPU; CPU fallback is disabled.")
            device = "cuda:0" if cuda_gpu else "cpu"
            info = {
                "cuda_version": native.version.cuda,
                "cudnn_version": native.backends.cudnn.version(),
                "cuda_hidden_for_cpu": requested == "cpu",
            }
            if cuda_gpu:
                properties = native.cuda.get_device_properties(0)
                info["device_details"] = {
                    "name": properties.name,
                    "compute_capability": [properties.major, properties.minor],
                    "total_memory_bytes": properties.total_memory,
                }
        else:
            if requested == "gpu" and not native.backends.mps.is_available():
                raise RuntimeError("No available Apple MPS GPU; CPU fallback is disabled.")
            device = "mps" if requested == "gpu" else "cpu"
            info = {
                "mps_built": native.backends.mps.is_built(),
                "mps_available": native.backends.mps.is_available(),
                "mps_fallback": False,
                "mps_fast_math": False,
            }
    else:
        import tensorflow as native

        mixed = requested == "gpu" and tf_placement == "mixed"
        native.config.set_soft_device_placement(mixed)
        if cuda_gpu and not native.test.is_built_with_cuda():
            raise RuntimeError("TensorFlow was not built with CUDA.")
        physical = native.config.list_physical_devices("GPU")
        if requested == "cpu":
            native.config.set_visible_devices([], "GPU")
        elif not physical:
            label = "CUDA GPU" if accelerator == "cuda" else "TensorFlow Apple GPU"
            raise RuntimeError(f"No available {label}; GPU execution is required.")
        else:
            native.config.set_visible_devices([physical[0]], "GPU")
        native.keras.mixed_precision.set_global_policy("float32")
        native.keras.utils.set_random_seed(20261202)
        device = "/GPU:0" if requested == "gpu" else "/CPU:0"
        info = {
            "physical_gpus": [value.name for value in physical],
            "soft_device_placement": mixed,
        }
        if accelerator == "cuda":
            info["build_info"] = native.sysconfig.get_build_info()
            info["cuda_hidden_for_cpu"] = requested == "cpu"
            if cuda_gpu:
                info["device_details"] = native.config.experimental.get_device_details(physical[0])
        else:
            try:
                info["tensorflow_metal_version"] = importlib.metadata.version("tensorflow-metal")
            except importlib.metadata.PackageNotFoundError:
                info["tensorflow_metal_version"] = None
    info["precision"] = (
        _cuda_precision(native, backend, tf32)
        if cuda_gpu
        else {"requested_tf32": tf32, "applicable": False}
    )
    return native, device, info


def _device(value: Any, backend: str) -> str:
    if backend == "torch":
        return str(value.device)
    # Keras 3 wraps a ResourceVariable, while Keras 2 exposes it directly.
    if not hasattr(value, "device"):
        value = value.value
    return str(value.device)


def _placement_checks(
    observed: dict, backend: str, device: str, tf_placement: str = "strict"
) -> dict[str, bool]:
    from benchmarks.accelerator_checks import _device_matches, _result_device_matches

    return {
        "parameter_placement": bool(observed["parameters"])
        and all(_device_matches(value, backend, device) for value in observed["parameters"]),
        "model_matmul_placement": bool(observed["model_matmuls"])
        and all(_device_matches(value, backend, device) for value in observed["model_matmuls"]),
        "output_placement": _result_device_matches(
            observed["initial_output"], backend, device, tf_placement
        ),
        "gradient_placement": bool(observed["initial_gradients"])
        and all(
            _result_device_matches(value, backend, device, tf_placement)
            for value in observed["initial_gradients"]
        ),
    }


def _memory(native: Any, backend: str, device: str) -> dict:
    if backend == "torch" and device.startswith("cuda:"):
        return {
            "current_allocated_bytes": native.cuda.memory_allocated(device),
            "peak_allocated_bytes": native.cuda.max_memory_allocated(device),
            "current_reserved_bytes": native.cuda.memory_reserved(device),
            "peak_reserved_bytes": native.cuda.max_memory_reserved(device),
        }
    if device == "mps":
        names = ("current_allocated_memory", "driver_allocated_memory", "recommended_max_memory")
        try:
            return {
                name + "_bytes": getattr(native.mps, name)()
                for name in names
                if hasattr(native.mps, name)
            }
        except (ValueError, RuntimeError) as error:
            return {"unavailable": str(error)}
    if backend == "tensorflow" and "GPU" in device:
        try:
            return native.config.experimental.get_memory_info("GPU:0")
        except (ValueError, RuntimeError) as error:
            return {"unavailable": str(error)}
    return {}


def _reset_peak_memory(native: Any, backend: str, device: str, accelerator: str) -> dict:
    if accelerator != "cuda" or device.lower() in ("cpu", "/cpu:0"):
        return {}
    try:
        if backend == "torch":
            native.cuda.reset_peak_memory_stats(device)
        else:
            native.config.experimental.reset_memory_stats("GPU:0")
        return {"peak_stats_reset": True}
    except (ValueError, RuntimeError) as error:
        return {"peak_stats_reset": False, "peak_reset_error": str(error)}


def _synchronize(
    native: Any, backend: str, device: str, parameters: list[Any], sat: Any | None = None
) -> None:
    if backend == "torch":
        if device.startswith("cuda:"):
            native.cuda.synchronize(device)
        elif device == "mps":
            native.mps.synchronize()
    else:
        # A pre-update loss alone does not wait for subsequent optimizer writes.
        for parameter in parameters:
            native.reduce_sum(parameter).numpy()
        if sat is not None:
            sat.numpy()


def _training(
    ltn: Any, native: Any, backend: str, device: str, case: dict, steps: int, record: dict
) -> None:
    _stage(record, "build")
    import numpy as np

    from benchmarks.accelerator_checks import _result_device_matches

    if case["kind"] in ("neural", "relations"):
        from performance_native import build
    else:
        from performance_kb import build

    workload = build(ltn, native, backend, case)
    evaluate, parameters = workload["evaluate"], workload["parameters"]
    record.update(details=workload["details"], units_per_step=workload["units"])
    learning_rate = float(case.get("lr", 0.05))
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("The SGD learning rate must be finite and positive.")
    record["optimizer"] = {"name": "SGD", "learning_rate": learning_rate, "momentum": 0}

    def array(value: Any) -> Any:
        return value.detach().cpu().numpy() if backend == "torch" else value.numpy()

    def derivatives() -> tuple[Any, list[Any], list[Any]]:
        if backend == "tensorflow":
            with native.GradientTape() as tape:
                sat = evaluate(tape=tape, training=True)
                loss = 1.0 - sat
            params = parameters()
            return sat, params, tape.gradient(loss, params)
        sat = evaluate(training=True)
        params = parameters()
        return sat, params, list(native.autograd.grad(1.0 - sat, params))

    _stage(record, "initial_gradients")
    placement = {"model_matmuls": [], "observation_scope": "initial_eager_forward_only"}
    record["placement"] = placement
    workload["set_matmul_observer"](
        lambda value: placement["model_matmuls"].append(_device(value, backend))
    )
    try:
        initial_sat, params, gradients = derivatives()
    finally:
        # Neither warmup nor timed execution performs observation or retains model tensors.
        workload["set_matmul_observer"](None)
    if not params or any(gradient is None for gradient in gradients):
        raise AssertionError("Workload parameters must have connected gradients.")
    placement.update(
        parameters=[_device(value, backend) for value in params],
        initial_output=_device(initial_sat, backend),
        initial_gradients=[_device(value, backend) for value in gradients],
    )
    checks = _placement_checks(placement, backend, device, record["tf_placement"])
    record["checks"] = checks
    if not all(checks.values()):
        raise AssertionError(f"Requested {device}, observed placement {placement}")
    initial = [array(value).copy() for value in params]
    gradient_arrays = [array(value).copy() for value in gradients]
    initial_value = float(array(initial_sat))
    record.update(
        initial_parameters=[value.tolist() for value in initial],
        initial_gradients=[value.tolist() for value in gradient_arrays],
        initial_sat=initial_value,
    )
    checks.update(
        float32=all(value.dtype == np.float32 for value in [*initial, *gradient_arrays]),
        finite_initial_parameters=all(np.isfinite(value).all() for value in initial),
        finite_gradients=all(np.isfinite(value).all() for value in gradient_arrays),
        nonzero_model_gradients=any(np.any(value != 0) for value in gradient_arrays),
        initial_satisfaction=math.isfinite(initial_value) and 0 <= initial_value <= 1,
    )
    if not all(checks.values()):
        raise AssertionError(f"Initial correctness checks failed: {checks}")
    _stage(record, "optimizer")
    if backend == "torch":
        optimizer = native.optim.SGD(params, lr=learning_rate, momentum=0, foreach=False)
    else:
        optimizer = native.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.0)
        optimizer.build(params)

    def apply(grads: list[Any]) -> None:
        if backend == "tensorflow":
            optimizer.apply_gradients(zip(grads, params, strict=True))
        else:
            for parameter, gradient in zip(params, grads, strict=True):
                parameter.grad = gradient
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    def step() -> Any:
        sat, _, grads = derivatives()
        apply(grads)
        return sat.detach() if backend == "torch" else sat

    def synchronize(sat: Any | None = None) -> None:
        _synchronize(native, backend, device, params, sat)

    def reset() -> None:
        for parameter, value in zip(params, initial, strict=True):
            if backend == "tensorflow":
                parameter.assign(value)
            else:
                with native.no_grad():
                    parameter.copy_(native.as_tensor(value, device=parameter.device))
        if backend == "tensorflow":
            optimizer.iterations.assign(0)
        synchronize()

    _stage(record, "one_update")
    apply(gradients)
    updated = [array(value).copy() for value in params]
    record["one_update_parameters"] = [value.tolist() for value in updated]
    record["one_update_sat"] = float(array(evaluate(training=False)))
    checks["sgd_update"] = all(
        np.allclose(after, before - learning_rate * gradient, rtol=1e-6, atol=1e-7)
        for before, gradient, after in zip(initial, gradient_arrays, updated, strict=True)
    )

    _stage(record, "first_training_call")
    reset()
    started = time.perf_counter()
    sat = step()
    synchronize(sat)
    first_step_s = time.perf_counter() - started
    _stage(record, "warmup")
    for _ in range(2):
        sat = step()
    synchronize(sat)
    reset()
    checks["warmup_reset"] = all(
        np.array_equal(array(parameter), value)
        for parameter, value in zip(params, initial, strict=True)
    )

    _stage(record, "timed_training")
    synchronize()
    memory_reset = _reset_peak_memory(native, backend, device, record["accelerator"])
    started = time.perf_counter()
    satisfactions = [step() for _ in range(steps)]
    synchronize(satisfactions[-1])
    training_s = time.perf_counter() - started
    timed_memory = None
    if memory_reset:
        timed_memory = {
            **_memory(native, backend, device),
            **memory_reset,
            "measurement_scope": "timed_training"
            if memory_reset["peak_stats_reset"]
            else "process_peak_reset_failed",
            "includes_existing_allocations": True,
        }
    synchronization = "CPU"
    if backend == "tensorflow":
        synchronization = "updated variable reductions and output .numpy()"
    elif device.startswith("cuda:"):
        synchronization = "torch.cuda.synchronize"
    elif device == "mps":
        synchronization = "torch.mps.synchronize"
    record["timing"] = {
        "first_training_step_s": first_step_s,
        "warmup_steps": 2,
        "warm_training_s": training_s,
        "warm_step_ms": training_s * 1000 / steps,
        "synchronization": synchronization,
    }
    _stage(record, "finalize")
    final_sat = evaluate(training=False)
    placement["final_output"] = _device(final_sat, backend)
    final = [array(value).copy() for value in params]
    final_value = float(array(final_sat))
    record.update(
        final_parameters=[value.tolist() for value in final],
        final_sat=final_value,
        pre_update_sats=[float(array(value)) for value in satisfactions],
        memory=timed_memory if timed_memory is not None else _memory(native, backend, device),
    )
    checks.update(
        final_output_placement=_result_device_matches(
            placement["final_output"], backend, device, record["tf_placement"]
        ),
        finite_final_parameters=all(np.isfinite(value).all() for value in final),
        finite_training_satisfaction=all(
            math.isfinite(value) and 0 <= value <= 1
            for value in [record["one_update_sat"], *record["pre_update_sats"]]
        ),
        final_satisfaction=math.isfinite(final_value) and 0 <= final_value <= 1,
        nondecreasing_satisfaction=final_value >= initial_value - 2e-5,
    )
    # NumPy comparisons return np.bool_, which JSON deliberately does not accept.
    record["checks"] = {key: bool(value) for key, value in checks.items()}
    if not all(checks.values()):
        raise AssertionError(f"Correctness checks failed: {checks}")


def run(args: argparse.Namespace, record: dict) -> None:
    """Populate a result with actual placement, numerical snapshots and eager timings."""
    if args.steps < 1:
        raise ValueError("--steps must be positive.")
    case = json.loads(args.case)
    mixed = args.backend == "tensorflow" and args.device == "gpu" and args.tf_placement == "mixed"
    if args.backend == "torch":
        target = "torch-" + ("cuda" if args.accelerator == "cuda" else "mps")
        if args.device == "cpu":
            target = "torch-cpu"
    else:
        target = "tensorflow-" + ("cuda" if args.accelerator == "cuda" else "metal")
        target = target + "-" + args.tf_placement if args.device == "gpu" else "tensorflow-cpu"
    record.update(
        case=case,
        steps=args.steps,
        execution="eager",
        tf_placement=args.tf_placement,
        accelerator=args.accelerator,
        tf32=args.tf32,
        tensorflow_placement_policy=("mixed" if mixed else "strict")
        if args.backend == "tensorflow"
        else None,
        execution_target=target,
        allow_host_results=mixed,
    )
    _stage(record, "configure")
    try:
        native, device, info = _configure(
            args.backend,
            args.device,
            args.tf_placement,
            accelerator=args.accelerator,
            tf32=args.tf32,
        )
    finally:
        record["execution_environment"] = _execution_environment()
    record["threading_configuration"] = _threading_configuration(native, args.backend)
    _stage(record, "import_ltn")
    sys.path.insert(0, str(ROOT))
    import numpy as np

    import ltn

    ltn.set_backend(args.backend)
    record.update(
        device=device,
        precision=info.pop("precision"),
        device_info=info,
        versions={
            "framework": native.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
        },
        source_path=str(ROOT),
        source_sha=subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    with native.device(device):
        if case["kind"] == "checks":
            _stage(record, "behavior_checks")
            from accelerator_checks import run_checks

            record["checks"] = run_checks(ltn, native, args.backend, device, args.tf_placement)
            if any(value["status"] != "ok" for value in record["checks"]):
                raise AssertionError("One or more accelerator behavior checks failed.")
        else:
            _training(ltn, native, args.backend, device, case, args.steps, record)
    record["status"] = "ok"
    _stage(record, "complete")


def _json_safe(value: Any) -> Any:
    # Failed numerical checks still need valid JSON evidence. Nonfinite entries
    # become null, while the error and failed check retain their meaning.
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def main() -> int:
    """Write one new JSON result, including failures, without overwriting earlier evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("torch", "tensorflow"), required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--tf-placement", choices=("strict", "mixed"), default="strict")
    parser.add_argument("--accelerator", choices=("apple", "cuda"), default="apple")
    parser.add_argument("--tf32", choices=("disabled", "default"), default="disabled")
    parser.add_argument(
        "--case", required=True, help="JSON workload, using the existing CPU builders"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve before imports: a failed or interrupted run must not replace an old result.
    with args.output.open("x") as stream:
        record = {"status": "error", "backend": args.backend, "requested_device": args.device}
        started = time.perf_counter()
        try:
            run(args, record)
        except Exception as error:
            record.update(error=str(error), traceback=traceback.format_exc())
        record["wall_s"] = time.perf_counter() - started
        json.dump(_json_safe(record), stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": record["status"], "output": str(args.output)}), flush=True)
    return 0 if record["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
