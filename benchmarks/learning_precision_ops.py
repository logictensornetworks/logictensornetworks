"""Benchmark-only linear backward with bounded float64 parameter accumulation."""

from __future__ import annotations

from typing import Any

import torch


class _AccurateLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        chunk_rows: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(inputs, weight)
        ctx.bias_dtype = bias.dtype
        ctx.chunk_rows = chunk_rows
        return inputs @ weight + bias

    @staticmethod
    def backward(
        ctx: Any, gradient: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        inputs, weight = ctx.saved_tensors
        input_gradient = gradient @ weight.T if ctx.needs_input_grad[0] else None
        weight_gradient = (
            torch.zeros_like(weight, dtype=torch.float64) if ctx.needs_input_grad[1] else None
        )
        bias_gradient = (
            gradient.new_zeros((1,), dtype=torch.float64) if ctx.needs_input_grad[2] else None
        )
        if weight_gradient is not None or bias_gradient is not None:
            for start in range(0, len(inputs), ctx.chunk_rows):
                end = start + ctx.chunk_rows
                upstream = gradient[start:end].to(torch.float64)
                if weight_gradient is not None:
                    block = inputs[start:end].to(torch.float64)
                    weight_gradient = weight_gradient + block.T @ upstream
                if bias_gradient is not None:
                    bias_gradient = bias_gradient + upstream.sum(dim=0)
        if weight_gradient is not None:
            weight_gradient = weight_gradient.to(weight.dtype)
        if bias_gradient is not None:
            bias_gradient = bias_gradient.to(ctx.bias_dtype)
        return input_gradient, weight_gradient, bias_gradient, None


def linear(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    accurate: bool = False,
    chunk_rows: int = 65536,
) -> torch.Tensor:
    """Evaluate [N,D] @ [D,1] + [1] with native or accurate parameter gradients.

    Inputs, weight and bias must share a floating-point dtype. Accurate mode keeps
    the native forward and input-gradient matrix products; only weight and bias
    gradients use chunked float64 products/sums before casting to the parameter dtype.
    This is an experimental benchmark adapter, not an LTN runtime operation.
    """
    if not accurate:
        return inputs @ weight + bias
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive.")
    if inputs.ndim != 2 or weight.shape != (inputs.shape[1], 1) or bias.shape != (1,):
        raise ValueError("Expected inputs [N,D], weight [D,1], and bias [1].")
    if not inputs.is_floating_point() or inputs.dtype != weight.dtype or weight.dtype != bias.dtype:
        raise ValueError("Inputs, weight and bias must share a floating-point dtype.")
    return _AccurateLinear.apply(inputs, weight, bias, chunk_rows)
