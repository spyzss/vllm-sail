# SPDX-License-Identifier: Apache-2.0
"""Native PPU Multi-LoRA Punica wrapper.

Dispatches decode (BGMV) and prefill/V1 segmented (SGMV) multi-slice LoRA
shrink, expand, embedding, and logits operations to the plugin-private
``torch.ops._ppu_C`` kernels with zero ``.item()`` host syncs and zero
intermediate FP32->BF16/FP16 cast allocations so ``torch.compile(fullgraph=True)``
traces without graph breaks.
"""

from __future__ import annotations

from typing import Any

import torch
from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU

from vllm_sail import _custom_ops as sail_ops

_MAX_SLICES = 3


def _valid_weight(
    weight: torch.Tensor,
    ref: torch.Tensor,
    num_loras: int,
    rows: int,
    cols: int,
) -> bool:
    return (
        weight.device == ref.device
        and weight.dtype == ref.dtype
        and weight.dim() in (3, 4)
        and (weight.dim() == 3 or weight.size(1) == 1)
        and weight.size(0) == num_loras
        and weight.stride(-1) == 1
        and weight.size(-2) == rows
        and weight.size(-1) == cols
    )


class PunicaWrapperPPU(PunicaWrapperGPU):
    """Native PPU Multi-LoRA Punica wrapper backed by ``vllm_sail._C``."""

    @staticmethod
    def _can_use_ppu_shrink(
        y: torch.Tensor,
        x_2d: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
    ) -> bool:
        num_slices = len(lora_a_stacked)
        if num_slices < 1 or num_slices > _MAX_SLICES:
            return False
        if not (x_2d.is_cuda and y.is_cuda) or x_2d.device != y.device:
            return False
        if x_2d.dtype not in (torch.float16, torch.bfloat16):
            return False
        if y.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        if y.dim() != 3 or y.size(0) != num_slices or y.size(1) != x_2d.size(0):
            return False
        if x_2d.stride(-1) != 1 or y.stride(2) != 1:
            return False
        m = y.size(1)
        r = y.size(2)
        h = x_2d.size(1)
        if r <= 0 or h <= 0:
            return False
        # Reject zero/negative strides on non-singleton dims and overlapping
        # slice/row storage.
        if y.stride(0) < 0 or y.stride(1) < 0:
            return False
        if m > 1 and y.stride(1) < r:
            return False
        if num_slices > 1:
            slice_span = ((m - 1) * y.stride(1) + r) if m > 0 else 0
            # Also accept [M, slices, R] storage transposed to [slices, M, R].
            interleaved = (
                y.stride(0) >= r and y.stride(1) >= (num_slices - 1) * y.stride(0) + r
            )
            if y.stride(0) < slice_span and not interleaved:
                return False
        num_loras = lora_a_stacked[0].size(0)
        if num_loras <= 0:
            return False
        for w in lora_a_stacked:
            if not _valid_weight(w, x_2d, num_loras, r, h):
                return False
        return True

    @staticmethod
    def _can_use_ppu_expand(
        y_2d: torch.Tensor,
        x: torch.Tensor,
        lora_b_stacked: tuple[torch.Tensor, ...],
        weight_sizes: list[int],
        offset_start: int,
    ) -> bool:
        num_slices = len(lora_b_stacked)
        if num_slices < 1 or num_slices > _MAX_SLICES or offset_start < 0:
            return False
        if not (x.is_cuda and y_2d.is_cuda) or x.device != y_2d.device:
            return False
        if y_2d.dtype not in (torch.float16, torch.bfloat16):
            return False
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        if x.dim() != 3 or x.size(0) != num_slices or x.size(1) != y_2d.size(0):
            return False
        if x.stride(-1) != 1 or y_2d.stride(-1) != 1:
            return False
        if y_2d.stride(0) < 0 or (y_2d.size(0) > 1 and y_2d.stride(0) < y_2d.size(1)):
            return False
        if offset_start + sum(weight_sizes) > y_2d.size(1):
            return False
        r = x.size(2)
        if r <= 0:
            return False
        num_loras = lora_b_stacked[0].size(0)
        if num_loras <= 0:
            return False
        for w, sz in zip(lora_b_stacked, weight_sizes, strict=True):
            if sz <= 0 or not _valid_weight(w, y_2d, num_loras, sz, r):
                return False
        return True

    def _routing_args(
        self, num_rows: int, *, use_prompt_meta: bool = False
    ) -> tuple[torch.Tensor, ...] | None:
        """Use the same row mapping and dynamic CPU flag for both projections."""
        meta = getattr(
            self,
            "prompt_mapping_meta" if use_prompt_meta else "token_mapping_meta",
            None,
        )
        if getattr(meta, "no_lora_flag_cpu", None) is None:
            return None
        if self.is_prefill:
            indices = getattr(meta, "token_indices_sorted_by_lora_ids", None)
        else:
            indices = getattr(
                self,
                "sampler_indices" if use_prompt_meta else "token_lora_indices",
                None,
            )
        if (
            indices is None
            or not indices.is_cuda
            or indices.dim() != 1
            or indices.stride(0) != 1
            or indices.size(0) < num_rows
        ):
            return None
        if not self.is_prefill:
            return indices, meta.no_lora_flag_cpu
        starts = getattr(meta, "lora_token_start_loc", None)
        lengths = getattr(meta, "num_tokens_per_lora", None)
        adapters = getattr(meta, "active_lora_ids", None)
        if starts is None or lengths is None or adapters is None:
            return None
        return (
            starts[:-1],
            lengths,
            adapters,
            indices,
            meta.no_lora_flag_cpu,
        )

    def _dispatch_ppu_shrink(
        self,
        x_2d: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        y_list: list[torch.Tensor],
        scale: float,
        routing: tuple[torch.Tensor, ...],
    ) -> None:
        shrink = (
            sail_ops.ppu_sgmv_shrink if self.is_prefill else sail_ops.ppu_bgmv_shrink
        )
        shrink(x_2d, list(lora_a_stacked), y_list, *routing, scale, add_inputs=False)

    def _dispatch_ppu_expand(
        self,
        x_list: list[torch.Tensor],
        lora_b_stacked: tuple[torch.Tensor, ...],
        y_2d: torch.Tensor,
        offsets: list[int],
        weight_sizes: list[int],
        routing: tuple[torch.Tensor, ...],
        *,
        add_inputs: bool,
    ) -> None:
        expand = (
            sail_ops.ppu_sgmv_expand_slice
            if self.is_prefill
            else sail_ops.ppu_bgmv_expand_slice
        )
        expand(
            x_list,
            list(lora_b_stacked),
            y_2d,
            *routing,
            offsets,
            weight_sizes,
            1.0,
            add_inputs=bool(add_inputs),
            cast_acc_before_add=True,
        )

    def add_shrink(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        scale: float,
        **kwargs: Any,
    ) -> None:
        if y.dim() == 3 and y.size(2) == 0:
            return
        x_2d = x if x.dim() == 2 else x.reshape(-1, x.shape[-1])
        routing = self._routing_args(x_2d.size(0))
        if routing is None or not self._can_use_ppu_shrink(y, x_2d, lora_a_stacked):
            return super().add_shrink(y, x, lora_a_stacked, scale, **kwargs)

        y_list = [y[i] for i in range(len(lora_a_stacked))]
        self._dispatch_ppu_shrink(x_2d, lora_a_stacked, y_list, scale, routing)

    def add_expand(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_b_stacked: tuple[torch.Tensor, ...],
        output_slices: tuple[int, ...],
        offset_start: int = 0,
        add_inputs: bool = True,
        **kwargs: Any,
    ) -> None:
        if y.dim() == 2:
            y_2d = y
        else:
            try:
                y_2d = y.view(-1, y.shape[-1])
            except RuntimeError:
                return super().add_expand(
                    y,
                    x,
                    lora_b_stacked,
                    output_slices,
                    offset_start=offset_start,
                    add_inputs=add_inputs,
                    **kwargs,
                )

        assert x.dim() == 3 and x.size(0) == len(output_slices)

        # Advance slice offsets & widths by B-weight output width (`w.shape[-2]`),
        # matching upstream vLLM Triton LoRA expand semantics.
        weight_sizes = [int(w.shape[-2]) for w in lora_b_stacked]
        routing = self._routing_args(y_2d.size(0))
        if routing is None or not self._can_use_ppu_expand(
            y_2d, x, lora_b_stacked, weight_sizes, offset_start
        ):
            return super().add_expand(
                y,
                x,
                lora_b_stacked,
                output_slices,
                offset_start=offset_start,
                add_inputs=add_inputs,
                **kwargs,
            )

        # Pass FP32 shrink intermediates directly into the native HGGC expand
        # kernels, which round each FP32 input element to y_2d.dtype on the fly
        # in registers before IEEE-FP32 FMA / Tensor Core MMA (zero copy, zero
        # extra cast kernel launch).
        x_list = [x[i] for i in range(len(lora_b_stacked))]
        offsets: list[int] = []
        cur = int(offset_start)
        for sz in weight_sizes:
            offsets.append(cur)
            cur += sz

        self._dispatch_ppu_expand(
            x_list,
            lora_b_stacked,
            y_2d,
            offsets,
            weight_sizes,
            routing,
            add_inputs=add_inputs,
        )

    def add_lora_embedding(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        add_inputs: bool = True,
        **kwargs: Any,
    ) -> None:
        """Apply native HGGC expand for ``VocabParallelEmbeddingWithLoRA``."""
        if x.dim() != 2 or y.dim() != 2 or lora_b_stacked.dim() not in (3, 4):
            return super().add_lora_embedding(
                y, x, lora_b_stacked, add_inputs=add_inputs, **kwargs
            )

        x_3d = x.unsqueeze(0)
        lora_b_tuple = (lora_b_stacked,)
        weight_sizes = [int(lora_b_stacked.shape[-2])]
        routing = self._routing_args(y.size(0))
        if routing is None or not self._can_use_ppu_expand(
            y, x_3d, lora_b_tuple, weight_sizes, 0
        ):
            return super().add_lora_embedding(
                y, x, lora_b_stacked, add_inputs=add_inputs, **kwargs
            )

        self._dispatch_ppu_expand(
            [x],
            lora_b_tuple,
            y,
            [0],
            weight_sizes,
            routing,
            add_inputs=add_inputs,
        )

    def add_lora_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        scale: float,
        output_slices: tuple[int, ...],
        *,
        buffer: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        assert len(lora_a_stacked) == len(lora_b_stacked) == len(output_slices)
        if buffer is None:
            r = lora_b_stacked[0].size(-1)
            x_rows = x.size(0) if x.dim() == 2 else x.numel() // x.shape[-1]
            buffer = torch.empty(
                (len(output_slices), x_rows, r),
                dtype=torch.float32,
                device=x.device,
            )
        add_inputs = kwargs.pop("add_inputs", True)
        offset_start = kwargs.pop("offset_start", 0)
        self.add_shrink(buffer, x, lora_a_stacked, scale, **kwargs)
        self.add_expand(
            y,
            buffer,
            lora_b_stacked,
            output_slices,
            offset_start=offset_start,
            add_inputs=add_inputs,
            **kwargs,
        )

    def add_lora_logits(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        scale: float,
        *,
        buffer: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        """Apply native HGGC shrink + zero-copy FP32 expand for ``LogitsProcessorWithLoRA``."""
        assert buffer is None, "add_lora_logits allocates its own FP32 buffer"
        y_2d = y.view(-1, y.shape[-1])
        x_2d = x.view(-1, x.shape[-1])

        routing = self._routing_args(x_2d.size(0), use_prompt_meta=True)
        # Check the projections before allocating the temporary. The upstream
        # fallback creates its own buffer (for example, for FP32 logits).
        h = x_2d.size(1)
        if lora_a_stacked.dim() in (3, 4) and lora_b_stacked.dim() in (3, 4):
            num_loras = lora_a_stacked.size(0)
            r = lora_b_stacked.size(-1)
            width = lora_b_stacked.size(-2)
        else:
            num_loras = r = width = 0
        if (
            routing is None
            or x_2d.size(0) != y_2d.size(0)
            or not (x_2d.is_cuda and y_2d.is_cuda)
            or x_2d.device != y_2d.device
            or x_2d.dtype not in (torch.float16, torch.bfloat16)
            or y_2d.dtype not in (torch.float16, torch.bfloat16)
            or x_2d.stride(-1) != 1
            or y_2d.stride(-1) != 1
            or (y_2d.size(0) > 1 and y_2d.stride(0) < y_2d.size(1))
            or num_loras <= 0
            or h <= 0
            or r <= 0
            or not 0 < width <= y_2d.size(1)
            or not _valid_weight(lora_a_stacked, x_2d, num_loras, r, h)
            or not _valid_weight(lora_b_stacked, y_2d, num_loras, width, r)
        ):
            return super().add_lora_logits(
                y, x, lora_a_stacked, lora_b_stacked, scale, buffer=buffer, **kwargs
            )

        buf = torch.empty((x_2d.size(0), r), dtype=torch.float32, device=x_2d.device)
        self._dispatch_ppu_shrink(
            x_2d,
            (lora_a_stacked,),
            [buf],
            scale,
            routing,
        )
        self._dispatch_ppu_expand(
            [buf],
            (lora_b_stacked,),
            y_2d,
            [0],
            [width],
            routing,
            add_inputs=True,
        )
