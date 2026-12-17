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
        if y.dim() != 3 or y.size(0) < num_slices or y.size(1) != x_2d.size(0):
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
        if y.size(0) > 1:
            slice_span = ((m - 1) * y.stride(1) + r) if m > 0 else 0
            if y.stride(0) < slice_span:
                return False
        num_loras = lora_a_stacked[0].size(0)
        if num_loras <= 0:
            return False
        for w in lora_a_stacked:
            if (
                not w.is_cuda
                or w.device != x_2d.device
                or w.dtype != x_2d.dtype
                or w.dim() not in (3, 4)
                or (w.dim() == 4 and w.size(1) != 1)
                or w.size(0) != num_loras
                or w.stride(-1) != 1
                or w.size(-2) != r
                or w.size(-1) != h
            ):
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
        if x.dim() != 3 or x.size(0) < num_slices or x.size(1) != y_2d.size(0):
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
            if (
                not w.is_cuda
                or w.device != y_2d.device
                or w.dtype != y_2d.dtype
                or w.dim() not in (3, 4)
                or (w.dim() == 4 and w.size(1) != 1)
                or w.size(0) != num_loras
                or w.stride(-1) != 1
                or sz <= 0
                or w.size(-2) != sz
                or w.size(-1) != r
            ):
                return False
        return True

    def _ppu_segment_meta(
        self,
        meta: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract fullgraph-safe segment metadata from a ``LoRAKernelMeta``."""
        if meta is None:
            meta = self.token_mapping_meta
        return (
            meta.lora_token_start_loc[:-1],
            meta.num_tokens_per_lora,
            meta.active_lora_ids,
            meta.token_indices_sorted_by_lora_ids,
        )

    def _has_valid_routing_meta(
        self,
        num_rows: int,
        *,
        use_prompt_meta: bool = False,
    ) -> bool:
        """Check token/prompt routing metadata without host syncs."""
        meta = (
            getattr(self, "prompt_mapping_meta", None)
            if use_prompt_meta
            else getattr(self, "token_mapping_meta", None)
        )
        if meta is None or getattr(meta, "no_lora_flag_cpu", None) is None:
            return False
        if not self.is_prefill:
            indices = (
                getattr(self, "sampler_indices", None)
                if use_prompt_meta
                else getattr(self, "token_lora_indices", None)
            )
            if (
                indices is None
                or not indices.is_cuda
                or indices.dim() != 1
                or indices.stride(0) != 1
                or indices.size(0) < num_rows
            ):
                return False
            return True
        tok_sorted = getattr(meta, "token_indices_sorted_by_lora_ids", None)
        return (
            tok_sorted is not None
            and tok_sorted.is_cuda
            and tok_sorted.dim() == 1
            and tok_sorted.stride(0) == 1
            and tok_sorted.size(0) >= num_rows
        )

    def _dispatch_ppu_shrink(
        self,
        x_2d: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        y_list: list[torch.Tensor],
        scale: float,
        *,
        use_prompt_meta: bool = False,
        add_inputs: bool = False,
    ) -> None:
        meta = (
            self.prompt_mapping_meta if use_prompt_meta else self.token_mapping_meta
        )
        no_lora_flag_cpu = meta.no_lora_flag_cpu
        if not self.is_prefill:
            indices = (
                self.sampler_indices if use_prompt_meta else self.token_lora_indices
            )
            sail_ops.ppu_bgmv_shrink(
                x_2d,
                list(lora_a_stacked),
                y_list,
                indices,
                no_lora_flag_cpu,
                scale,
                add_inputs=add_inputs,
            )
        else:
            sail_ops.ppu_sgmv_shrink(
                x_2d,
                list(lora_a_stacked),
                y_list,
                *self._ppu_segment_meta(meta),
                no_lora_flag_cpu,
                scale,
                add_inputs=add_inputs,
            )

    def _dispatch_ppu_expand(
        self,
        x_list: list[torch.Tensor],
        lora_b_stacked: tuple[torch.Tensor, ...],
        y_2d: torch.Tensor,
        offsets: list[int],
        weight_sizes: list[int],
        *,
        use_prompt_meta: bool = False,
        scale: float = 1.0,
        add_inputs: bool = True,
        cast_acc_before_add: bool = True,
    ) -> None:
        meta = (
            self.prompt_mapping_meta if use_prompt_meta else self.token_mapping_meta
        )
        no_lora_flag_cpu = meta.no_lora_flag_cpu
        if not self.is_prefill:
            indices = (
                self.sampler_indices if use_prompt_meta else self.token_lora_indices
            )
            sail_ops.ppu_bgmv_expand_slice(
                x_list,
                list(lora_b_stacked),
                y_2d,
                indices,
                no_lora_flag_cpu,
                offsets,
                weight_sizes,
                scale,
                add_inputs=bool(add_inputs),
                cast_acc_before_add=bool(cast_acc_before_add),
            )
        else:
            sail_ops.ppu_sgmv_expand_slice(
                x_list,
                list(lora_b_stacked),
                y_2d,
                *self._ppu_segment_meta(meta),
                no_lora_flag_cpu,
                offsets,
                weight_sizes,
                scale,
                add_inputs=bool(add_inputs),
                cast_acc_before_add=bool(cast_acc_before_add),
            )

    def add_shrink(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        scale: float,
        **kwargs: Any,
    ) -> None:
        x_2d = x if x.dim() == 2 else x.reshape(-1, x.shape[-1])
        if not (
            self._can_use_ppu_shrink(y, x_2d, lora_a_stacked)
            and self._has_valid_routing_meta(x_2d.size(0), use_prompt_meta=False)
        ):
            return super().add_shrink(y, x, lora_a_stacked, scale, **kwargs)

        y_list = [y[i] for i in range(len(lora_a_stacked))]
        self._dispatch_ppu_shrink(
            x_2d,
            lora_a_stacked,
            y_list,
            scale,
            use_prompt_meta=False,
            add_inputs=False,
        )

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

        # Advance slice offsets & widths by B-weight output width (`w.shape[-2]`),
        # matching upstream vLLM Triton LoRA expand semantics.
        weight_sizes = [int(w.shape[-2]) for w in lora_b_stacked]
        if not (
            self._can_use_ppu_expand(
                y_2d, x, lora_b_stacked, weight_sizes, offset_start
            )
            and self._has_valid_routing_meta(y_2d.size(0), use_prompt_meta=False)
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
            use_prompt_meta=False,
            scale=1.0,
            add_inputs=bool(add_inputs),
            cast_acc_before_add=True,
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
        if y.dim() == 2:
            y_2d = y
        else:
            try:
                y_2d = y.view(-1, y.shape[-1])
            except RuntimeError:
                return super().add_lora_embedding(
                    y, x, lora_b_stacked, add_inputs=add_inputs, **kwargs
                )

        if x.dim() == 2:
            x_2d = x
        else:
            try:
                x_2d = x.view(-1, x.shape[-1])
            except RuntimeError:
                return super().add_lora_embedding(
                    y, x, lora_b_stacked, add_inputs=add_inputs, **kwargs
                )

        if lora_b_stacked.dim() not in (3, 4):
            return super().add_lora_embedding(
                y, x, lora_b_stacked, add_inputs=add_inputs, **kwargs
            )

        x_3d = x_2d.unsqueeze(0)
        lora_b_tuple = (lora_b_stacked,)
        weight_sizes = [int(lora_b_stacked.shape[-2])]
        if not (
            self._can_use_ppu_expand(y_2d, x_3d, lora_b_tuple, weight_sizes, 0)
            and self._has_valid_routing_meta(y_2d.size(0), use_prompt_meta=False)
        ):
            return super().add_lora_embedding(
                y, x, lora_b_stacked, add_inputs=add_inputs, **kwargs
            )

        self._dispatch_ppu_expand(
            [x_2d],
            lora_b_tuple,
            y_2d,
            [0],
            weight_sizes,
            use_prompt_meta=False,
            scale=1.0,
            add_inputs=bool(add_inputs),
            cast_acc_before_add=True,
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
        if y.dim() == 2:
            y_2d = y
        else:
            try:
                y_2d = y.view(-1, y.shape[-1])
            except RuntimeError:
                return super().add_lora_logits(
                    y,
                    x,
                    lora_a_stacked,
                    lora_b_stacked,
                    scale,
                    buffer=buffer,
                    **kwargs,
                )

        if x.dim() == 2:
            x_2d = x
        else:
            try:
                x_2d = x.view(-1, x.shape[-1])
            except RuntimeError:
                return super().add_lora_logits(
                    y,
                    x,
                    lora_a_stacked,
                    lora_b_stacked,
                    scale,
                    buffer=buffer,
                    **kwargs,
                )

        if (
            x_2d.size(0) != y_2d.size(0)
            or not (x_2d.is_cuda and y_2d.is_cuda)
            or x_2d.device != y_2d.device
            or lora_a_stacked.dim() not in (3, 4)
            or lora_b_stacked.dim() not in (3, 4)
            or int(lora_b_stacked.size(-1)) <= 0
            or y_2d.dtype not in (torch.float16, torch.bfloat16)
            or x_2d.dtype not in (torch.float16, torch.bfloat16)
            or not self._has_valid_routing_meta(x_2d.size(0), use_prompt_meta=True)
        ):
            return super().add_lora_logits(
                y,
                x,
                lora_a_stacked,
                lora_b_stacked,
                scale,
                buffer=buffer,
                **kwargs,
            )

        r = int(lora_b_stacked.size(-1))
        weight_sizes = [int(lora_b_stacked.shape[-2])]
        if buffer is None:
            buf_3d = torch.empty(
                (1, x_2d.size(0), r),
                dtype=torch.float32,
                device=x_2d.device,
            )
        elif buffer.dim() == 2:
            buf_3d = buffer.unsqueeze(0)
        elif buffer.dim() == 3:
            buf_3d = buffer
        else:
            return super().add_lora_logits(
                y,
                x,
                lora_a_stacked,
                lora_b_stacked,
                scale,
                buffer=buffer,
                **kwargs,
            )

        lora_a_tuple = (lora_a_stacked,)
        lora_b_tuple = (lora_b_stacked,)
        if not (
            self._can_use_ppu_shrink(buf_3d, x_2d, lora_a_tuple)
            and self._can_use_ppu_expand(y_2d, buf_3d, lora_b_tuple, weight_sizes, 0)
        ):
            return super().add_lora_logits(
                y,
                x,
                lora_a_stacked,
                lora_b_stacked,
                scale,
                buffer=buffer,
                **kwargs,
            )

        self._dispatch_ppu_shrink(
            x_2d,
            lora_a_tuple,
            [buf_3d[0]],
            scale,
            use_prompt_meta=True,
            add_inputs=False,
        )
        self._dispatch_ppu_expand(
            [buf_3d[0]],
            lora_b_tuple,
            y_2d,
            [0],
            weight_sizes,
            use_prompt_meta=True,
            scale=1.0,
            add_inputs=True,
            cast_acc_before_add=True,
        )
