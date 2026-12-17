// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Tensor element data types supported by ppu_punica.
typedef enum {
  PPU_PUNICA_DTYPE_FP16 = 0,
  PPU_PUNICA_DTYPE_BF16 = 1,
  PPU_PUNICA_DTYPE_FP32 = 2,
} ppu_punica_dtype_t;

// Status codes returned by C ABI entry points.
typedef enum {
  PPU_PUNICA_OK = 0,
  PPU_PUNICA_ERR_INVALID_ARG = 1,
  PPU_PUNICA_ERR_RUNTIME = 2,
  PPU_PUNICA_ERR_UNSUPPORTED = 3,
} ppu_punica_status_t;

#define PPU_PUNICA_MAX_SLICES 3

// Output rows and slices must be disjoint from each other and from all read
// buffers. Shrink and zeroing are no-ops for M == 0 or R == 0. For SGMV,
// active segments must be disjoint and each valid destination row must occur
// at most once in the active part of the sorted permutation. Invalid row IDs
// are ignored. Expand preserves inactive rows regardless of add_inputs.

/**
 * Fused single-launch zeroing of 1..3 2D shrink output slices y_ptrs[s] ([M, R]).
 * Avoids launching 1..3 separate zero_() kernels before SGMV shrink when
 * add_inputs == 0 (ensuring base-only / uncovered rows are exact zeros).
 */
int ppu_punica_zero_slices(
    int device_id,
    void* stream,
    void* const* y_ptrs,
    const int64_t* y_row_strides,
    int num_slices,
    int M,
    int R,
    int y_dtype);

/**
 * Decode multi-LoRA shrink (fused 1..3 slices in a single launch):
 *   For each slice s in [0, num_slices), token t in [0, M), rank r in [0, R):
 *     l = lora_indices[t]
 *     if l == -1 (or out of [0, num_loras)):
 *       if add_inputs: leave y_s[t, r] untouched.
 *       else:          write exact zero to y_s[t, r] (eliminates separate zero_() launch).
 *     else:
 *       acc = scale * sum_{k=0}^{H-1} x[t, k] * A_s[l, r, k]   (in FP32)
 *       if add_inputs: acc += y_s[t, r]                         (in FP32 before rounding)
 *       y_s[t, r] = cast<y_dtype>(acc)
 *
 * Layouts:
 *   x            : [M, H] (row stride x_stride_m), dtype in {FP16, BF16}
 *   w_ptrs[s]    : [num_loras, R, H] (lora stride w_lora_strides[s], row stride w_row_strides[s]),
 *                  dtype matching x_dtype
 *   y_ptrs[s]    : [M, R] (row stride y_row_strides[s]), dtype in {FP16, BF16, FP32}
 *   lora_indices : [M], int32 (idx_is_int64=0) or int64 (idx_is_int64=1)
 */
int ppu_punica_bgmv_shrink(
    int device_id,
    void* stream,
    const void* x,
    int64_t x_stride_m,
    const void* const* w_ptrs,
    const int64_t* w_lora_strides,
    const int64_t* w_row_strides,
    void* const* y_ptrs,
    const int64_t* y_row_strides,
    const void* lora_indices,
    int idx_is_int64,
    int num_slices,
    int M,
    int H,
    int R,
    int num_loras,
    float scale,
    int add_inputs,
    int x_dtype,
    int y_dtype);

/**
 * Decode multi-LoRA expand / expand_slice (fused 1..3 slices with per-slice offsets & widths):
 *   For each slice s in [0, num_slices), token t in [0, M), col n in [0, slice_sizes[s]):
 *     l = lora_indices[t]
 *     if l == -1 (or out of [0, num_loras)): leave y[t, ...] untouched.
 *     else:
 *       x_eff = round_to<w_dtype>(x_s[t, r])
 *       acc = scale * sum_{r=0}^{R-1} x_eff * B_s[l, n, r]      (in FP32)
 *       if cast_acc_before_add: acc = round_to<w_dtype>(acc)
 *       if add_inputs: acc += y[t, slice_offsets[s] + n]         (in FP32 before rounding)
 *       y[t, slice_offsets[s] + n] = cast<w_dtype>(acc)
 *
 * When x_dtype == FP32, each input element is rounded to w_dtype (BF16/FP16) on
 * the fly in registers before the IEEE-FP32 FMA inner product, matching upstream
 * Triton LoRA expand (CAST_TYPE=True) with zero temporary tensor allocation or
 * extra cast kernel launch.
 *
 * Layouts:
 *   x_ptrs[s]      : [M, R] (row stride x_row_strides[s]), dtype in {FP16, BF16, FP32}
 *   w_ptrs[s]      : [num_loras, slice_sizes[s], R] (lora/row strides per slice), dtype in {FP16, BF16}
 *   y              : [M, H_out] (row stride y_stride_m), dtype matching w_dtype
 *   slice_offsets  : [num_slices], starting output column for each slice
 *   slice_sizes    : [num_slices], output width H_s for each slice (supports asymmetric GQA)
 */
int ppu_punica_bgmv_expand(
    int device_id,
    void* stream,
    const void* const* x_ptrs,
    const int64_t* x_row_strides,
    const void* const* w_ptrs,
    const int64_t* w_lora_strides,
    const int64_t* w_row_strides,
    void* y,
    int64_t y_stride_m,
    int H_out,
    const void* lora_indices,
    int idx_is_int64,
    int num_slices,
    const int* slice_offsets,
    const int* slice_sizes,
    int M,
    int R,
    int num_loras,
    float scale,
    int add_inputs,
    int cast_acc_before_add,
    int x_dtype,
    int w_dtype);

/**
 * Prefill segmented multi-LoRA shrink (pre-sorted rows, Tensor Core mma.sync.m16n8k16):
 *   For each segment g in [0, num_segs):
 *     seg_start = seg_indptr[g]
 *     seg_len   = (seg_lens != NULL) ? seg_lens[g] : (seg_indptr[g + 1] - seg_indptr[g])
 *     l         = lora_indices[g]
 *     if seg_len <= 0 or l == -1 (or out of [0, num_loras)): skip segment (leave y untouched)
 *     else for each slice s in [0, num_slices), t in [seg_start, seg_start + seg_len), r in [0, R):
 *       y_s[t, r] = (add_inputs ? y_s[t, r] : 0) + scale * (x[t, :] . A_s[l, r, :])  (FP32 epilogue)
 *
 * seg_indptr: [num_segs + 1] when seg_lens == NULL, or [num_segs] start offsets when seg_lens != NULL.
 */
int ppu_punica_sgmv_shrink(
    int device_id,
    void* stream,
    const void* x,
    int64_t x_stride_m,
    const void* const* w_ptrs,
    const int64_t* w_lora_strides,
    const int64_t* w_row_strides,
    void* const* y_ptrs,
    const int64_t* y_row_strides,
    const void* seg_indptr,
    const void* seg_lens,
    const void* lora_indices,
    int idx_is_int64,
    int num_segs,
    int num_slices,
    int M_total,
    int H,
    int R,
    int num_loras,
    float scale,
    int add_inputs,
    int x_dtype,
    int y_dtype);

/**
 * Zero-copy indexed prefill segmented multi-LoRA shrink:
 *   Reads x[orig_row, :] and writes y_s[orig_row, :] directly using
 *   orig_row = token_indices_sorted[seg_start + off] (when token_indices_sorted != NULL),
 *   eliminating all x_sorted / y_sorted scratch allocations and gather/scatter passes.
 *   Skipped rows remain untouched here. For overwrite semantics the torch
 *   binding first calls ppu_punica_zero_slices on the same stream.
 */
int ppu_punica_sgmv_shrink_indexed(
    int device_id,
    void* stream,
    const void* x,
    int64_t x_stride_m,
    const void* const* w_ptrs,
    const int64_t* w_lora_strides,
    const int64_t* w_row_strides,
    void* const* y_ptrs,
    const int64_t* y_row_strides,
    const void* seg_indptr,
    const void* seg_lens,
    const void* lora_indices,
    int idx_is_int64,
    int num_segs,
    int num_slices,
    int M_total,
    int H,
    int R,
    int num_loras,
    float scale,
    int add_inputs,
    int x_dtype,
    int y_dtype,
    const void* token_indices_sorted,
    int sorted_idx_is_int64);

/**
 * Prefill segmented multi-LoRA expand / expand_slice (pre-sorted rows, Tensor Core mma.sync.m16n8k16):
 *   As in BGMV expand, x is converted to w_dtype before the dot product.
 *   The FP32 path implements upstream Triton CAST_TYPE=True without a temporary.
 */
int ppu_punica_sgmv_expand(
    int device_id,
    void* stream,
    const void* const* x_ptrs,
    const int64_t* x_row_strides,
    const void* const* w_ptrs,
    const int64_t* w_lora_strides,
    const int64_t* w_row_strides,
    void* y,
    int64_t y_stride_m,
    int H_out,
    const void* seg_indptr,
    const void* seg_lens,
    const void* lora_indices,
    int idx_is_int64,
    int num_segs,
    int num_slices,
    const int* slice_offsets,
    const int* slice_sizes,
    int M_total,
    int R,
    int num_loras,
    float scale,
    int add_inputs,
    int cast_acc_before_add,
    int x_dtype,
    int w_dtype);

/**
 * Zero-copy indexed prefill segmented multi-LoRA expand / expand_slice:
 *   Reads x_s[orig_row, :] (including FP32 with fused on-the-fly rounding to w_dtype)
 *   and updates y[orig_row, slice_offsets[s] + n] directly using
 *   orig_row = token_indices_sorted[seg_start + off], eliminating all x_sorted / y_sorted
 *   scratch allocations, cast kernels, and gather/scatter passes.
 */
int ppu_punica_sgmv_expand_indexed(
    int device_id,
    void* stream,
    const void* const* x_ptrs,
    const int64_t* x_row_strides,
    const void* const* w_ptrs,
    const int64_t* w_lora_strides,
    const int64_t* w_row_strides,
    void* y,
    int64_t y_stride_m,
    int H_out,
    const void* seg_indptr,
    const void* seg_lens,
    const void* lora_indices,
    int idx_is_int64,
    int num_segs,
    int num_slices,
    const int* slice_offsets,
    const int* slice_sizes,
    int M_total,
    int R,
    int num_loras,
    float scale,
    int add_inputs,
    int cast_acc_before_add,
    int x_dtype,
    int w_dtype,
    const void* token_indices_sorted,
    int sorted_idx_is_int64);

/**
 * Retrieve last error message string (thread-local static buffer).
 */
const char* ppu_punica_last_error(void);

#ifdef __cplusplus
}
#endif
