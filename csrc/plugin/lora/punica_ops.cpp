// SPDX-License-Identifier: Apache-2.0
// Stable-ABI op bindings for native PPU Multi-LoRA Punica kernels under _ppu_C.

#include "libtorch_stable/torch_utils.h"
#include "punica_ppu.h"

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/headeronly/core/ScalarType.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <utility>
#include <vector>

namespace {

using torch::headeronly::ScalarType;

inline int checked_i32(int64_t v, const char* name) {
  STD_TORCH_CHECK(v >= 0 && v <= std::numeric_limits<int>::max(), name,
                  " exceeds int32 range");
  return static_cast<int>(v);
}

inline bool should_skip_no_lora(const torch::stable::Tensor& no_lora_flag_cpu) {
  STD_TORCH_CHECK(no_lora_flag_cpu.is_cpu() &&
                      no_lora_flag_cpu.scalar_type() == ScalarType::Bool &&
                      no_lora_flag_cpu.numel() == 1,
                  "no_lora_flag_cpu must be a 1-element CPU bool tensor");
  return *no_lora_flag_cpu.const_data_ptr<bool>();
}

inline int to_punica_dtype(ScalarType st) {
  if (st == ScalarType::Half) return PPU_PUNICA_DTYPE_FP16;
  if (st == ScalarType::BFloat16) return PPU_PUNICA_DTYPE_BF16;
  if (st == ScalarType::Float) return PPU_PUNICA_DTYPE_FP32;
  STD_TORCH_CHECK(false, "ppu_punica supports only fp16, bf16, and fp32");
  return -1;
}

inline int index_is_int64(const torch::stable::Tensor& idx) {
  STD_TORCH_CHECK(idx.dim() == 1 && idx.stride(0) == 1,
                  "index tensor must be contiguous 1D");
  if (idx.scalar_type() == ScalarType::Int) return 0;
  if (idx.scalar_type() == ScalarType::Long) return 1;
  STD_TORCH_CHECK(false, "index tensor must be int32 or int64");
  return 0;
}

inline void check_same_ppu_device(const torch::stable::Tensor& ref,
                                  const torch::stable::Tensor& t,
                                  const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.get_device_index() == ref.get_device_index(),
                  name, " must be on the same PPU device");
}

inline void extract_weight_2d_strides(const torch::stable::Tensor& w,
                                      int64_t& lora_stride,
                                      int64_t& row_stride) {
  const int64_t ndim = w.dim();
  STD_TORCH_CHECK(
      ndim == 3 || (ndim == 4 && w.size(1) == 1),
      "LoRA weight must have shape [L, D_out, D_in] or [L, 1, D_out, D_in]");
  STD_TORCH_CHECK(w.stride(ndim - 1) == 1,
                  "LoRA weight inner dimension must be contiguous");
  lora_stride = w.stride(0);
  row_stride = w.stride(ndim - 2);
}

inline void validate_expand_output(const torch::stable::Tensor& y) {
  STD_TORCH_CHECK(y.is_cuda() && y.dim() == 2 && y.stride(1) == 1,
                  "y must be a 2D PPU tensor with contiguous inner dim");
  STD_TORCH_CHECK(y.stride(0) >= 0 && (y.size(0) <= 1 || y.stride(0) >= y.size(1)),
                  "y has zero/negative/overlapping row stride");
}

inline void validate_disjoint_expand_slices(const int* slice_offsets,
                                            const int* slice_sizes,
                                            int num_slices,
                                            int H_out) {
  for (int i = 0; i < num_slices; ++i) {
    const int64_t lo_i = slice_offsets[i];
    const int64_t sz_i = slice_sizes[i];
    STD_TORCH_CHECK(lo_i >= 0 && sz_i > 0 && lo_i + sz_i <= H_out,
                    "expand slice offset/size out of bounds for y");
    const int64_t hi_i = lo_i + sz_i;
    for (int j = 0; j < i; ++j) {
      const int64_t lo_j = slice_offsets[j];
      const int64_t hi_j = lo_j + slice_sizes[j];
      STD_TORCH_CHECK(hi_i <= lo_j || hi_j <= lo_i,
                      "expand slice ranges overlap in output tensor y");
    }
  }
}

// Direct indexed kernels read inputs and routing metadata throughout the
// launch. A write into any of those buffers can race another block or change
// a block-uniform decision before a barrier. Check spans before zeroing, too.
struct ByteSpan {
  uintptr_t begin;
  uintptr_t end;
};

ByteSpan byte_span(const torch::stable::Tensor& t) {
  if (t.numel() == 0) return {0, 0};
  const auto sizes = t.sizes();
  const auto strides = t.strides();
  uintptr_t span = 1;
  for (size_t i = 0; i < sizes.size(); ++i) {
    span += static_cast<uintptr_t>(sizes[i] - 1) * strides[i];
  }
  const auto begin = reinterpret_cast<uintptr_t>(t.const_data_ptr());
  return {begin, begin + span * t.element_size()};
}

void check_read_buffers(
    const ByteSpan* outputs, size_t count,
    const std::vector<torch::stable::Tensor>& weights,
    std::initializer_list<const torch::stable::Tensor*> inputs,
    const std::vector<torch::stable::Tensor>* x_list = nullptr) {
  auto check = [&](const torch::stable::Tensor& input) {
    const auto in = byte_span(input);
    for (size_t i = 0; i < count; ++i) {
      const auto out = outputs[i];
      STD_TORCH_CHECK(in.end <= out.begin || out.end <= in.begin,
                      "Punica input and output storage spans overlap");
    }
  };
  for (auto* input : inputs) check(*input);
  for (const auto& weight : weights) check(weight);
  if (x_list) {
    for (const auto& x : *x_list) check(x);
  }
}

inline void validate_disjoint_shrink_outputs(
    const std::vector<torch::stable::Tensor>& y_list,
    int64_t M,
    int64_t R,
    const std::vector<torch::stable::Tensor>& weights,
    std::initializer_list<const torch::stable::Tensor*> inputs) {
  const size_t n = y_list.size();
  ByteSpan outputs[PPU_PUNICA_MAX_SLICES];
  bool any_enclosing_overlap = false;
  for (size_t s = 0; s < n; ++s) {
    const auto& yi = y_list[s];
    STD_TORCH_CHECK(yi.dim() == 2 && yi.size(0) == M && yi.size(1) == R &&
                        yi.stride(1) == 1,
                    "y_list[s] must be 2D [M, R] with contiguous inner dim");
    STD_TORCH_CHECK(yi.stride(0) >= 0 && (M <= 1 || yi.stride(0) >= R),
                    "y_list[s] has zero/negative/overlapping row stride");
    outputs[s] = byte_span(yi);
    for (size_t prev = 0; prev < s; ++prev) {
      if (outputs[s].begin < outputs[prev].end &&
          outputs[prev].begin < outputs[s].end) {
        any_enclosing_overlap = true;
      }
    }
  }
  check_read_buffers(outputs, n, weights, inputs);
  if (!any_enclosing_overlap || M <= 0 || R <= 0) return;

  // Exact per-row byte-interval sweep: allows disjoint interleaved strided
  // views while rejecting any actual byte overlap across slices or rows.
  std::vector<std::pair<uintptr_t, uintptr_t>> intervals;
  intervals.reserve(n * static_cast<size_t>(M));
  for (size_t s = 0; s < n; ++s) {
    const auto& yi = y_list[s];
    const uintptr_t base = reinterpret_cast<uintptr_t>(yi.const_data_ptr());
    const uint64_t elem_b = static_cast<uint64_t>(yi.element_size());
    const uint64_t row_stride_b = static_cast<uint64_t>(yi.stride(0)) * elem_b;
    const uint64_t row_bytes = static_cast<uint64_t>(R) * elem_b;
    for (int64_t m = 0; m < M; ++m) {
      const uintptr_t lo =
          base + static_cast<uintptr_t>(static_cast<uint64_t>(m) * row_stride_b);
      intervals.emplace_back(lo, lo + static_cast<uintptr_t>(row_bytes));
    }
  }
  std::sort(intervals.begin(), intervals.end());
  for (size_t i = 1; i < intervals.size(); ++i) {
    STD_TORCH_CHECK(intervals[i - 1].second <= intervals[i].first,
                    "y_list contains overlapping or aliased output slices");
  }
}

void ppu_bgmv_shrink_op(
    const torch::stable::Tensor& x,
    std::vector<torch::stable::Tensor> lora_a_list,
    std::vector<torch::stable::Tensor> y_list,
    const torch::stable::Tensor& lora_indices,
    const torch::stable::Tensor& no_lora_flag_cpu,
    double scale,
    bool add_inputs) {
  if (x.size(0) == 0 || should_skip_no_lora(no_lora_flag_cpu)) return;

  const int num_slices = static_cast<int>(lora_a_list.size());
  STD_TORCH_CHECK(num_slices >= 1 && num_slices <= PPU_PUNICA_MAX_SLICES &&
                      y_list.size() == lora_a_list.size(),
                  "invalid slice count for ppu_bgmv_shrink");
  STD_TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1,
                  "x must be a 2D PPU tensor with contiguous inner dim");
  check_same_ppu_device(x, lora_indices, "lora_indices");
  const int idx64 = index_is_int64(lora_indices);
  STD_TORCH_CHECK(lora_indices.size(0) >= x.size(0),
                  "lora_indices length must be >= x.size(0)");

  const int M = checked_i32(x.size(0), "M");
  const int H = checked_i32(x.size(1), "H");
  const int num_loras = checked_i32(lora_a_list[0].size(0), "num_loras");
  const int R = checked_i32(y_list[0].size(1), "R");

  const ScalarType x_st = x.scalar_type();
  const ScalarType y_st = y_list[0].scalar_type();
  const void* w_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t w_lora_strides[PPU_PUNICA_MAX_SLICES];
  int64_t w_row_strides[PPU_PUNICA_MAX_SLICES];
  void* y_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t y_row_strides[PPU_PUNICA_MAX_SLICES];

  for (int s = 0; s < num_slices; ++s) {
    check_same_ppu_device(x, lora_a_list[s], "lora_a_list[s]");
    check_same_ppu_device(x, y_list[s], "y_list[s]");
    STD_TORCH_CHECK(lora_a_list[s].scalar_type() == x_st,
                    "lora_a_list[s] dtype must match x");
    STD_TORCH_CHECK(y_list[s].scalar_type() == y_st,
                    "all y_list tensors must share a dtype");
    STD_TORCH_CHECK(lora_a_list[s].size(0) == num_loras,
                    "all lora_a_list tensors must share num_loras");
    extract_weight_2d_strides(lora_a_list[s], w_lora_strides[s],
                              w_row_strides[s]);
    const int64_t ndim = lora_a_list[s].dim();
    STD_TORCH_CHECK(lora_a_list[s].size(ndim - 2) == R &&
                        lora_a_list[s].size(ndim - 1) == H,
                    "lora_a_list[s] inner shape must match [R, H]");
    w_ptrs[s] = lora_a_list[s].const_data_ptr();
    y_ptrs[s] = y_list[s].mutable_data_ptr();
    y_row_strides[s] = y_list[s].stride(0);
  }

  validate_disjoint_shrink_outputs(y_list, M, R, lora_a_list,
                                   {&x, &lora_indices});

  // When !add_inputs, bgmv_shrink_kernel writes exact zeros for inactive/OOB
  // rows directly in-kernel, eliminating separate zero_() launches.
  const int dev_idx = static_cast<int>(x.get_device_index());
  torch::stable::accelerator::DeviceGuard guard(dev_idx);
  void* stream = reinterpret_cast<void*>(::get_current_cuda_stream(dev_idx));
  const int status = ppu_punica_bgmv_shrink(
      dev_idx, stream, x.const_data_ptr(), x.stride(0), w_ptrs, w_lora_strides,
      w_row_strides, y_ptrs, y_row_strides, lora_indices.const_data_ptr(),
      idx64, num_slices, M, H, R, num_loras, static_cast<float>(scale),
      add_inputs ? 1 : 0, to_punica_dtype(x_st), to_punica_dtype(y_st));
  STD_TORCH_CHECK(status == PPU_PUNICA_OK, ppu_punica_last_error());
}

void ppu_bgmv_expand_slice_op(
    std::vector<torch::stable::Tensor> x_list,
    std::vector<torch::stable::Tensor> lora_b_list,
    torch::stable::Tensor& y,
    const torch::stable::Tensor& lora_indices,
    const torch::stable::Tensor& no_lora_flag_cpu,
    std::vector<int64_t> slice_offsets,
    std::vector<int64_t> slice_sizes,
    double scale,
    bool add_inputs,
    bool cast_acc_before_add) {
  if (y.size(0) == 0 || should_skip_no_lora(no_lora_flag_cpu)) return;

  const int num_slices = static_cast<int>(lora_b_list.size());
  STD_TORCH_CHECK(num_slices >= 1 && num_slices <= PPU_PUNICA_MAX_SLICES &&
                      x_list.size() == lora_b_list.size() &&
                      slice_offsets.size() == lora_b_list.size() &&
                      slice_sizes.size() == lora_b_list.size(),
                  "invalid slice metadata for ppu_bgmv_expand_slice");
  validate_expand_output(y);
  check_same_ppu_device(y, lora_indices, "lora_indices");
  const int idx64 = index_is_int64(lora_indices);
  STD_TORCH_CHECK(lora_indices.size(0) >= y.size(0),
                  "lora_indices length must be >= y.size(0)");

  const void* x_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t x_row_strides[PPU_PUNICA_MAX_SLICES];
  const void* w_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t w_lora_strides[PPU_PUNICA_MAX_SLICES];
  int64_t w_row_strides[PPU_PUNICA_MAX_SLICES];
  int offsets_i32[PPU_PUNICA_MAX_SLICES];
  int sizes_i32[PPU_PUNICA_MAX_SLICES];

  const int M = checked_i32(y.size(0), "M");
  const int H_out = checked_i32(y.size(1), "H_out");
  const int num_loras = checked_i32(lora_b_list[0].size(0), "num_loras");
  const int R = checked_i32(x_list[0].size(1), "R");
  const ScalarType x_st = x_list[0].scalar_type();
  const ScalarType w_st = lora_b_list[0].scalar_type();
  STD_TORCH_CHECK(y.scalar_type() == w_st, "y dtype must match lora_b_list");

  for (int s = 0; s < num_slices; ++s) {
    check_same_ppu_device(y, x_list[s], "x_list[s]");
    check_same_ppu_device(y, lora_b_list[s], "lora_b_list[s]");
    STD_TORCH_CHECK(x_list[s].dim() == 2 && x_list[s].size(0) == M &&
                        x_list[s].size(1) == R && x_list[s].stride(1) == 1 &&
                        x_list[s].scalar_type() == x_st,
                    "x_list[s] must be 2D [M, R] with contiguous inner dim");
    STD_TORCH_CHECK(lora_b_list[s].scalar_type() == w_st &&
                        lora_b_list[s].size(0) == num_loras,
                    "lora_b_list[s] must match dtype and num_loras");
    extract_weight_2d_strides(lora_b_list[s], w_lora_strides[s],
                              w_row_strides[s]);
    const int64_t ndim = lora_b_list[s].dim();
    const int off_i32 = checked_i32(slice_offsets[s], "slice_offset");
    const int sz_i32 = checked_i32(slice_sizes[s], "slice_size");
    STD_TORCH_CHECK(lora_b_list[s].size(ndim - 2) == sz_i32 &&
                        lora_b_list[s].size(ndim - 1) == R,
                    "lora_b_list[s] inner shape must match [slice_size, R]");
    x_ptrs[s] = x_list[s].const_data_ptr();
    x_row_strides[s] = x_list[s].stride(0);
    w_ptrs[s] = lora_b_list[s].const_data_ptr();
    offsets_i32[s] = off_i32;
    sizes_i32[s] = sz_i32;
  }
  validate_disjoint_expand_slices(offsets_i32, sizes_i32, num_slices, H_out);
  const ByteSpan output = byte_span(y);
  check_read_buffers(&output, 1, lora_b_list, {&lora_indices}, &x_list);

  const int dev_idx = static_cast<int>(y.get_device_index());
  torch::stable::accelerator::DeviceGuard guard(dev_idx);
  void* stream = reinterpret_cast<void*>(::get_current_cuda_stream(dev_idx));
  const int status = ppu_punica_bgmv_expand(
      dev_idx, stream, x_ptrs, x_row_strides, w_ptrs, w_lora_strides,
      w_row_strides, y.mutable_data_ptr(), y.stride(0), H_out,
      lora_indices.const_data_ptr(), idx64, num_slices, offsets_i32, sizes_i32,
      M, R, num_loras, static_cast<float>(scale), add_inputs ? 1 : 0,
      cast_acc_before_add ? 1 : 0, to_punica_dtype(x_st),
      to_punica_dtype(w_st));
  STD_TORCH_CHECK(status == PPU_PUNICA_OK, ppu_punica_last_error());
}

void ppu_sgmv_shrink_op(
    const torch::stable::Tensor& x,
    std::vector<torch::stable::Tensor> lora_a_list,
    std::vector<torch::stable::Tensor> y_list,
    const torch::stable::Tensor& seg_indptr,
    const torch::stable::Tensor& seg_lens,
    const torch::stable::Tensor& lora_indices,
    const torch::stable::Tensor& token_indices_sorted,
    const torch::stable::Tensor& no_lora_flag_cpu,
    double scale,
    bool add_inputs) {
  const int64_t M64 = x.size(0);
  if (M64 == 0 || should_skip_no_lora(no_lora_flag_cpu)) return;

  const int num_slices = static_cast<int>(lora_a_list.size());
  STD_TORCH_CHECK(num_slices >= 1 && num_slices <= PPU_PUNICA_MAX_SLICES &&
                      y_list.size() == lora_a_list.size(),
                  "invalid slice count for ppu_sgmv_shrink");
  STD_TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1,
                  "x must be a 2D PPU tensor with contiguous inner dim");
  check_same_ppu_device(x, seg_indptr, "seg_indptr");
  check_same_ppu_device(x, seg_lens, "seg_lens");
  check_same_ppu_device(x, lora_indices, "lora_indices");
  check_same_ppu_device(x, token_indices_sorted, "token_indices_sorted");

  const int idx64 = index_is_int64(lora_indices);
  STD_TORCH_CHECK(index_is_int64(seg_indptr) == idx64 &&
                      index_is_int64(seg_lens) == idx64,
                  "seg_indptr, seg_lens, and lora_indices must share index dtype");
  const int sorted64 = index_is_int64(token_indices_sorted);

  const int M = checked_i32(M64, "M");
  const int H = checked_i32(x.size(1), "H");
  const int num_segs = checked_i32(lora_indices.size(0), "num_segs");
  const int num_loras = checked_i32(lora_a_list[0].size(0), "num_loras");
  const int R = checked_i32(y_list[0].size(1), "R");
  STD_TORCH_CHECK(seg_indptr.size(0) >= num_segs &&
                      seg_lens.size(0) >= num_segs &&
                      token_indices_sorted.size(0) >= M64,
                  "segment metadata shapes are inconsistent");

  const ScalarType x_st = x.scalar_type();
  const ScalarType y_st = y_list[0].scalar_type();
  const void* w_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t w_lora_strides[PPU_PUNICA_MAX_SLICES];
  int64_t w_row_strides[PPU_PUNICA_MAX_SLICES];
  void* y_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t y_row_strides[PPU_PUNICA_MAX_SLICES];

  for (int s = 0; s < num_slices; ++s) {
    check_same_ppu_device(x, lora_a_list[s], "lora_a_list[s]");
    check_same_ppu_device(x, y_list[s], "y_list[s]");
    STD_TORCH_CHECK(lora_a_list[s].scalar_type() == x_st &&
                        lora_a_list[s].size(0) == num_loras,
                    "lora_a_list[s] must match x dtype and num_loras");
    STD_TORCH_CHECK(y_list[s].scalar_type() == y_st,
                    "all y_list tensors must share a dtype");
    extract_weight_2d_strides(lora_a_list[s], w_lora_strides[s],
                              w_row_strides[s]);
    const int64_t ndim = lora_a_list[s].dim();
    STD_TORCH_CHECK(lora_a_list[s].size(ndim - 2) == R &&
                        lora_a_list[s].size(ndim - 1) == H,
                    "lora_a_list[s] inner shape must match [R, H]");
    w_ptrs[s] = lora_a_list[s].const_data_ptr();
    y_ptrs[s] = y_list[s].mutable_data_ptr();
    y_row_strides[s] = y_list[s].stride(0);
  }

  validate_disjoint_shrink_outputs(
      y_list, M, R, lora_a_list,
      {&x, &seg_indptr, &seg_lens, &lora_indices, &token_indices_sorted});
  STD_TORCH_CHECK(x_st == ScalarType::Half || x_st == ScalarType::BFloat16,
                  "SGMV shrink input must be fp16 or bf16");
  STD_TORCH_CHECK(H > 0 && num_loras > 0, "invalid SGMV shrink dimensions");

  const int dev_idx = static_cast<int>(x.get_device_index());
  torch::stable::accelerator::DeviceGuard guard(dev_idx);
  void* stream = reinterpret_cast<void*>(::get_current_cuda_stream(dev_idx));
  const int y_dt = to_punica_dtype(y_st);

  if (!add_inputs) {
    const int zstatus = ppu_punica_zero_slices(
        dev_idx, stream, y_ptrs, y_row_strides, num_slices, M, R, y_dt);
    STD_TORCH_CHECK(zstatus == PPU_PUNICA_OK, ppu_punica_last_error());
  }

  // Direct zero-copy indexed SGMV shrink (no x_sorted/y_sorted scratch or gather/scatter).
  const int status = ppu_punica_sgmv_shrink_indexed(
      dev_idx, stream, x.const_data_ptr(), x.stride(0), w_ptrs, w_lora_strides,
      w_row_strides, y_ptrs, y_row_strides, seg_indptr.const_data_ptr(),
      seg_lens.const_data_ptr(), lora_indices.const_data_ptr(), idx64, num_segs,
      num_slices, M, H, R, num_loras, static_cast<float>(scale),
      add_inputs ? 1 : 0, to_punica_dtype(x_st), y_dt,
      token_indices_sorted.const_data_ptr(), sorted64);
  STD_TORCH_CHECK(status == PPU_PUNICA_OK, ppu_punica_last_error());
}

void ppu_sgmv_expand_slice_op(
    std::vector<torch::stable::Tensor> x_list,
    std::vector<torch::stable::Tensor> lora_b_list,
    torch::stable::Tensor& y,
    const torch::stable::Tensor& seg_indptr,
    const torch::stable::Tensor& seg_lens,
    const torch::stable::Tensor& lora_indices,
    const torch::stable::Tensor& token_indices_sorted,
    const torch::stable::Tensor& no_lora_flag_cpu,
    std::vector<int64_t> slice_offsets,
    std::vector<int64_t> slice_sizes,
    double scale,
    bool add_inputs,
    bool cast_acc_before_add) {
  const int64_t M64 = y.size(0);
  if (M64 == 0 || should_skip_no_lora(no_lora_flag_cpu)) return;

  const int num_slices = static_cast<int>(lora_b_list.size());
  STD_TORCH_CHECK(num_slices >= 1 && num_slices <= PPU_PUNICA_MAX_SLICES &&
                      x_list.size() == lora_b_list.size() &&
                      slice_offsets.size() == lora_b_list.size() &&
                      slice_sizes.size() == lora_b_list.size(),
                  "invalid slice metadata for ppu_sgmv_expand_slice");
  validate_expand_output(y);
  check_same_ppu_device(y, seg_indptr, "seg_indptr");
  check_same_ppu_device(y, seg_lens, "seg_lens");
  check_same_ppu_device(y, lora_indices, "lora_indices");
  check_same_ppu_device(y, token_indices_sorted, "token_indices_sorted");

  const int idx64 = index_is_int64(lora_indices);
  STD_TORCH_CHECK(index_is_int64(seg_indptr) == idx64 &&
                      index_is_int64(seg_lens) == idx64,
                  "seg_indptr, seg_lens, and lora_indices must share index dtype");
  const int sorted64 = index_is_int64(token_indices_sorted);

  const int M = checked_i32(M64, "M");
  const int H_out = checked_i32(y.size(1), "H_out");
  const int num_segs = checked_i32(lora_indices.size(0), "num_segs");
  const int R = checked_i32(x_list[0].size(1), "R");
  const int num_loras = checked_i32(lora_b_list[0].size(0), "num_loras");
  const ScalarType x_st = x_list[0].scalar_type();
  const ScalarType w_st = lora_b_list[0].scalar_type();
  STD_TORCH_CHECK(y.scalar_type() == w_st, "y dtype must match lora_b_list");
  STD_TORCH_CHECK(seg_indptr.size(0) >= num_segs &&
                      seg_lens.size(0) >= num_segs &&
                      token_indices_sorted.size(0) >= M64,
                  "segment metadata shapes are inconsistent");

  const void* x_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t x_row_strides[PPU_PUNICA_MAX_SLICES];
  const void* w_ptrs[PPU_PUNICA_MAX_SLICES];
  int64_t w_lora_strides[PPU_PUNICA_MAX_SLICES];
  int64_t w_row_strides[PPU_PUNICA_MAX_SLICES];
  int offsets_i32[PPU_PUNICA_MAX_SLICES];
  int sizes_i32[PPU_PUNICA_MAX_SLICES];

  for (int s = 0; s < num_slices; ++s) {
    check_same_ppu_device(y, x_list[s], "x_list[s]");
    check_same_ppu_device(y, lora_b_list[s], "lora_b_list[s]");
    STD_TORCH_CHECK(x_list[s].dim() == 2 && x_list[s].size(0) == M &&
                        x_list[s].size(1) == R && x_list[s].stride(1) == 1 &&
                        x_list[s].scalar_type() == x_st,
                    "x_list[s] must be 2D [M, R] with contiguous inner dim");
    STD_TORCH_CHECK(lora_b_list[s].scalar_type() == w_st &&
                        lora_b_list[s].size(0) == num_loras,
                    "lora_b_list[s] must match dtype and num_loras");
    extract_weight_2d_strides(lora_b_list[s], w_lora_strides[s],
                              w_row_strides[s]);
    const int64_t ndim = lora_b_list[s].dim();
    const int off_i32 = checked_i32(slice_offsets[s], "slice_offset");
    const int sz_i32 = checked_i32(slice_sizes[s], "slice_size");
    STD_TORCH_CHECK(lora_b_list[s].size(ndim - 2) == sz_i32 &&
                        lora_b_list[s].size(ndim - 1) == R,
                    "lora_b_list[s] inner shape must match [slice_size, R]");
    x_ptrs[s] = x_list[s].const_data_ptr();
    x_row_strides[s] = x_list[s].stride(0);
    w_ptrs[s] = lora_b_list[s].const_data_ptr();
    offsets_i32[s] = off_i32;
    sizes_i32[s] = sz_i32;
  }
  validate_disjoint_expand_slices(offsets_i32, sizes_i32, num_slices, H_out);
  const ByteSpan output = byte_span(y);
  check_read_buffers(
      &output, 1, lora_b_list,
      {&seg_indptr, &seg_lens, &lora_indices, &token_indices_sorted}, &x_list);

  // Direct zero-copy indexed SGMV expand (supports FP32 x with fused register
  // rounding into Tensor Core smA; zero scratch allocations or gather/scatter).
  const int dev_idx = static_cast<int>(y.get_device_index());
  torch::stable::accelerator::DeviceGuard guard(dev_idx);
  void* stream = reinterpret_cast<void*>(::get_current_cuda_stream(dev_idx));
  const int status = ppu_punica_sgmv_expand_indexed(
      dev_idx, stream, x_ptrs, x_row_strides, w_ptrs, w_lora_strides,
      w_row_strides, y.mutable_data_ptr(), y.stride(0), H_out,
      seg_indptr.const_data_ptr(), seg_lens.const_data_ptr(),
      lora_indices.const_data_ptr(), idx64, num_segs, num_slices, offsets_i32,
      sizes_i32, M, R, num_loras, static_cast<float>(scale), add_inputs ? 1 : 0,
      cast_acc_before_add ? 1 : 0, to_punica_dtype(x_st), to_punica_dtype(w_st),
      token_indices_sorted.const_data_ptr(), sorted64);
  STD_TORCH_CHECK(status == PPU_PUNICA_OK, ppu_punica_last_error());
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_ppu_C, m) {
  m.def(
      "ppu_bgmv_shrink(Tensor x, Tensor[] lora_a_list, Tensor(a!)[] y_list, "
      "Tensor lora_indices, Tensor no_lora_flag_cpu, float scale, "
      "bool add_inputs) -> ()");
  m.def(
      "ppu_bgmv_expand_slice(Tensor[] x_list, Tensor[] lora_b_list, "
      "Tensor(a!) y, Tensor lora_indices, Tensor no_lora_flag_cpu, "
      "int[] slice_offsets, int[] slice_sizes, float scale, "
      "bool add_inputs, bool cast_acc_before_add) -> ()");
  m.def(
      "ppu_sgmv_shrink(Tensor x, Tensor[] lora_a_list, Tensor(a!)[] y_list, "
      "Tensor seg_indptr, Tensor seg_lens, Tensor lora_indices, "
      "Tensor token_indices_sorted, Tensor no_lora_flag_cpu, float scale, "
      "bool add_inputs) -> ()");
  m.def(
      "ppu_sgmv_expand_slice(Tensor[] x_list, Tensor[] lora_b_list, "
      "Tensor(a!) y, Tensor seg_indptr, Tensor seg_lens, Tensor lora_indices, "
      "Tensor token_indices_sorted, Tensor no_lora_flag_cpu, "
      "int[] slice_offsets, int[] slice_sizes, float scale, "
      "bool add_inputs, bool cast_acc_before_add) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_ppu_C, CUDA, m) {
  m.impl("ppu_bgmv_shrink", TORCH_BOX(&ppu_bgmv_shrink_op));
  m.impl("ppu_bgmv_expand_slice", TORCH_BOX(&ppu_bgmv_expand_slice_op));
  m.impl("ppu_sgmv_shrink", TORCH_BOX(&ppu_sgmv_shrink_op));
  m.impl("ppu_sgmv_expand_slice", TORCH_BOX(&ppu_sgmv_expand_slice_op));
}
