// SPDX-License-Identifier: Apache-2.0
// Stable-ABI op bindings for native PPU GDN prefill conv1d + post-conv prep
// under _ppu_C.

#include "gdn_prefill_conv.h"
#include "libtorch_stable/torch_utils.h"

#include <torch/csrc/stable/library.h>
#include <torch/headeronly/core/ScalarType.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace {

using torch::headeronly::ScalarType;

inline int32_t checked_i32(int64_t v, const char* name) {
  STD_TORCH_CHECK(v >= 0 && v <= std::numeric_limits<int32_t>::max(), name,
                  " exceeds int32 range");
  return static_cast<int32_t>(v);
}

inline void check_same_ppu_device(const torch::stable::Tensor& ref,
                                  const torch::stable::Tensor& t,
                                  const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.get_device_index() == ref.get_device_index(),
                  name, " must be on the same PPU device");
}

inline void check_contiguous_3d_bf16(const torch::stable::Tensor& t,
                                     int64_t s0, int64_t s1, int64_t s2,
                                     const char* name) {
  STD_TORCH_CHECK(t.dim() == 3 && t.size(0) == s0 && t.size(1) == s1 &&
                      t.size(2) == s2,
                  name, " has invalid 3D shape");
  STD_TORCH_CHECK(t.scalar_type() == ScalarType::BFloat16, name,
                  " must be bfloat16");
  STD_TORCH_CHECK(t.stride(2) == 1 && (s1 <= 1 || t.stride(1) == s2) &&
                      (s0 <= 1 || t.stride(0) == s1 * s2),
                  name, " must be contiguous");
  if (s0 > 0 && s1 > 0 && s2 > 0) {
    STD_TORCH_CHECK((reinterpret_cast<uintptr_t>(t.const_data_ptr()) & 7u) == 0,
                    name, " must be 8-byte aligned");
  }
}

inline void check_contiguous_2d_f32(const torch::stable::Tensor& t,
                                    int64_t s0, int64_t s1, const char* name) {
  STD_TORCH_CHECK(t.dim() == 2 && t.size(0) == s0 && t.size(1) == s1, name,
                  " has invalid 2D shape");
  STD_TORCH_CHECK(t.scalar_type() == ScalarType::Float, name,
                  " must be float32");
  STD_TORCH_CHECK((s1 <= 1 || t.stride(1) == 1) &&
                      (s0 <= 1 || t.stride(0) == s1),
                  name, " must be contiguous");
}

void gdn_prefill_conv_op(
    const torch::stable::Tensor& x, const torch::stable::Tensor& weight,
    torch::stable::Tensor& conv_states,
    const torch::stable::Tensor& query_start_loc,
    const torch::stable::Tensor& cache_indices,
    const torch::stable::Tensor& has_initial_state,
    const torch::stable::Tensor& a, const torch::stable::Tensor& b,
    const torch::stable::Tensor& A_log, const torch::stable::Tensor& dt_bias,
    torch::stable::Tensor& q, torch::stable::Tensor& k,
    torch::stable::Tensor& v, torch::stable::Tensor& g,
    torch::stable::Tensor& beta, int64_t num_k_heads, int64_t head_dim,
    bool output_g_exp, double beta_scale, int64_t null_block_id) {
  STD_TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.stride(1) == 1,
                  "x must be a 2D PPU tensor with contiguous inner dim");
  STD_TORCH_CHECK(x.scalar_type() == ScalarType::BFloat16,
                  "x must be bfloat16");
  STD_TORCH_CHECK(head_dim == 128 && x.size(1) % 128 == 0,
                  "gdn_prefill_conv requires head_dim == 128");

  check_same_ppu_device(x, weight, "weight");
  check_same_ppu_device(x, conv_states, "conv_states");
  check_same_ppu_device(x, query_start_loc, "query_start_loc");
  check_same_ppu_device(x, cache_indices, "cache_indices");
  check_same_ppu_device(x, has_initial_state, "has_initial_state");
  check_same_ppu_device(x, a, "a");
  check_same_ppu_device(x, b, "b");
  check_same_ppu_device(x, A_log, "A_log");
  check_same_ppu_device(x, dt_bias, "dt_bias");
  check_same_ppu_device(x, q, "q");
  check_same_ppu_device(x, k, "k");
  check_same_ppu_device(x, v, "v");
  check_same_ppu_device(x, g, "g");
  check_same_ppu_device(x, beta, "beta");

  const int64_t num_tokens64 = x.size(0);
  const int64_t dim64 = x.size(1);
  const int64_t H64 = num_k_heads;
  STD_TORCH_CHECK(A_log.dim() == 1 &&
                      (A_log.size(0) <= 1 || A_log.stride(0) == 1) &&
                      A_log.scalar_type() == ScalarType::Float,
                  "A_log must be contiguous 1D float32");
  const int64_t HV64 = A_log.size(0);
  checked_i32(dim64, "dim");
  STD_TORCH_CHECK(H64 > 0 && HV64 > 0 && H64 <= dim64 / 128 &&
                      HV64 == dim64 / 128 - 2 * H64,
                  "num_k_heads and num_v_heads must be positive and ",
                  "x.size(1) must equal (2 * num_k_heads + HV) * 128");

  STD_TORCH_CHECK(weight.dim() == 2 && weight.size(0) == dim64 &&
                      weight.size(1) == 4 && weight.stride(0) == 4 &&
                      weight.stride(1) == 1 &&
                      weight.scalar_type() == ScalarType::BFloat16,
                  "weight must be contiguous [dim, 4] bfloat16");
  STD_TORCH_CHECK(conv_states.dim() == 3 && conv_states.size(1) == dim64 &&
                      conv_states.size(2) >= 3 &&
                      conv_states.scalar_type() == ScalarType::BFloat16,
                  "conv_states must be [lines, dim, >=3] bfloat16");
  // Accept both DS and transposed SD views, including padded cache lines.
  int axes[] = {0, 1, 2};
  std::sort(axes, axes + 3, [&](int i, int j) {
    return conv_states.stride(i) < conv_states.stride(j);
  });
  int64_t span = 1;
  for (int axis : axes) {
    if (conv_states.size(axis) <= 1) continue;
    STD_TORCH_CHECK(conv_states.stride(axis) >= span,
                    "conv_states must have non-overlapping strides");
    span += (conv_states.size(axis) - 1) * conv_states.stride(axis);
  }
  STD_TORCH_CHECK(query_start_loc.dim() == 1 && query_start_loc.size(0) >= 1 &&
                      (query_start_loc.size(0) <= 1 ||
                       query_start_loc.stride(0) == 1) &&
                      query_start_loc.scalar_type() == ScalarType::Int,
                  "query_start_loc must be contiguous 1D int32");
  const int64_t num_seqs64 = query_start_loc.size(0) - 1;
  STD_TORCH_CHECK((cache_indices.dim() == 1 ||
                   (cache_indices.dim() == 2 && cache_indices.size(1) > 0)) &&
                      cache_indices.size(0) >= num_seqs64 &&
                      cache_indices.scalar_type() == ScalarType::Int,
                  "cache_indices must be int32 [seqs] or [seqs, S] with S > 0");
  STD_TORCH_CHECK(has_initial_state.dim() == 1 &&
                      has_initial_state.size(0) >= num_seqs64 &&
                      (has_initial_state.scalar_type() == ScalarType::Bool ||
                       has_initial_state.scalar_type() == ScalarType::Byte),
                  "has_initial_state must be 1D bool or uint8 with size(0) >= num_seqs");
  STD_TORCH_CHECK(a.dim() == 2 && a.size(0) == num_tokens64 &&
                      a.size(1) == HV64 && (HV64 <= 1 || a.stride(1) == 1) &&
                      a.scalar_type() == ScalarType::BFloat16,
                  "a must be [tokens, HV] bfloat16 with contiguous inner dim");
  STD_TORCH_CHECK(b.dim() == 2 && b.size(0) == num_tokens64 &&
                      b.size(1) == HV64 && (HV64 <= 1 || b.stride(1) == 1) &&
                      b.scalar_type() == ScalarType::BFloat16,
                  "b must be [tokens, HV] bfloat16 with contiguous inner dim");
  STD_TORCH_CHECK(dt_bias.dim() == 1 && dt_bias.size(0) == HV64 &&
                      (HV64 <= 1 || dt_bias.stride(0) == 1) &&
                      (dt_bias.scalar_type() == ScalarType::BFloat16 ||
                       dt_bias.scalar_type() == ScalarType::Float),
                  "dt_bias must be contiguous 1D [HV] bf16 or fp32");

  check_contiguous_3d_bf16(q, num_tokens64, H64, 128, "q");
  check_contiguous_3d_bf16(k, num_tokens64, H64, 128, "k");
  check_contiguous_3d_bf16(v, num_tokens64, HV64, 128, "v");
  check_contiguous_2d_f32(g, num_tokens64, HV64, "g");
  check_contiguous_2d_f32(beta, num_tokens64, HV64, "beta");

  if (num_tokens64 == 0 || num_seqs64 == 0) {
    return;
  }

  STD_TORCH_CHECK(conv_states.size(0) > 0, "conv_states has no cache lines");
  STD_TORCH_CHECK((reinterpret_cast<uintptr_t>(x.const_data_ptr()) & 7u) == 0,
                  "x data pointer must be 8-byte aligned");
  STD_TORCH_CHECK(x.stride(0) % 4 == 0,
                  "x row byte stride must be a multiple of 8");
  STD_TORCH_CHECK(null_block_id >= std::numeric_limits<int32_t>::min() &&
                      null_block_id <= std::numeric_limits<int32_t>::max(),
                  "null_block_id exceeds int32 range");

  ppu_gdn_prefill_conv_params_t params{};
  params.x = x.const_data_ptr();
  params.w = weight.const_data_ptr();
  params.state = conv_states.mutable_data_ptr();
  params.cache_indices =
      static_cast<const int32_t*>(cache_indices.const_data_ptr());
  params.stride_cache_indices = cache_indices.stride(0);
  params.has_init =
      static_cast<const uint8_t*>(has_initial_state.const_data_ptr());
  params.stride_has_init = has_initial_state.stride(0);
  params.qsl = static_cast<const int32_t*>(query_start_loc.const_data_ptr());
  params.a = a.const_data_ptr();
  params.b = b.const_data_ptr();
  params.A_log = static_cast<const float*>(A_log.const_data_ptr());
  params.dt_bias = dt_bias.const_data_ptr();
  params.dt_bias_bf16 =
      dt_bias.scalar_type() == ScalarType::BFloat16 ? 1 : 0;
  params.q = q.mutable_data_ptr();
  params.k = k.mutable_data_ptr();
  params.v = v.mutable_data_ptr();
  params.g = static_cast<float*>(g.mutable_data_ptr());
  params.beta = static_cast<float*>(beta.mutable_data_ptr());
  params.num_tokens = checked_i32(num_tokens64, "num_tokens");
  params.num_seqs = checked_i32(num_seqs64, "num_seqs");
  params.num_lines = conv_states.size(0);
  params.stride_x_token = num_tokens64 > 1 ? x.stride(0) : dim64;
  params.stride_state_seq = conv_states.stride(0);
  params.stride_state_dim = conv_states.stride(1);
  params.stride_state_token = conv_states.stride(2);
  params.stride_a_token = a.stride(0);
  params.stride_b_token = b.stride(0);
  params.null_block_id = static_cast<int32_t>(null_block_id);
  params.H = checked_i32(H64, "num_k_heads");
  params.HV = checked_i32(HV64, "HV");
  params.output_g_exp = output_g_exp ? 1 : 0;
  params.beta_scale = static_cast<float>(beta_scale);

  const int dev_idx = static_cast<int>(x.get_device_index());
  const torch::stable::accelerator::DeviceGuard guard(dev_idx);
  void* stream = reinterpret_cast<void*>(::get_current_cuda_stream(dev_idx));
  const int status = ppu_gdn_prefill_conv_launch(dev_idx, stream, &params);
  STD_TORCH_CHECK(status == PPU_GDN_PREFILL_CONV_OK,
                  ppu_gdn_prefill_conv_last_error());
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_ppu_C, m) {
  m.def(
      "gdn_prefill_conv(Tensor x, Tensor weight, Tensor! conv_states, "
      "Tensor query_start_loc, Tensor cache_indices, "
      "Tensor has_initial_state, Tensor a, Tensor b, Tensor A_log, "
      "Tensor dt_bias, Tensor! q, Tensor! k, Tensor! v, Tensor! g, "
      "Tensor! beta, int num_k_heads, int head_dim, bool output_g_exp, "
      "float beta_scale, int null_block_id) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_ppu_C, CUDA, m) {
  m.impl("gdn_prefill_conv", TORCH_BOX(&gdn_prefill_conv_op));
}
