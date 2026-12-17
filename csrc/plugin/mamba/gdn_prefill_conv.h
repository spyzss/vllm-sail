// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Status codes returned by the C ABI entry point.
typedef enum {
  PPU_GDN_PREFILL_CONV_OK = 0,
  PPU_GDN_PREFILL_CONV_ERR_INVALID_ARG = 1,
  PPU_GDN_PREFILL_CONV_ERR_RUNTIME = 2,
} ppu_gdn_prefill_conv_status_t;

/**
 * Parameters for fused GDN prefill causal conv1d (width=4, SiLU) + post-conv
 * preparation (Q/K/V split, Q/K L2 norm with eps=1e-6, g/beta gating, and
 * conv_states writeback).
 *
 * Tensor layouts:
 *   x             : [num_tokens, (2*H + HV)*128], bf16, stride(1) == 1,
 *                   8-byte aligned base pointer and row byte stride
 *   weight        : [(2*H + HV)*128, 4], bf16, contiguous row-major
 *   conv_states   : [num_lines, (2*H + HV)*128, >=3], bf16, non-overlapping strides
 *   query_start_loc: [num_seqs + 1], int32, contiguous
 *   cache_indices : [num_seqs] or [num_seqs, S], int32, row stride
 *                   stride_cache_indices, distinct active slots in [0, num_lines)
 *   has_init      : [num_seqs], bool or uint8, stride stride_has_init
 *   a, b          : [num_tokens, HV], bf16, row strides stride_a_token /
 *                   stride_b_token, inner stride == 1
 *   A_log         : [HV], fp32, contiguous
 *   dt_bias       : [HV], fp32 (dt_bias_bf16=0) or bf16 (dt_bias_bf16=1),
 *                   contiguous
 *   q, k          : [num_tokens, H, 128], bf16, contiguous
 *   v             : [num_tokens, HV, 128], bf16, contiguous
 *   g, beta       : [num_tokens, HV], fp32, contiguous
 */
typedef struct {
  const void* x;
  const void* w;
  void* state;
  const int32_t* cache_indices;
  int64_t stride_cache_indices;
  const uint8_t* has_init;
  int64_t stride_has_init;
  const int32_t* qsl;
  const void* a;
  const void* b;
  const float* A_log;
  const void* dt_bias;
  int dt_bias_bf16;
  void* q;
  void* k;
  void* v;
  float* g;
  float* beta;
  int32_t num_tokens;
  int32_t num_seqs;
  int64_t num_lines;
  int64_t stride_x_token;
  int64_t stride_state_seq;
  int64_t stride_state_dim;
  int64_t stride_state_token;
  int64_t stride_a_token;
  int64_t stride_b_token;
  int32_t null_block_id;
  int32_t H;
  int32_t HV;
  int output_g_exp;
  float beta_scale;
} ppu_gdn_prefill_conv_params_t;

/**
 * Launch the fused GDN prefill conv1d + post-conv prep HGGC kernel on
 * `device_id` / `stream` (an hggcStream_t passed as opaque void*).
 */
int ppu_gdn_prefill_conv_launch(
    int device_id,
    void* stream,
    const ppu_gdn_prefill_conv_params_t* params);

/**
 * Retrieve the last error message string (thread-local static buffer).
 */
const char* ppu_gdn_prefill_conv_last_error(void);

#ifdef __cplusplus
}
#endif
