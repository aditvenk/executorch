/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <mlx/mlx.h>

#include <cmath>
#include <cstdint>
#include <limits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace muse_glimmer {

// Greedy token of each row of `logits` ([..., vocab]) as uint32, with the CPU
// sampler's argmax: the first maximum; a NaN is never chosen, except that a NaN
// first element chooses index 0.
inline ::mlx::core::array greedy_tokens(
    const ::mlx::core::array& logits,
    const ::mlx::core::Stream& s) {
  namespace mx = ::mlx::core;
  const auto x = mx::astype(logits, mx::float32, s);
  const auto nan = mx::isnan(x, s);
  const auto masked =
      mx::where(nan, mx::array(-std::numeric_limits<float>::infinity()), x, s);
  const auto best = mx::argmax(masked, -1, /*keepdims=*/false, s);
  const int last = x.ndim() - 1;
  auto start = mx::Shape(x.ndim(), 0);
  auto stop = x.shape();
  stop[last] = 1;
  const auto first_nan = mx::squeeze(mx::slice(nan, start, stop, s), last, s);
  return mx::where(first_nan, mx::array(0, mx::uint32), best, s);
}

// The same rule on the host (llm::Sampler's greedy argmax), vectorized.
inline uint64_t greedy_argmax(const float* values, int64_t size) {
  if (size <= 0 || std::isnan(values[0])) {
    return 0;
  }
  float best_value = -std::numeric_limits<float>::infinity();
  uint64_t best_index = 0;
  int64_t offset = 1;
#if defined(__aarch64__)
  if (size - offset >= 4) {
    float32x4_t lane_values = vdupq_n_f32(best_value);
    uint32x4_t lane_indices = vdupq_n_u32(0);
    uint32x4_t indices = {1, 2, 3, 4};
    const uint32x4_t stride = vdupq_n_u32(4);
    for (; offset + 4 <= size; offset += 4) {
      const float32x4_t current = vld1q_f32(values + offset);
      const uint32x4_t better = vcgtq_f32(current, lane_values);
      lane_values = vbslq_f32(better, current, lane_values);
      lane_indices = vbslq_u32(better, indices, lane_indices);
      indices = vaddq_u32(indices, stride);
    }
    float lane_value[4];
    uint32_t lane_index[4];
    vst1q_f32(lane_value, lane_values);
    vst1q_u32(lane_index, lane_indices);
    for (int lane = 0; lane < 4; ++lane) {
      if (lane_value[lane] > best_value ||
          (lane_value[lane] == best_value && lane_index[lane] < best_index)) {
        best_value = lane_value[lane];
        best_index = lane_index[lane];
      }
    }
  }
#endif
  for (; offset < size; ++offset) {
    if (values[offset] > best_value) {
      best_value = values[offset];
      best_index = static_cast<uint64_t>(offset);
    }
  }
  return best_value > values[0] ? best_index : 0;
}

} // namespace muse_glimmer
