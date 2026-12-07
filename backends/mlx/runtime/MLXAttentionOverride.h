/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <mlx/array.h>
#include <mlx/utils.h>

namespace executorch::backends::mlx::sequence {

// An application's attention kernels in place of the cache's own attention
// (e.g. examples/models/muse-glimmer/runtime/helion_attention.h). The full and
// sliding-window policies call the override after the K/V update; nullopt keeps
// the policy's attention. k and v are the storage buffers [1, kv heads, slots,
// D]: a flat buffer holds position p at slot p, a ring at slot p % slots. The T
// queries at positions [position, position + T) attend causally to the stored
// keys (SWA: those within window); the override computes that attention.
struct AttentionCall {
  enum class Kind { Full, SWA };
  Kind kind;
  const ::mlx::core::array& q; // [1, heads, T, D]
  const ::mlx::core::array& k;
  const ::mlx::core::array& v;
  int position;
  int window; // SWA
  float scale;
  ::mlx::core::StreamOrDevice stream;
};
using AttentionOverride =
    std::function<std::optional<::mlx::core::array>(const AttentionCall&)>;

namespace detail {
// A process-wide callback that may be replaced while caches call it: a caller
// holds its own reference for the duration of the call.
template <class F>
class PublishedCallback {
 public:
  std::shared_ptr<const F> get() const {
    return std::atomic_load(&callback_);
  }
  void set(F callback) {
    std::atomic_store(
        &callback_,
        callback ? std::make_shared<const F>(std::move(callback))
                 : std::shared_ptr<const F>());
  }

 private:
  std::shared_ptr<const F> callback_;
};

inline PublishedCallback<AttentionOverride>& attention_override_slot() {
  static PublishedCallback<AttentionOverride> slot;
  return slot;
}
} // namespace detail

// The installed override, or null.
inline std::shared_ptr<const AttentionOverride> attention_override() {
  return detail::attention_override_slot().get();
}
// Installs (or, with an empty function, removes) the override.
inline void set_attention_override(AttentionOverride hook) {
  detail::attention_override_slot().set(std::move(hook));
}

// Batched form, for one layer's single-token decode calls (T = 1) of a step,
// each call's storage already updated: one result per call, the output or
// nullopt to run that call per call (attention_override(), then the policy's
// attention). Outputs must equal the per-call path's. Unset: every call runs
// per call.
using BatchedAttentionOverride =
    std::function<std::vector<std::optional<::mlx::core::array>>(
        const std::vector<AttentionCall>&)>;

namespace detail {
inline PublishedCallback<BatchedAttentionOverride>&
batched_attention_override_slot() {
  static PublishedCallback<BatchedAttentionOverride> slot;
  return slot;
}
} // namespace detail

// The installed batched override, or null.
inline std::shared_ptr<const BatchedAttentionOverride>
batched_attention_override() {
  return detail::batched_attention_override_slot().get();
}
// Installs (or, with an empty function, removes) the batched override.
inline void set_batched_attention_override(BatchedAttentionOverride hook) {
  detail::batched_attention_override_slot().set(std::move(hook));
}

} // namespace executorch::backends::mlx::sequence
