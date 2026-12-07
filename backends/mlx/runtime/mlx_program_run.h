/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Runner access to a loaded MLX delegate's program on MLX arrays. A runner that
// owns the whole step (inputs, outputs and their waits) can chain programs on
// the GPU, e.g. feed a token chosen on the GPU into the next forward, without
// the host copies and waits of BackendInterface::execute().

#pragma once

#include <mlx/array.h>
#include <mlx/stream.h>

#include <mutex>
#include <vector>

namespace executorch {
namespace backends {
namespace mlx {

// Collects the handles that MLXBackend::init creates on this thread while the
// capture is alive, e.g. around Module::load_method.
class HandleCapture final {
 public:
  HandleCapture();
  ~HandleCapture();
  HandleCapture(const HandleCapture&) = delete;
  HandleCapture& operator=(const HandleCapture&) = delete;

  const std::vector<void*>& handles() const {
    return handles_;
  }

 private:
  friend void note_created_handle(void* handle);
  std::vector<void*> handles_;
  HandleCapture* previous_;
};

// Serializes MLX graph construction and submission with every handle's
// execute(). Hold it while building or submitting arrays.
std::unique_lock<std::mutex> lock_graph();

::mlx::core::Stream program_stream(void* handle);

// Builds the program of a captured handle on `inputs`, one per program input in
// order, on `stream`, and returns its outputs unevaluated. The caller holds
// lock_graph(). Programs with non-tensor inputs or outputs, or with updated
// inputs, are refused.
std::vector<::mlx::core::array> run_program(
    void* handle,
    const std::vector<::mlx::core::array>& inputs,
    const ::mlx::core::Stream& stream);

} // namespace mlx
} // namespace backends
} // namespace executorch
