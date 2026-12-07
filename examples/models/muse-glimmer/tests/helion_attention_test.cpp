/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Index loading and matching of the Helion attention hook, without a model: a
// sliding-window entry takes only calls with its window (its own, else the
// index's), one with neither is not used, and malformed indexes (an unknown
// kind, a partial that reads o, a kernel without its named outputs, an entry
// without a scale) fail to load.

#include <executorch/examples/models/muse-glimmer/runtime/helion_attention.h>

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>

namespace helion = executorch::extension::llm::helion_attention;
namespace seq = executorch::backends::mlx::sequence;
namespace mx = ::mlx::core;

namespace {

int failures = 0;

#define CHECK(cond, ...)                 \
  do {                                   \
    if (!(cond)) {                       \
      ++failures;                        \
      std::fprintf(stderr, "FAIL: ");    \
      std::fprintf(stderr, __VA_ARGS__); \
      std::fprintf(stderr, "\n");        \
    }                                    \
  } while (0)

void write(const std::filesystem::path& path, const std::string& text) {
  std::ofstream(path) << text;
}

// A partial that reads `input` and writes `output` [kv heads, heads, head dim]
// for one row: 1 KV head, 2 heads, head dim 32.
std::string partial(const std::string& input, const std::string& output) {
  return R"({"name": "zero_out", "input_names": [")" + input +
      R"("], "output_names": [")" + output + R"("], "source": ")" + output +
      R"([thread_position_in_grid.x] = 0;", "output_shapes": [[1, 2, 32]],)" +
      R"( "output_dtypes": ["bfloat16"], "grid": [64, 1, 1],)" +
      R"( "threadgroup": [64, 1, 1]})";
}

std::string entry(
    const std::string& kind,
    int slots,
    const std::string& more,
    const std::string& scale = R"("scale": 0.18, )") {
  return R"({"kind": ")" + kind +
      R"(", "rows": 1, "heads": 2, "kv_heads": 1, "head_dim": 32, "slots": )" +
      std::to_string(slots) + R"(, "kv_dtype": "bfloat16", )" + scale + more +
      R"("partial": "partial.json", "combine": null})";
}

bool installs(
    const std::filesystem::path& dir,
    const std::string& kernels,
    const std::string& index_fields = "") {
  write(
      dir / "index.json",
      "{" + index_fields + R"("kernels": [)" + kernels + "]}");
  setenv("MG_HELION_ATTN", (dir / "index.json").c_str(), 1);
  try {
    helion::install_from_env();
    return true;
  } catch (const std::exception& error) {
    std::printf("refused: %s\n", error.what());
    return false;
  }
}

// Whether the installed hook takes a sliding-window decode call. The kernels
// are only encoded, never run.
bool taken(int slots, int window) {
  const auto s = mx::default_stream(mx::Device::gpu);
  const auto q = mx::zeros({1, 2, 1, 32}, mx::bfloat16, s);
  const auto kv = mx::zeros({1, 1, slots, 32}, mx::bfloat16, s);
  const auto hook = seq::attention_override();
  return hook &&
      (*hook)({seq::AttentionCall::Kind::SWA, q, kv, kv, 0, window, 0.18f, s})
          .has_value();
}

} // namespace

int main() {
  const auto dir = std::filesystem::temp_directory_path() /
      ("helion_attention_test." + std::to_string(getpid()));
  std::filesystem::create_directories(dir);
  write(dir / "partial.json", partial("q", "out"));

  // 8 slots: window 4 of its own; 16 slots: the index's window 5; 24 slots:
  // window 7 of its own over the index's.
  CHECK(
      installs(
          dir,
          entry("swa", 8, R"("window": 4, )") + ", " + entry("swa", 16, "") +
              ", " + entry("swa", 24, R"("window": 7, )"),
          R"("window": 5, )"),
      "index with windows refused");
  CHECK(taken(8, 4) && !taken(8, 5), "entry window 4 not enforced");
  CHECK(taken(16, 5) && !taken(16, 4), "index window 5 not enforced");
  CHECK(taken(24, 7) && !taken(24, 5), "entry window 7 not preferred");
  CHECK(!taken(12, 4), "a call without an entry was taken");

  // Without an index window, the entry without its own is not used.
  CHECK(
      installs(
          dir,
          entry("swa", 8, R"("window": 4, )") + ", " + entry("swa", 16, "")),
      "index with a windowless entry refused");
  CHECK(taken(8, 4), "entry window 4 declined");
  CHECK(!taken(16, 4) && !taken(16, 5), "windowless entry used");

  CHECK(!installs(dir, entry("ring", 8, "")), "unknown kind installed");
  CHECK(
      !installs(dir, entry("swa", 8, "", "")), "entry without scale installed");
  write(dir / "partial.json", partial("o", "out"));
  CHECK(!installs(dir, entry("swa", 8, "")), "partial reading o installed");
  write(dir / "partial.json", partial("q", "scratch"));
  CHECK(!installs(dir, entry("swa", 8, "")), "partial without out installed");

  seq::set_attention_override(nullptr);
  std::filesystem::remove_all(dir);
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
  return failures == 0 ? 0 : 1;
}
