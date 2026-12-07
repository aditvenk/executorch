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
// without a scale) fail to load. The T-ladder: a call without an entry at its
// rows runs a larger rows' ladder entry on its zero-padded query, inside the
// buffer (full) or within slots - window + 1 rows (sliding), never an entry
// without "ladder": true, and MG_HELION_LADDER=0 leaves it out; its kernel
// writes q + the row's position, so the test sees the rows and positions it
// got.

#include <executorch/examples/models/muse-glimmer/runtime/helion_attention.h>

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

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

// A partial over `rows` rows (1 KV head, 2 heads, head dim 32) that writes
// out = q + the row's position.
std::string positions_partial(int rows) {
  const std::string n = std::to_string(rows);
  return R"x({"name": "q_plus_pos_)x" + n +
      R"x(", "input_names": ["q", "pos"], "output_names": ["out"], )x" +
      R"x("source": "uint i = thread_position_in_grid.x; )x" +
      R"x(out[i] = static_cast<bfloat16_t>()x" +
      R"x(static_cast<float>(q[i]) + static_cast<float>(pos[(i / 32) % )x" + n +
      R"x(]));", "output_shapes": [[1, )x" + std::to_string(2 * rows) +
      R"x(, 32]], "output_dtypes": ["bfloat16"], "grid": [)x" +
      std::to_string(64 * rows) + R"x(, 1, 1], "threadgroup": [64, 1, 1]})x";
}

// An entry over positions_partial(rows), in positions<rows>.json.
std::string ladder_entry(
    const std::string& kind,
    int slots,
    const std::string& more,
    bool ladder = true,
    int rows = 4) {
  const std::string n = std::to_string(rows);
  return R"({"kind": ")" + kind + R"(", "rows": )" + n +
      R"(, "heads": 2, "kv_heads": 1, "head_dim": 32, "slots": )" +
      std::to_string(slots) + R"(, "kv_dtype": "bfloat16", "scale": 0.18, )" +
      more + (ladder ? R"("ladder": true, )" : "") +
      R"("partial": "positions)" + n + R"(.json", "combine": null})";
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

// Zero arrays for a call of `rows` rows over `slots` slots (1 KV head, 2
// heads, head dim 32); a call refers to them.
struct CallArrays {
  mx::array q, kv;
  CallArrays(int rows, int slots)
      : q(mx::zeros({1, 2, rows, 32}, mx::bfloat16)),
        kv(mx::zeros({1, 1, slots, 32}, mx::bfloat16)) {}
  seq::AttentionCall
  call(seq::AttentionCall::Kind kind, int position, int window) const {
    return {
        kind,
        q,
        kv,
        kv,
        position,
        window,
        0.18f,
        mx::default_stream(mx::Device::gpu)};
  }
};

// The rows the index's kernels would run for a full call (0: declined).
int padded_rows(
    const std::filesystem::path& index,
    int slots,
    int rows,
    int position) {
  const CallArrays arrays(rows, slots);
  const auto match = helion::find_entry(
      *helion::load_index(index),
      arrays.call(seq::AttentionCall::Kind::Full, position, 0));
  return match.entry ? match.rows : 0;
}

// The installed hook on a call of `rows` rows at `position`: nullopt if
// declined, else whether its output is q + each row's position, row by row.
std::optional<bool> positions_seen(
    seq::AttentionCall::Kind kind,
    int slots,
    int window,
    int rows,
    int position) {
  const auto s = mx::default_stream(mx::Device::gpu);
  std::vector<float> host(2 * rows * 32);
  for (int h = 0; h < 2; ++h) {
    for (int t = 0; t < rows; ++t) {
      for (int d = 0; d < 32; ++d) {
        host[(h * rows + t) * 32 + d] = h * 8 + t + d % 4;
      }
    }
  }
  const auto q = mx::astype(
      mx::array(host.begin(), {1, 2, rows, 32}, mx::float32), mx::bfloat16, s);
  const auto kv = mx::zeros({1, 1, slots, 32}, mx::bfloat16, s);
  const auto hook = seq::attention_override();
  if (!hook) {
    return std::nullopt;
  }
  const auto out = (*hook)({kind, q, kv, kv, position, window, 0.18f, s});
  if (!out) {
    return std::nullopt;
  }
  if (out->shape() != mx::Shape{1, 2, rows, 32}) {
    return false;
  }
  const auto got =
      mx::reshape(mx::astype(*out, mx::float32, s), {2 * rows * 32}, s);
  mx::eval(got);
  const float* data = got.data<float>();
  for (int h = 0; h < 2; ++h) {
    for (int t = 0; t < rows; ++t) {
      for (int d = 0; d < 32; ++d) {
        const int i = (h * rows + t) * 32 + d;
        if (data[i] != host[i] + position + t) {
          return false;
        }
      }
    }
  }
  return true;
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

  // The T-ladder over one rows-4 entry per buffer: full 16 slots, sliding 8
  // slots with window 5 (4 <= 8 - 5 + 1) and 9 slots with window 7 (4 > 3);
  // full 32 slots without "ladder": true.
  using Kind = seq::AttentionCall::Kind;
  write(dir / "positions4.json", positions_partial(4));
  write(dir / "positions8.json", positions_partial(8));
  CHECK(
      installs(
          dir,
          ladder_entry("full", 16, "") + ", " +
              ladder_entry("swa", 8, R"("window": 5, )") + ", " +
              ladder_entry("swa", 9, R"("window": 7, )") + ", " +
              ladder_entry("full", 32, "", false)),
      "ladder index refused");
  CHECK(
      positions_seen(Kind::Full, 32, 0, 4, 2) == true,
      "rows-4 call at an entry without the ladder flag wrong");
  CHECK(
      !positions_seen(Kind::Full, 32, 0, 3, 2),
      "3 rows padded to an entry without the ladder flag");
  CHECK(positions_seen(Kind::Full, 16, 0, 4, 2) == true, "rows-4 call wrong");
  CHECK(positions_seen(Kind::Full, 16, 0, 3, 2) == true, "3 rows not padded");
  CHECK(positions_seen(Kind::Full, 16, 0, 1, 7) == true, "1 row not padded");
  CHECK(
      positions_seen(Kind::Full, 16, 0, 3, 12) == true,
      "3 rows ending 4 padded rows at the buffer's end not padded");
  CHECK(
      !positions_seen(Kind::Full, 16, 0, 3, 13),
      "padded rows past the buffer taken");
  CHECK(
      !positions_seen(Kind::Full, 16, 0, 5, 2), "5 rows taken without a rung");
  CHECK(
      positions_seen(Kind::SWA, 8, 5, 3, 21) == true,
      "sliding 3 rows not padded to 4 <= slots - window + 1");
  CHECK(
      !positions_seen(Kind::SWA, 9, 7, 3, 21),
      "sliding 3 rows padded to 4 > slots - window + 1");
  // Two rungs over 16 slots: rows 4 up to live 12, rows 8. The smallest rung
  // whose entry takes the padded live wins; the call's own live does not count.
  CHECK(
      installs(
          dir,
          ladder_entry("full", 16, R"("max_live": 12, )") + ", " +
              ladder_entry("full", 16, "", true, 8)),
      "two-rung index refused");
  const auto index = dir / "index.json";
  CHECK(padded_rows(index, 16, 3, 2) == 4, "3 rows did not pick rows 4");
  CHECK(padded_rows(index, 16, 3, 7) == 4, "3 rows at live 10 did not pick 4");
  CHECK(
      padded_rows(index, 16, 3, 8) == 8,
      "3 rows at live 11 (padded live 12, past rows 4's range) did not pick 8");
  CHECK(padded_rows(index, 16, 5, 2) == 8, "5 rows did not pick rows 8");
  CHECK(padded_rows(index, 16, 5, 9) == 0, "5 rows padded past the buffer");
  CHECK(positions_seen(Kind::Full, 16, 0, 5, 2) == true, "5 rows not padded");
  CHECK(positions_seen(Kind::Full, 16, 0, 3, 8) == true, "3 rows not padded");
  // The batched hook leaves padded calls to the per-call hook.
  const auto batched = seq::batched_attention_override();
  const CallArrays one_row(1, 16);
  const auto rung_only = one_row.call(Kind::Full, 2, 0);
  CHECK(
      batched && !(*batched)({rung_only}).at(0) &&
          (*seq::attention_override())(rung_only),
      "batched hook took a padded call, or the per-call hook declined it");

  setenv("MG_HELION_LADDER", "0", 1);
  CHECK(installs(dir, ladder_entry("full", 16, "")), "ladder index refused");
  CHECK(
      !positions_seen(Kind::Full, 16, 0, 3, 2),
      "MG_HELION_LADDER=0: 3 rows padded");
  CHECK(
      positions_seen(Kind::Full, 16, 0, 4, 2) == true,
      "MG_HELION_LADDER=0: rows-4 call wrong");
  unsetenv("MG_HELION_LADDER");

  seq::set_attention_override(nullptr);
  std::filesystem::remove_all(dir);
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
  return failures == 0 ? 0 : 1;
}
