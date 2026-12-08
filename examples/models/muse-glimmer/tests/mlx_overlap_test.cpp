/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// GPU steps of the MLX executor against its stock path.
//
//   muse_glimmer_mlx_overlap_test
//       Greedy argmax on the GPU and the vectorized host argmax against the
//       CPU sampler the stock path uses, on constructed ties, NaNs and
//       infinities. No model needed.
//   muse_glimmer_mlx_overlap_test <model.pte> <prompt_a.txt> <prompt_b.txt>
//       A scripted batch sequence (prefill chunks, decodes, a mixed batch, a
//       session change, a rewind to an earlier position) on the stock path and
//       with GPU steps. Tokens and backend positions must match after every
//       batch. Run it with MG_SUBMIT_INTERVAL=0 and with the default to compare
//       graph submission off and on: the printed stock tokens must match.
//       With a fourth prompt (>= 1,800 tokens), N = 1, 2, 4, 8, 16 concurrent
//       streams of different lengths prefill and decode together, with and
//       without the batched attention override (MG_HELION_ATTN set), and with
//       the override declining every other call (those run per call): tokens
//       must match the stock path with per-call attention.
//   muse_glimmer_mlx_overlap_test --batched-hook
//       With MG_HELION_ATTN set: the batched Helion attention hook against the
//       per-call hook on synthetic decode calls (N = 1..16, full and sliding,
//       live 2K/8K/32K, a wrapped ring, declined calls among taken ones).
//       Outputs must be bitwise equal.
//   muse_glimmer_mlx_overlap_test --ladder
//       With MG_HELION_ATTN naming an index with ladder entries: the T-ladder
//       and splits on synthetic prefill calls. Padded: rows just below each
//       rung (full calls at the buffer's end, slid back where the padded rows
//       would pass it; sliding calls in a wrapped ring); split: full calls with
//       more rows than the largest rung; and each padded call split as well.
//       Every plan's output must match the hook's, have every element written
//       (NaN and two sentinels as the kernels' initial outputs), not change
//       when every key and value the call's rows must not read changes, nor a
//       part's rows when the call's later rows' keys and values change, and
//       stay within 1.1x of MLX's attention's error against a float64
//       reference on sampled rows; a padded call's rows must equal the same
//       entry over a call whose extra rows hold real queries.

#include <executorch/backends/mlx/runtime/MLXAttentionOverride.h>
#include <executorch/examples/models/muse-glimmer/runtime/backend_factory.h>
#include <executorch/examples/models/muse-glimmer/runtime/helion_attention.h>
#include <executorch/examples/models/muse-glimmer/runtime/mlx_executor.h>
#include <executorch/examples/models/muse-glimmer/runtime/mlx_greedy.h>
#include <executorch/extension/llm/batching/executor_utils.h>
#include <executorch/extension/llm/sampler/sampler.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace llm = executorch::extension::llm;
namespace batching = executorch::extension::llm::batching;
namespace mx = ::mlx::core;
namespace seq = executorch::backends::mlx::sequence;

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

// The stock path: batching::sample_from_row with a temperature-0 Sampler.
uint64_t cpu_greedy(std::vector<float>& logits, int rows, int vocab, int row) {
  auto tensor = executorch::extension::from_blob(
      logits.data(), {1, rows, vocab}, executorch::aten::ScalarType::Float);
  llm::Sampler sampler(vocab, 0.0f, 0.9f, 1234);
  sampler.set_topk(40);
  return *batching::sample_from_row(*tensor, row, sampler);
}

// The GPU path: greedy_tokens over [1, rows, vocab].
std::vector<uint64_t>
muse_glimmer_greedy(const std::vector<float>& logits, int rows, int vocab) {
  const auto stream = mx::default_stream(mx::Device::gpu);
  auto x = mx::array(logits.begin(), {1, rows, vocab}, mx::float32);
  auto tokens =
      mx::reshape(::muse_glimmer::greedy_tokens(x, stream), {rows}, stream);
  mx::eval(tokens);
  const auto* data = tokens.data<uint32_t>();
  return std::vector<uint64_t>(data, data + rows);
}

void test_greedy() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 8.0f);
  int cases = 0;
  for (int vocab : {1, 2, 5, 33, 1024, 4099, 202048}) {
    for (int trial = 0; trial < (vocab > 5000 ? 60 : 300); ++trial) {
      const int rows = 1 + trial % 4;
      std::vector<float> logits(static_cast<size_t>(rows) * vocab);
      for (auto& v : logits) {
        v = normal(rng);
      }
      for (int r = 0; r < rows; ++r) {
        float* x = logits.data() + static_cast<size_t>(r) * vocab;
        std::uniform_int_distribution<int> pick(0, vocab - 1);
        const int kind = (trial * 4 + r) % 12;
        const float top = 1000.0f + static_cast<float>(trial);
        switch (kind) {
          case 0: // plain
            break;
          case 1: // ties at the maximum
            for (int k = 0; k < 3; ++k) {
              x[pick(rng)] = top;
            }
            break;
          case 2: // tie including index 0
            x[0] = top;
            x[pick(rng)] = top;
            break;
          case 3: // NaNs scattered, one above everything nearby
            for (int k = 0; k < 4; ++k) {
              x[pick(rng)] = nan;
            }
            break;
          case 4: // NaN first element
            x[0] = nan;
            x[pick(rng)] = top;
            break;
          case 5: // +inf several times
            x[pick(rng)] = inf;
            x[pick(rng)] = inf;
            break;
          case 6: // all -inf
            for (int i = 0; i < vocab; ++i) {
              x[i] = -inf;
            }
            break;
          case 7: // all NaN
            for (int i = 0; i < vocab; ++i) {
              x[i] = nan;
            }
            break;
          case 8: // NaN and +inf mixed, NaN before the inf
            x[pick(rng)] = nan;
            x[pick(rng)] = inf;
            x[pick(rng)] = nan;
            break;
          case 9: // signed zeros tie at the maximum
            for (int i = 0; i < vocab; ++i) {
              x[i] = -std::fabs(x[i]) - 1.0f;
            }
            x[pick(rng)] = -0.0f;
            x[pick(rng)] = 0.0f;
            break;
          case 10: // neighbours one ulp apart at the top
            x[pick(rng)] = top;
            x[pick(rng)] = std::nextafter(top, inf);
            x[pick(rng)] = std::nextafter(top, inf);
            break;
          case 11: // -inf first, NaN elsewhere, finite tail
            x[0] = -inf;
            x[pick(rng)] = nan;
            break;
        }
      }
      const auto gpu = muse_glimmer_greedy(logits, rows, vocab);
      for (int r = 0; r < rows; ++r) {
        const auto host = ::muse_glimmer::greedy_argmax(
            logits.data() + static_cast<size_t>(r) * vocab, vocab);
        const auto cpu = cpu_greedy(logits, rows, vocab, r);
        CHECK(
            gpu[r] == cpu && host == cpu,
            "greedy vocab %d trial %d row %d: gpu %llu host %llu cpu %llu",
            vocab,
            trial,
            r,
            static_cast<unsigned long long>(gpu[r]),
            static_cast<unsigned long long>(host),
            static_cast<unsigned long long>(cpu));
        ++cases;
      }
    }
  }
  std::printf(
      "greedy argmax (gpu, host): %d rows compared, %d failures\n",
      cases,
      failures);
}

std::vector<batching::Token> read_tokens(const std::string& path) {
  std::ifstream in(path);
  return std::vector<batching::Token>(
      std::istream_iterator<batching::Token>(in),
      std::istream_iterator<batching::Token>());
}

struct Record {
  std::vector<std::vector<uint64_t>> tokens; // per batch, per output
  std::vector<std::vector<int>> positions; // per batch: A, B backend lengths
};

batching::Input
decode_input(batching::SessionId sid, batching::Token token, int position) {
  return batching::Input{
      sid,
      true,
      0,
      1,
      std::make_shared<const std::vector<batching::Token>>(
          std::vector<batching::Token>{token}),
      position};
}

batching::Input prefill_input(
    batching::SessionId sid,
    const std::shared_ptr<const std::vector<batching::Token>>& prompt,
    size_t offset,
    size_t size,
    bool output) {
  return batching::Input{sid, output, offset, size, prompt, 0};
}

Record run_script(
    llm::MuseGlimmerMLXExecutor& executor,
    const std::vector<batching::Token>& prompt_a,
    const std::vector<batching::Token>& prompt_b,
    bool gpu) {
  executor.configure_gpu_steps(gpu);
  Record record;
  const auto a = *executor.open_session();
  const auto b = *executor.open_session();
  batching::SamplingParams greedy;
  executor.set_sampling(a, greedy, 1);
  executor.set_sampling(b, greedy, 2);
  const auto pa =
      std::make_shared<const std::vector<batching::Token>>(prompt_a);
  const auto pb =
      std::make_shared<const std::vector<batching::Token>>(prompt_b);
  int pos_a = 0, pos_b = 0;
  uint64_t last_a = 0, last_b = 0;
  std::vector<uint64_t> history_a; // token fed at each decode position of A
  auto run = [&](std::vector<batching::Input> inputs) {
    batching::BatchInput batch{std::move(inputs)};
    batching::BatchOutput out;
    const bool ok = executor.execute(batch, out);
    CHECK(ok, "batch %zu failed", record.tokens.size());
    std::vector<uint64_t> tokens;
    for (size_t i = 0; i < batch.inputs.size(); ++i) {
      if (out.outputs[i]) {
        tokens.push_back(out.outputs[i]->tokens.front());
      }
    }
    record.tokens.push_back(tokens);
    record.positions.push_back(
        {executor.backend_position(a).value_or(-1),
         executor.backend_position(b).value_or(-1)});
    return tokens;
  };
  // 1. A's prompt in two chunks.
  const size_t first = std::min<size_t>(508, prompt_a.size() - 1);
  run({prefill_input(a, pa, 0, first, false)});
  last_a = run({prefill_input(a, pa, first, prompt_a.size() - first, true)})[0];
  pos_a = static_cast<int>(prompt_a.size());
  // 2. Five decodes of A that will continue.
  for (int i = 0; i < 5; ++i) {
    history_a.push_back(last_a);
    last_a = run({decode_input(a, last_a, pos_a)})[0];
    ++pos_a;
  }
  // 3. Composition change: A's decode shares a batch with B's prompt.
  {
    history_a.push_back(last_a);
    auto t = run(
        {decode_input(a, last_a, pos_a),
         prefill_input(b, pb, 0, prompt_b.size(), true)});
    last_a = t[0];
    last_b = t[1];
    ++pos_a;
    pos_b = static_cast<int>(prompt_b.size());
  }
  // 4. Both decode together.
  for (int i = 0; i < 4; ++i) {
    history_a.push_back(last_a);
    auto t =
        run({decode_input(a, last_a, pos_a), decode_input(b, last_b, pos_b)});
    last_a = t[0];
    last_b = t[1];
    ++pos_a;
    ++pos_b;
  }
  // 5. Session change: only B continues.
  for (int i = 0; i < 2; ++i) {
    last_b = run({decode_input(b, last_b, pos_b)})[0];
    ++pos_b;
  }
  // 6. Position change: A goes back three positions and regenerates.
  {
    const int back = 3;
    pos_a -= back;
    const auto token = history_a[history_a.size() - back];
    history_a.resize(history_a.size() - back);
    history_a.push_back(token);
    last_a = run({decode_input(a, token, pos_a)})[0];
    ++pos_a;
  }
  // 7. A continues.
  for (int i = 0; i < 6; ++i) {
    last_a = run({decode_input(a, last_a, pos_a)})[0];
    ++pos_a;
  }
  // 8. B decodes alone for a while, then A again, to read back cache contents.
  for (int i = 0; i < 8; ++i) {
    last_b = run({decode_input(b, last_b, pos_b)})[0];
    ++pos_b;
  }
  for (int i = 0; i < 8; ++i) {
    last_a = run({decode_input(a, last_a, pos_a)})[0];
    ++pos_a;
  }
  executor.close_session(a);
  executor.close_session(b);
  return record;
}

void compare(const Record& stock, const Record& other, const char* name) {
  int mismatched = 0;
  CHECK(stock.tokens.size() == other.tokens.size(), "%s: batch count", name);
  for (size_t i = 0; i < stock.tokens.size() && i < other.tokens.size(); ++i) {
    if (stock.tokens[i] != other.tokens[i]) {
      ++mismatched;
      CHECK(false, "%s: batch %zu tokens differ", name, i);
    }
    for (int s = 0; s < 2; ++s) {
      const int expected = stock.positions[i][s];
      CHECK(
          other.positions[i][s] == expected,
          "%s: batch %zu session %d backend length %d, expected %d",
          name,
          i,
          s,
          other.positions[i][s],
          expected);
    }
  }
  std::printf(
      "%s: %zu batches, %d with different tokens\n",
      name,
      other.tokens.size(),
      mismatched);
}

} // namespace

// Bitwise per-call vs batched Helion attention on synthetic decode calls.
void test_batched_hook() {
  llm::helion_attention::install_from_env();
  const auto single = seq::attention_override();
  const auto batched = seq::batched_attention_override();
  if (!single || !batched) {
    CHECK(false, "batched hook: MG_HELION_ATTN hooks not installed");
    return;
  }
  const auto index =
      llm::helion_attention::load_index(std::getenv("MG_HELION_ATTN"));
  using Kind = seq::AttentionCall::Kind;
  struct Case {
    Kind kind;
    int slots, position;
    mx::Dtype kv;
  };
  // live = position + 1. Two have no entry: 3000 slots (not a buffer size the
  // cache uses) and float16 K/V; the index must cover every other one.
  const std::vector<Case> pool{
      {Kind::Full, 2048, 2047, mx::bfloat16},
      {Kind::SWA, 2559, 2000, mx::bfloat16},
      {Kind::Full, 8192, 8191, mx::bfloat16},
      {Kind::SWA, 2559, 7000, mx::bfloat16},
      {Kind::Full, 3000, 2500, mx::bfloat16},
      {Kind::Full, 32768, 32767, mx::bfloat16},
      {Kind::SWA, 2559, 33000, mx::bfloat16},
      {Kind::Full, 8192, 5000, mx::bfloat16},
      {Kind::Full, 2048, 1000, mx::float16},
      {Kind::Full, 32768, 20000, mx::bfloat16},
      {Kind::Full, 2048, 1500, mx::bfloat16},
  };
  const int H = 32, G = 2, D = 128;
  const float scale = 0.34206289052963257f;
  const auto s = mx::default_stream(mx::Device::gpu);
  mx::random::seed(11);
  int compared = 0, declined = 0, padded = 0;
  std::vector<int> taken(pool.size());
  for (const int n : {1, 2, 4, 8, 16}) {
    const auto packed = mx::astype(
        mx::random::normal({1, H, n, D}, mx::float32, std::nullopt, s),
        mx::bfloat16,
        s);
    std::vector<mx::array> qs, ks, vs;
    std::vector<seq::AttentionCall> calls;
    for (int i = 0; i < n; ++i) {
      const auto& c = pool[(i * 3 + n) % pool.size()];
      qs.push_back(mx::slice(packed, {0, 0, i, 0}, {1, H, i + 1, D}, s));
      ks.push_back(mx::astype(
          mx::random::normal({1, G, c.slots, D}, mx::float32, std::nullopt, s),
          c.kv,
          s));
      vs.push_back(mx::astype(
          mx::random::normal({1, G, c.slots, D}, mx::float32, std::nullopt, s),
          c.kv,
          s));
    }
    mx::eval(qs);
    mx::eval(ks);
    mx::eval(vs);
    for (int i = 0; i < n; ++i) {
      const auto& c = pool[(i * 3 + n) % pool.size()];
      calls.push_back(
          {c.kind,
           qs[i],
           ks[i],
           vs[i],
           c.position,
           c.kind == Kind::SWA ? 2048 : 0,
           scale,
           s});
    }
    std::vector<std::optional<mx::array>> per_call;
    for (const auto& call : calls) {
      per_call.push_back((*single)(call));
    }
    auto together = (*batched)(calls);
    CHECK(together.size() == calls.size(), "batched hook: result count");
    std::vector<mx::array> all;
    for (size_t i = 0; i < calls.size() && i < together.size(); ++i) {
      // Padded and split calls run per call only.
      const auto plan = llm::helion_attention::find_entry(*index, calls[i]);
      const bool ladder =
          !plan.empty() && (plan.size() > 1 || plan[0].padded != 1);
      CHECK(
          ladder ? !together[i]
                 : per_call[i].has_value() == together[i].has_value(),
          "batched hook: n=%d call %zu taken by one path only",
          n,
          i);
      if (per_call[i] && together[i]) {
        all.push_back(*per_call[i]);
        all.push_back(*together[i]);
      }
    }
    mx::eval(all);
    for (size_t i = 0; i < calls.size() && i < together.size(); ++i) {
      if (per_call[i] && !together[i]) {
        ++padded;
        continue;
      }
      if (!per_call[i] || !together[i]) {
        ++declined;
        continue;
      }
      const auto a = mx::view(*per_call[i], mx::uint16, s);
      const auto b = mx::view(*together[i], mx::uint16, s);
      const bool same = mx::array_equal(a, b, false, s).item<bool>();
      CHECK(
          same,
          "batched hook: n=%d call %zu differs from the per-call output",
          n,
          i);
      ++compared;
      ++taken[(i * 3 + n) % pool.size()];
    }
  }
  for (size_t i = 0; i < pool.size(); ++i) {
    const bool covered = pool[i].slots != 3000 && pool[i].kv != mx::float16;
    CHECK(
        (taken[i] > 0) == covered,
        "batched hook: case %zu (slots %d, live %d) %s",
        i,
        pool[i].slots,
        pool[i].position + 1,
        covered ? "never taken: the index must cover it" : "taken");
  }
  std::printf(
      "batched hook: %d calls bitwise compared, %d declined by both, %d padded "
      "per call, %d failures\n",
      compared,
      declined,
      padded,
      failures);
}

namespace {

// max |x - ref| / max |ref| over the sampled rows, and the largest error in
// bfloat16 ulps of the reference.
struct Error {
  double relative = 0, ulps = 0;
};

Error error_of(
    const std::vector<float>& x,
    const std::vector<double>& ref,
    const std::vector<size_t>& at) {
  double worst = 0, scale = 0;
  for (size_t k = 0; k < at.size(); ++k) {
    worst = std::max(worst, std::abs(x[at[k]] - ref[k]));
    scale = std::max(scale, std::abs(ref[k]));
  }
  if (scale == 0) {
    return {worst, 0};
  }
  return {worst / scale, worst / std::ldexp(1.0, std::ilogb(scale) - 7)};
}

std::vector<float> host_floats(const mx::array& a, mx::Stream s) {
  const auto f = mx::reshape(mx::astype(a, mx::float32, s), {-1}, s);
  mx::eval(f);
  return std::vector<float>(f.data<float>(), f.data<float>() + f.size());
}

bool bitwise_equal(const mx::array& a, const mx::array& b, mx::Stream s) {
  return a.shape() == b.shape() &&
      mx::array_equal(
          mx::view(a, mx::uint16, s), mx::view(b, mx::uint16, s), false, s)
          .item<bool>();
}

} // namespace

// The T-ladder and splits on synthetic prefill calls (see the header).
void test_ladder() {
  namespace helion = llm::helion_attention;
  const char* path = std::getenv("MG_HELION_ATTN");
  if (!path || !*path) {
    CHECK(false, "ladder: MG_HELION_ATTN not set");
    return;
  }
  helion::install_from_env();
  const auto hook = seq::attention_override();
  const auto index = helion::load_index(path);
  using Kind = seq::AttentionCall::Kind;
  struct Case {
    Kind kind;
    int slots, position, rows;
    bool split;
  };
  const int H = 32, G = 2, D = 128, window = 2048;
  // Below each rung: full calls of one row less whose padded rows end at the
  // buffer's end, or would pass it by a row (slid back), and of two rows less
  // slid back by a row (zero rows on both sides); sliding calls of one row
  // less in a wrapped ring. Then full calls with more rows than the largest
  // rung: split, one ending at the buffer's end.
  std::vector<Case> pool;
  for (const auto& [kind, slots] : std::vector<std::pair<Kind, int>>{
           {Kind::Full, 2048}, {Kind::Full, 8192}, {Kind::SWA, 2559}}) {
    const auto rungs = index->rungs.find(
        {kind == Kind::SWA ? 1 : 0, H, G, D, slots, /*bfloat16*/ 2});
    if (rungs == index->rungs.end()) {
      CHECK(false, "ladder: no rungs at %d slots", slots);
      continue;
    }
    for (const int rung : rungs->second) {
      if (kind == Kind::Full && rung > 1) {
        pool.push_back({kind, slots, slots - rung, rung - 1, false});
        pool.push_back({kind, slots, slots - rung + 1, rung - 1, false});
        if (rung > 2) {
          pool.push_back({kind, slots, slots - rung + 1, rung - 2, false});
        }
      } else if (kind == Kind::SWA && rung > 1) {
        pool.push_back({kind, slots, 3000 + rung, rung - 1, false});
      }
    }
    const int top = rungs->second.back();
    if (kind == Kind::Full) {
      pool.push_back({kind, slots, slots - top - 188, top + 188, true});
      pool.push_back({kind, slots, 100, 2 * top + 37, true});
    }
  }
  const float scale = 0.34206289052963257f;
  const auto s = mx::default_stream(mx::Device::gpu);
  mx::random::seed(7);
  auto normal = [&](mx::Shape shape) {
    return mx::astype(
        mx::random::normal(shape, mx::float32, std::nullopt, s),
        mx::bfloat16,
        s);
  };
  int padded = 0, split = 0, forced = 0, exact = 0, sentinel_checked = 0;
  // A plan's output, checked: every element written (NaN and two sentinels as
  // the kernels' initial outputs), unchanged when every key and value the
  // call's rows must not read changes (and row 0 changed by its oldest key),
  // each part's rows unchanged when the keys and values of the call's later
  // rows change, and within 1.1x MLX's attention's error against float64 on
  // rows 0, T/2, T-1 and each part's first and last row, every head.
  auto check = [&](const helion::Plan& plan,
                   const seq::AttentionCall& call,
                   const Case& c,
                   const std::string& tag) {
    const int T = c.rows, live = c.position + T;
    const auto out = helion::attend(plan, call);
    mx::eval(out);
    std::vector<mx::array> inits;
    bool sentinel = false;
    for (const float init :
         {std::numeric_limits<float>::quiet_NaN(), -77.0f, 77.0f}) {
      std::vector<helion::Entry> entries;
      entries.reserve(plan.size());
      helion::Plan initialized;
      for (const auto& part : plan) {
        auto entry = *part.entry;
        if (!entry.partial.init_value) {
          entry.partial.init_value = init;
          sentinel = true;
        }
        if (entry.combine && !entry.combine->init_value) {
          entry.combine->init_value = init;
          sentinel = true;
        }
        entries.push_back(std::move(entry));
        auto run = part;
        run.entry = &entries.back();
        initialized.push_back(run);
      }
      inits.push_back(helion::attend(initialized, call));
      mx::eval(inits.back());
    }
    sentinel_checked += sentinel;
    CHECK(
        !mx::any(mx::isnan(inits[0], s), s).item<bool>(),
        "ladder: %s: NaN with NaN-filled outputs",
        tag.c_str());
    CHECK(
        bitwise_equal(inits[1], out, s) && bitwise_equal(inits[2], out, s),
        "ladder: %s: an output element depends on the initial value",
        tag.c_str());
    const int lo =
        c.kind == Kind::SWA ? std::max(0, c.position - window + 1) : 0;
    std::vector<uint8_t> read(c.slots, 0);
    for (int p = lo; p < live; ++p) {
      read[p % c.slots] = 1;
    }
    auto changed = [&](const std::vector<uint8_t>& keep) {
      const auto m = mx::reshape(
          mx::array(keep.begin(), {c.slots}, mx::bool_), {1, 1, c.slots, 1}, s);
      const auto k2 = mx::where(m, call.k, normal({1, G, c.slots, D}), s);
      const auto v2 = mx::where(m, call.v, normal({1, G, c.slots, D}), s);
      const seq::AttentionCall other{
          call.kind, call.q, k2, v2, c.position, call.window, scale, s};
      auto r = helion::attend(plan, other);
      mx::eval(r);
      return r;
    };
    CHECK(
        bitwise_equal(changed(read), out, s),
        "ladder: %s: a row read a key it must not",
        tag.c_str());
    std::vector<uint8_t> all_but_oldest(c.slots, 1);
    all_but_oldest[lo % c.slots] = 0;
    auto row0 = [&](const mx::array& x) {
      return mx::slice(x, {0, 0, 0, 0}, {1, H, 1, D}, s);
    };
    CHECK(
        !bitwise_equal(row0(changed(all_but_oldest)), row0(out), s),
        "ladder: %s: row 0 ignores its oldest key",
        tag.c_str());
    std::vector<int> sampled{0, T / 2, T - 1};
    int done = 0;
    for (const auto& part : plan) {
      if (plan.size() > 1) {
        std::vector<uint8_t> keep(c.slots, 1);
        for (int p = c.position + done + part.rows; p < live; ++p) {
          keep[p % c.slots] = 0;
        }
        auto rows = [&](const mx::array& x) {
          return mx::slice(x, {0, 0, done, 0}, {1, H, done + part.rows, D}, s);
        };
        CHECK(
            bitwise_equal(rows(changed(keep)), rows(out), s),
            "ladder: %s: rows %d to %d read the call's later rows",
            tag.c_str(),
            done,
            done + part.rows - 1);
      }
      sampled.push_back(done);
      sampled.push_back(done + part.rows - 1);
      done += part.rows;
    }
    std::sort(sampled.begin(), sampled.end());
    sampled.erase(std::unique(sampled.begin(), sampled.end()), sampled.end());
    const auto slots = mx::remainder(
        mx::arange(lo, live, mx::int32, s), mx::array(c.slots, mx::int32), s);
    const auto mlx = mx::fast::scaled_dot_product_attention(
        call.q,
        mx::take(call.k, slots, 2, s),
        mx::take(call.v, slots, 2, s),
        scale,
        c.kind == Kind::SWA ? window : -1,
        "causal",
        std::nullopt,
        std::nullopt,
        false,
        s);
    const auto hq = host_floats(call.q, s), hk = host_floats(call.k, s),
               hv = host_floats(call.v, s), hout = host_floats(out, s),
               hmlx = host_floats(mlx, s);
    std::vector<double> ref;
    std::vector<size_t> at;
    for (const int t : sampled) {
      const int p = c.position + t;
      const int first = c.kind == Kind::SWA ? std::max(0, p - window + 1) : 0;
      for (int h = 0; h < H; ++h) {
        const int g = h / (H / G);
        std::vector<double> w(p - first + 1);
        double top = -std::numeric_limits<double>::infinity(), sum = 0;
        for (int key = first; key <= p; ++key) {
          const size_t kb =
              (static_cast<size_t>(g) * c.slots + key % c.slots) * D;
          double dot = 0;
          for (int d = 0; d < D; ++d) {
            dot += double(hq[(static_cast<size_t>(h) * T + t) * D + d]) *
                hk[kb + d];
          }
          w[key - first] = dot * scale;
          top = std::max(top, w[key - first]);
        }
        for (auto& x : w) {
          x = std::exp(x - top);
          sum += x;
        }
        for (int d = 0; d < D; ++d) {
          double acc = 0;
          for (int key = first; key <= p; ++key) {
            acc += w[key - first] *
                hv[(static_cast<size_t>(g) * c.slots + key % c.slots) * D + d];
          }
          ref.push_back(acc / sum);
          at.push_back((static_cast<size_t>(h) * T + t) * D + d);
        }
      }
    }
    const auto ours = error_of(hout, ref, at), theirs = error_of(hmlx, ref, at);
    const double ratio = ours.relative / std::max(theirs.relative, 1e-12);
    std::string parts;
    for (const auto& part : plan) {
      parts += (parts.empty() ? "" : " ") + std::to_string(part.rows);
      if (part.padded > part.rows) {
        parts += "->" + std::to_string(part.padded);
      }
      if (part.offset > 0) {
        parts += " (" + std::to_string(part.offset) + " in front)";
      }
    }
    std::printf(
        "ladder: %s: %s slots %d live %d rows %d as %s: error %.3g "
        "(%.1f ulp), MLX %.3g, ratio %.3f\n",
        tag.c_str(),
        c.kind == Kind::SWA ? "swa" : "full",
        c.slots,
        live,
        T,
        parts.c_str(),
        ours.relative,
        ours.ulps,
        theirs.relative,
        ratio);
    CHECK(
        ratio <= 1.1 && (ours.ulps <= 4 || ratio <= 1.001),
        "ladder: %s: error ratio %.3f vs MLX's attention (%.1f ulp)",
        tag.c_str(),
        ratio,
        ours.ulps);
    return out;
  };
  for (size_t n = 0; n < pool.size(); ++n) {
    const auto& c = pool[n];
    const int T = c.rows;
    const std::string tag = "case " + std::to_string(n);
    const auto q = normal({1, H, T, D});
    const auto k = normal({1, G, c.slots, D});
    const auto v = normal({1, G, c.slots, D});
    mx::eval({q, k, v});
    const seq::AttentionCall call{
        c.kind,
        q,
        k,
        v,
        c.position,
        c.kind == Kind::SWA ? window : 0,
        scale,
        s};
    const auto plan = helion::find_entry(*index, call);
    const auto served = hook ? (*hook)(call) : std::nullopt;
    if (plan.size() == 1 && plan[0].padded == T) {
      ++exact;
      continue;
    }
    if (plan.empty() || !served || c.split != (plan.size() > 1)) {
      CHECK(
          false,
          "ladder: %s (%s, slots %d, live %d, rows %d): %s instead of %s",
          tag.c_str(),
          c.kind == Kind::SWA ? "swa" : "full",
          c.slots,
          c.position + T,
          T,
          plan.empty()          ? "declined"
              : plan.size() > 1 ? "split"
                                : "padded",
          c.split ? "a split" : "padding");
      continue;
    }
    const auto out = check(plan, call, c, tag);
    CHECK(
        bitwise_equal(out, *served, s),
        "ladder: %s: hook differs",
        tag.c_str());
    if (c.split) {
      ++split;
      continue;
    }
    ++padded;
    const int rows = plan[0].padded, offset = plan[0].offset;
    CHECK(
        offset ==
            (c.kind == Kind::Full ? std::max(0, c.position + rows - c.slots)
                                  : 0),
        "ladder: %s: %d rows in front",
        tag.c_str(),
        offset);
    // The same entry over a call whose extra rows hold real queries.
    const auto q_full = mx::concatenate(
        {normal({1, H, offset, D}), q, normal({1, H, rows - offset - T, D})},
        2,
        s);
    const seq::AttentionCall full_call{
        call.kind, q_full, k, v, c.position - offset, call.window, scale, s};
    const auto full = mx::slice(
        helion::attend(*plan[0].entry, full_call, rows),
        {0, 0, offset, 0},
        {1, H, offset + T, D},
        s);
    mx::eval(full);
    CHECK(
        bitwise_equal(full, out, s),
        "ladder: %s: rows differ from the entry over real extra rows",
        tag.c_str());
    // The same call split, though one part takes it, passes the same checks.
    const auto parts = helion::split(*index, call);
    if (parts.size() > 1) {
      check(parts, call, c, tag + " split");
      ++forced;
    }
  }
  std::printf(
      "ladder: %d padded and %d split calls checked, %d padded calls also "
      "split (%d with sentinels), %d exact, %d failures\n",
      padded,
      split,
      forced,
      sentinel_checked,
      exact,
      failures);
}

// n concurrent streams of different lengths: each prefills alone, then they
// decode together, a few steps only every other stream, then all again.
Record run_streams(
    llm::MuseGlimmerMLXExecutor& executor,
    const std::vector<batching::Token>& text,
    int n,
    bool gpu,
    bool batched,
    const std::shared_ptr<const seq::BatchedAttentionOverride>& hook,
    bool decline_odd = false) {
  executor.configure_gpu_steps(gpu);
  seq::set_batched_attention_override(
      batched && hook ? *hook : seq::BatchedAttentionOverride());
  if (batched && hook && decline_odd) {
    // Declined calls run per call, after every row's staged write.
    seq::set_batched_attention_override(
        [hook](const std::vector<seq::AttentionCall>& calls) {
          auto results = (*hook)(calls);
          for (size_t i = 1; i < results.size(); i += 2) {
            results[i].reset();
          }
          return results;
        });
  }
  Record record;
  std::vector<batching::SessionId> sids;
  std::vector<uint64_t> last(n);
  std::vector<int> pos(n);
  batching::SamplingParams greedy;
  const size_t width = executor.preferred_batch_tokens();
  auto run = [&](std::vector<batching::Input> inputs) {
    batching::BatchInput batch{std::move(inputs)};
    batching::BatchOutput out;
    CHECK(
        executor.execute(batch, out),
        "streams: batch %zu failed",
        record.tokens.size());
    std::vector<uint64_t> tokens;
    for (size_t i = 0; i < batch.inputs.size(); ++i) {
      if (out.outputs[i]) {
        tokens.push_back(out.outputs[i]->tokens.front());
      }
    }
    record.tokens.push_back(tokens);
    return tokens;
  };
  for (int i = 0; i < n; ++i) {
    const auto sid = *executor.open_session();
    executor.set_sampling(sid, greedy, i + 1);
    sids.push_back(sid);
    const size_t length = 200 + 97 * static_cast<size_t>(i);
    auto prompt = std::make_shared<const std::vector<batching::Token>>(
        text.begin(), text.begin() + length);
    for (size_t at = 0; at < length; at += width) {
      const size_t count = std::min(width, length - at);
      const auto t =
          run({prefill_input(sid, prompt, at, count, at + count == length)});
      if (at + count == length) {
        last[i] = t[0];
      }
    }
    pos[i] = static_cast<int>(length);
  }
  auto decode = [&](const std::vector<int>& which) {
    std::vector<batching::Input> inputs;
    for (const int i : which) {
      inputs.push_back(decode_input(sids[i], last[i], pos[i]));
    }
    const auto t = run(std::move(inputs));
    for (size_t k = 0; k < which.size() && k < t.size(); ++k) {
      last[which[k]] = t[k];
      ++pos[which[k]];
    }
  };
  std::vector<int> every(n), alternate;
  for (int i = 0; i < n; ++i) {
    every[i] = i;
    if (i % 2 == 0) {
      alternate.push_back(i);
    }
  }
  for (int step = 0; step < 10; ++step) {
    decode(every);
  }
  for (int step = 0; step < 3; ++step) {
    decode(alternate);
  }
  for (int step = 0; step < 3; ++step) {
    decode(every);
  }
  for (const auto sid : sids) {
    executor.close_session(sid);
  }
  seq::set_batched_attention_override(
      hook ? *hook : seq::BatchedAttentionOverride());
  return record;
}

void compare_tokens(const Record& base, const Record& other, const char* name) {
  int mismatched = 0;
  CHECK(base.tokens.size() == other.tokens.size(), "%s: batch count", name);
  for (size_t i = 0; i < base.tokens.size() && i < other.tokens.size(); ++i) {
    if (base.tokens[i] != other.tokens[i]) {
      ++mismatched;
      CHECK(false, "%s: batch %zu tokens differ", name, i);
    }
  }
  std::printf(
      "%s: %zu batches, %d with different tokens\n",
      name,
      base.tokens.size(),
      mismatched);
}

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "--ladder") {
    test_ladder();
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures == 0 ? 0 : 1;
  }
  if (argc >= 2 && std::string(argv[1]) == "--batched-hook") {
    test_batched_hook();
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures == 0 ? 0 : 1;
  }
  test_greedy();
  if (argc < 4) {
    return failures == 0 ? 0 : 1;
  }
  llm::MuseGlimmerBackendConfig config;
  config.model_path = argv[1];
  config.max_sessions = 16;
  config.max_session_tokens = 16384;
  auto created = llm::create_muse_glimmer_backend(config);
  if (!created.ok() || !created->executor->initialize()) {
    std::fprintf(stderr, "could not load %s\n", argv[1]);
    return 2;
  }
  auto* executor =
      dynamic_cast<llm::MuseGlimmerMLXExecutor*>(created->executor.get());
  if (!executor || !executor->gpu_steps_available()) {
    std::fprintf(stderr, "GPU steps unavailable for this program\n");
    return 2;
  }
  const auto prompt_a = read_tokens(argv[2]);
  const auto prompt_b = read_tokens(argv[3]);
  const auto stock = run_script(*executor, prompt_a, prompt_b, false);
  const auto gpu = run_script(*executor, prompt_a, prompt_b, true);
  const auto stock2 = run_script(*executor, prompt_a, prompt_b, false);
  compare(stock, stock2, "stock again");
  compare(stock, gpu, "gpu steps");
  if (argc >= 5) {
    const auto text = read_tokens(argv[4]);
    if (text.size() < 1800) {
      std::fprintf(stderr, "%s: need at least 1800 tokens\n", argv[4]);
      return 2;
    }
    const auto hook = seq::batched_attention_override();
    if (!hook) {
      std::fprintf(
          stderr,
          "streams: no batched attention override (set MG_HELION_ATTN)\n");
    }
    for (const int n : {1, 2, 4, 8, 16}) {
      const auto base = run_streams(*executor, text, n, false, false, hook);
      const auto a = run_streams(*executor, text, n, true, false, hook);
      const std::string tag = "streams n=" + std::to_string(n);
      compare_tokens(base, a, (tag + " gpu steps").c_str());
      if (hook) {
        const auto c = run_streams(*executor, text, n, true, true, hook);
        const auto c_stock = run_streams(*executor, text, n, false, true, hook);
        const auto c_mixed =
            run_streams(*executor, text, n, true, true, hook, true);
        compare_tokens(
            base, c, (tag + " gpu steps + batched attention").c_str());
        compare_tokens(
            base, c_stock, (tag + " stock path + batched attention").c_str());
        compare_tokens(
            base,
            c_mixed,
            (tag + " gpu steps + batched attention, every other call declined")
                .c_str());
      }
    }
  }
  std::printf("tokens of the stock run:");
  for (const auto& t : stock.tokens) {
    for (auto v : t) {
      std::printf(" %llu", static_cast<unsigned long long>(v));
    }
  }
  std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
  return failures == 0 ? 0 : 1;
}
