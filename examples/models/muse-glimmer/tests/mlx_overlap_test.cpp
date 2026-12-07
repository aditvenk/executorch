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

#include <executorch/backends/mlx/runtime/MLXAttentionOverride.h>
#include <executorch/examples/models/muse-glimmer/runtime/backend_factory.h>
#include <executorch/examples/models/muse-glimmer/runtime/helion_attention.h>
#include <executorch/examples/models/muse-glimmer/runtime/mlx_executor.h>
#include <executorch/examples/models/muse-glimmer/runtime/mlx_greedy.h>
#include <executorch/extension/llm/batching/executor_utils.h>
#include <executorch/extension/llm/sampler/sampler.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>

#include <cmath>
#include <cstdio>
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
  int compared = 0, declined = 0;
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
      CHECK(
          per_call[i].has_value() == together[i].has_value(),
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
      "batched hook: %d calls bitwise compared, %d declined by both, %d failures\n",
      compared,
      declined,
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
