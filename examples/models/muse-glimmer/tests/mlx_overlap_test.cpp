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

#include <executorch/examples/models/muse-glimmer/runtime/backend_factory.h>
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
#include <random>
#include <string>
#include <vector>

namespace llm = executorch::extension::llm;
namespace batching = executorch::extension::llm::batching;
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

int main(int argc, char** argv) {
  test_greedy();
  if (argc < 4) {
    return failures == 0 ? 0 : 1;
  }
  llm::MuseGlimmerBackendConfig config;
  config.model_path = argv[1];
  config.max_sessions = 2;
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
  std::printf("tokens of the stock run:");
  for (const auto& t : stock.tokens) {
    for (auto v : t) {
      std::printf(" %llu", static_cast<unsigned long long>(v));
    }
  }
  std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
  return failures == 0 ? 0 : 1;
}
