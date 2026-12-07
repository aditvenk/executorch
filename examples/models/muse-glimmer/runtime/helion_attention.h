/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Helion attention kernels for the MLX caches' full and sliding-window
// attention (backends/mlx/runtime/MLXAttentionOverride.h). MG_HELION_ATTN names
// an index of captured kernels; a call then runs them (a partial kernel per key
// chunk, then a combine) wherever an entry matches its kind, rows, heads, KV
// heads, head dim, buffer slots, KV dtype, window, scale and live-key range,
// and MLX's attention everywhere else.
//
// Index: {"window", "kernels": [{"kind": "full"|"swa", "rows", "heads",
// "kv_heads", "head_dim", "slots", "kv_dtype": "float16"|"bfloat16"|"float32",
// "scale", "window", "min_live", "max_live", "partial": spec, "combine":
// spec|null}]}, spec paths relative to the index; specs are MLX metal_kernel
// records (name, source, header, input_names, output_names, output_shapes,
// output_dtypes, grid, threadgroup, optional init_value and atomic_outputs).
// A sliding-window kernel's window is its entry's "window", else the index's;
// an entry with neither is not used. Partial inputs: q [G, H/G*T, D],
// k, v [G, S, D], pos int64 [T], like (q); its outputs, by name: out, or o and
// lse for the combine, which may also read o and lse and whose output is out.
// Flat storage grows its buffer as the sequence does, so an index holds an
// entry per buffer size S; a call whose S has none runs MLX's attention. When
// several entries match, the last one wins.
//
// The batched hook takes one layer's decode calls of a step together: every
// partial after every call's K/V write, q copy and positions, then every
// combine after every partial, so the partials (and the combines) are encoded
// together and run concurrently. Same kernels on the same inputs as the
// per-call hook. MG_BATCHED_ATTN=0 leaves it out.

#include <executorch/backends/mlx/runtime/MLXAttentionOverride.h>

#include <mlx/fast.h>
#include <mlx/ops.h>
#include <mlx/transforms.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace executorch::extension::llm::helion_attention {

namespace mx = ::mlx::core;

using ::executorch::backends::mlx::sequence::AttentionCall;
using ::executorch::backends::mlx::sequence::set_attention_override;
using ::executorch::backends::mlx::sequence::set_batched_attention_override;

// A call's arrays, in the order a spec's inputs name them.
enum Arg { kPos, kQ, kK, kV, kO, kLse, kArgs };

inline Arg arg_of(const std::string& name) {
  static const std::map<std::string, Arg> table{
      {"pos", kPos},
      {"q", kQ},
      {"k", kK},
      {"v", kV},
      {"o", kO},
      {"lse", kLse},
      {"like", kQ}};
  const auto it = table.find(name);
  if (it == table.end()) {
    throw std::runtime_error("helion attention: unknown input " + name);
  }
  return it->second;
}

struct Spec {
  mx::fast::CustomKernelFunction fn;
  std::vector<Arg> inputs;
  std::vector<std::string> outputs;
  std::vector<mx::Shape> shapes;
  std::vector<mx::Dtype> dtypes;
  std::tuple<int, int, int> grid;
  std::tuple<int, int, int> threadgroup;
  // Every output starts at this value (e.g. a grid barrier's phase counters).
  std::optional<float> init_value;
};

// The index of the spec's output with this name.
inline size_t output_index(const Spec& spec, const char* name) {
  const auto it = std::find(spec.outputs.begin(), spec.outputs.end(), name);
  if (it == spec.outputs.end()) {
    throw std::runtime_error(
        std::string("helion attention: a kernel lacks the output ") + name);
  }
  return static_cast<size_t>(it - spec.outputs.begin());
}

struct Entry {
  Spec partial;
  std::optional<Spec> combine;
  int min_live = 0;
  int max_live = std::numeric_limits<int>::max();
  double scale = 0;
  // A sliding-window kernel's window; unset for full attention.
  std::optional<int> window;
  // Output indices: the partial's out (no combine), o and lse; the combine's
  // out.
  size_t out = 0, o = 0, lse = 0, combine_out = 0;
};

// kind (0 full, 1 sliding), rows, heads, kv heads, head dim, buffer slots,
// KV storage dtype (0 float16, 1 float32, 2 bfloat16)
using Key = std::tuple<int, int, int, int, int, int, int>;

inline int dtype_code(mx::Dtype d) {
  return d == mx::float16 ? 0
      : d == mx::float32  ? 1
      : d == mx::bfloat16 ? 2
                          : -1;
}

inline mx::Dtype dtype_of(const std::string& name) {
  static const std::map<std::string, mx::Dtype> table{
      {"float16", mx::float16},
      {"float32", mx::float32},
      {"bfloat16", mx::bfloat16},
      {"int64", mx::int64},
      {"int32", mx::int32}};
  const auto it = table.find(name);
  if (it == table.end()) {
    throw std::runtime_error("helion attention: unknown dtype " + name);
  }
  return it->second;
}

inline nlohmann::json read_json(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("helion attention: cannot read " + path);
  }
  return nlohmann::json::parse(file);
}

// A combine may read the partial's outputs; a partial only the call's arrays.
inline Spec load_spec(const std::string& path, bool combine) {
  const auto j = read_json(path);
  Spec spec{
      mx::fast::metal_kernel(
          j.at("name"),
          j.at("input_names").get<std::vector<std::string>>(),
          j.at("output_names").get<std::vector<std::string>>(),
          j.at("source"),
          j.value("header", std::string{}),
          true,
          j.value("atomic_outputs", false)),
      {},
      {},
      {},
      {},
      {},
      {}};
  spec.outputs = j.at("output_names").get<std::vector<std::string>>();
  if (j.contains("init_value") && !j.at("init_value").is_null()) {
    spec.init_value = j.at("init_value").get<float>();
  }
  for (const auto& name : j.at("input_names")) {
    const Arg arg = arg_of(name.get<std::string>());
    if (!combine && (arg == kO || arg == kLse)) {
      throw std::runtime_error(
          "helion attention: a partial cannot read " + name.get<std::string>() +
          " (" + path + ")");
    }
    spec.inputs.push_back(arg);
  }
  for (const auto& shape : j.at("output_shapes")) {
    const auto dims = shape.get<std::vector<int>>();
    spec.shapes.emplace_back(dims.begin(), dims.end());
  }
  for (const auto& dtype : j.at("output_dtypes")) {
    spec.dtypes.push_back(dtype_of(dtype));
  }
  if (spec.shapes.empty() || spec.shapes.size() != spec.dtypes.size() ||
      spec.shapes.size() != j.at("output_names").size()) {
    throw std::runtime_error(
        "helion attention: output names, shapes and dtypes differ (" + path +
        ")");
  }
  const auto g = j.at("grid").get<std::vector<int>>();
  const auto t = j.at("threadgroup").get<std::vector<int>>();
  spec.grid = {g.at(0), g.at(1), g.at(2)};
  spec.threadgroup = {t.at(0), t.at(1), t.at(2)};
  return spec;
}

inline std::vector<mx::array> run(
    const Spec& spec,
    const std::array<std::optional<mx::array>, kArgs>& arrays,
    mx::StreamOrDevice s) {
  std::vector<mx::array> inputs;
  inputs.reserve(spec.inputs.size());
  for (const Arg a : spec.inputs) {
    inputs.push_back(*arrays[a]);
  }
  return spec.fn(
      inputs,
      spec.shapes,
      spec.dtypes,
      spec.grid,
      spec.threadgroup,
      {},
      spec.init_value,
      false,
      s);
}

using Table = std::map<Key, std::vector<Entry>>;

// The call's entry, or nullptr (MLX's attention). Prints one line per distinct
// call shape and chosen entry.
inline const Entry* find_entry(const Table& table, const AttentionCall& c) {
  const int T = c.q.shape(2), H = c.q.shape(1), D = c.q.shape(3);
  const int G = c.k.shape(1), S = c.k.shape(2);
  const int kind = c.kind == AttentionCall::Kind::SWA ? 1 : 0;
  const int kv = dtype_code(c.k.dtype());
  const Key key{kind, T, H, G, D, S, kv};
  const int live = c.position + T;
  const Entry* entry = nullptr;
  if (c.q.dtype() == c.k.dtype()) {
    if (const auto it = table.find(key); it != table.end()) {
      for (const auto& e : it->second) {
        const bool scale_ok = std::abs(e.scale - c.scale) <=
            1e-6 * std::max(1.0, std::abs(e.scale));
        const bool window_ok = !e.window || *e.window == c.window;
        if (scale_ok && window_ok && e.min_live <= live && live < e.max_live) {
          entry = &e;
        }
      }
    }
  }
  // Calls are serialized by the MLX graph lock, so this needs no lock of its
  // own.
  static std::set<std::pair<Key, const Entry*>> announced;
  if (announced.insert({key, entry}).second) {
    std::fprintf(
        stderr,
        "HELION_ATTN: %s rows=%d heads=%d kv_heads=%d head_dim=%d slots=%d "
        "kv=%d live=%d window=%d: %s\n",
        kind == 1 ? "swa" : "full",
        T,
        H,
        G,
        D,
        S,
        kv,
        live,
        c.window,
        entry ? "Helion" : "MLX");
  }
  return entry;
}

// Installs the hooks from MG_HELION_ATTN, if set. Throws on a malformed index.
inline void install_from_env() {
  const char* index_path = std::getenv("MG_HELION_ATTN");
  if (!index_path || !*index_path) {
    return;
  }
  const std::string index(index_path);
  const std::string dir = index.substr(0, index.find_last_of('/') + 1);
  const auto j = read_json(index);
  auto table = std::make_shared<Table>();
  const std::optional<int> index_window = j.contains("window")
      ? std::optional<int>(j.at("window").get<int>())
      : std::nullopt;
  int without_window = 0;
  for (const auto& e : j.at("kernels")) {
    const auto kind = e.at("kind").get<std::string>();
    if (kind != "full" && kind != "swa") {
      throw std::runtime_error("helion attention: unknown kind " + kind);
    }
    const Key key{
        kind == "swa" ? 1 : 0,
        e.at("rows"),
        e.at("heads"),
        e.at("kv_heads"),
        e.at("head_dim"),
        e.at("slots"),
        dtype_code(dtype_of(e.value("kv_dtype", std::string("float16"))))};
    Entry entry{
        load_spec(dir + e.at("partial").get<std::string>(), false),
        e.contains("combine") && !e.at("combine").is_null()
            ? std::optional<Spec>(
                  load_spec(dir + e.at("combine").get<std::string>(), true))
            : std::nullopt,
        e.value("min_live", 0),
        e.value("max_live", std::numeric_limits<int>::max()),
        e.at("scale").get<double>()};
    if (entry.combine) {
      entry.o = output_index(entry.partial, "o");
      entry.lse = output_index(entry.partial, "lse");
      entry.combine_out = output_index(*entry.combine, "out");
    } else {
      entry.out = output_index(entry.partial, "out");
    }
    // The window is part of a sliding-window kernel, and the slot count alone
    // does not determine it (slots = window + max write - 1).
    if (kind == "swa") {
      entry.window = e.contains("window")
          ? std::optional<int>(e.at("window").get<int>())
          : index_window;
      if (!entry.window) {
        ++without_window;
        continue;
      }
    }
    (*table)[key].push_back(std::move(entry));
  }
  std::fprintf(
      stderr, "HELION_ATTN: %zu keys from %s\n", table->size(), index_path);
  if (without_window) {
    std::fprintf(
        stderr,
        "HELION_ATTN: WARNING: %d sliding-window entries of %s have no window "
        "and are not used; MLX's attention runs instead. Give the index its "
        "window (Muse Glimmer: \"window\": 2048 at the top level).\n",
        without_window,
        index_path);
  }
  set_attention_override(
      [table](const AttentionCall& c) -> std::optional<mx::array> {
        const Entry* entry = find_entry(*table, c);
        if (!entry) {
          return std::nullopt;
        }
        const int T = c.q.shape(2), H = c.q.shape(1), D = c.q.shape(3);
        const int G = c.k.shape(1), S = c.k.shape(2);
        // The rows' positions, shared by every layer of one step.
        static thread_local int last_position = -1, last_rows = -1;
        static thread_local std::optional<mx::array> positions;
        if (c.position != last_position || T != last_rows || !positions) {
          positions =
              mx::arange(c.position, c.position + T, mx::int64, c.stream);
          last_position = c.position;
          last_rows = T;
        }
        std::array<std::optional<mx::array>, kArgs> arrays{
            *positions,
            mx::reshape(c.q, {G, H / G * T, D}, c.stream),
            mx::reshape(c.k, {G, S, D}, c.stream),
            mx::reshape(c.v, {G, S, D}, c.stream),
            std::nullopt,
            std::nullopt};
        const auto partial = run(entry->partial, arrays, c.stream);
        if (!entry->combine) {
          return mx::reshape(partial.at(entry->out), {1, H, T, D}, c.stream);
        }
        arrays[kO] = partial.at(entry->o);
        arrays[kLse] = partial.at(entry->lse);
        const auto out = run(*entry->combine, arrays, c.stream);
        return mx::reshape(out.at(entry->combine_out), {1, H, T, D}, c.stream);
      });
  const char* batched = std::getenv("MG_BATCHED_ATTN");
  if (batched && std::string(batched) == "0") {
    set_batched_attention_override(nullptr);
    return;
  }
  set_batched_attention_override(
      [table](const std::vector<AttentionCall>& calls)
          -> std::vector<std::optional<mx::array>> {
        std::vector<std::optional<mx::array>> results(calls.size());
        struct Taken {
          size_t index;
          const Entry* entry;
          std::array<std::optional<mx::array>, kArgs> arrays;
        };
        std::vector<Taken> taken;
        taken.reserve(calls.size());
        // Every taken call's q copy, K/V and positions.
        std::vector<mx::array> staged;
        staged.reserve(4 * calls.size());
        // Positions per (first position, rows), shared by the layers of a
        // step. Calls are serialized by the MLX graph lock, so it needs no
        // lock of its own. Never destroyed: MLX may be gone at exit.
        static auto& positions =
            *new std::map<std::pair<int, int>, mx::array>();
        for (size_t i = 0; i < calls.size(); ++i) {
          const auto& c = calls[i];
          // Declined calls run per call (attention_override(), then the
          // policy).
          const Entry* entry = find_entry(*table, c);
          if (!entry) {
            continue;
          }
          const int T = c.q.shape(2), H = c.q.shape(1), D = c.q.shape(3);
          const int G = c.k.shape(1), S = c.k.shape(2);
          if (positions.size() > 256) {
            positions.clear();
          }
          auto pos = positions.find({c.position, T});
          if (pos == positions.end()) {
            pos = positions
                      .emplace(
                          std::make_pair(c.position, T),
                          mx::arange(
                              c.position, c.position + T, mx::int64, c.stream))
                      .first;
          }
          // q is a strided token slice: copy it here, as a graph node, rather
          // than inside the partial, so the copy goes with the writes.
          Taken t{
              i,
              entry,
              {pos->second,
               mx::contiguous(
                   mx::reshape(c.q, {G, H / G * T, D}, c.stream),
                   false,
                   c.stream),
               mx::reshape(c.k, {G, S, D}, c.stream),
               mx::reshape(c.v, {G, S, D}, c.stream),
               std::nullopt,
               std::nullopt}};
          for (const Arg a : {kQ, kK, kV, kPos}) {
            staged.push_back(*t.arrays[a]);
          }
          taken.push_back(std::move(t));
        }
        if (taken.empty()) {
          return results;
        }
        std::vector<std::vector<mx::array>> partials;
        std::vector<mx::array> partial_outputs;
        partials.reserve(taken.size());
        for (auto& t : taken) {
          const auto inputs = mx::depends(
              {*t.arrays[kQ], *t.arrays[kK], *t.arrays[kV], *t.arrays[kPos]},
              staged);
          t.arrays[kQ] = inputs[0];
          t.arrays[kK] = inputs[1];
          t.arrays[kV] = inputs[2];
          t.arrays[kPos] = inputs[3];
          partials.push_back(
              run(t.entry->partial, t.arrays, calls[t.index].stream));
          partial_outputs.insert(
              partial_outputs.end(),
              partials.back().begin(),
              partials.back().end());
        }
        for (size_t k = 0; k < taken.size(); ++k) {
          auto& t = taken[k];
          const auto& c = calls[t.index];
          const mx::Shape shape{1, c.q.shape(1), c.q.shape(2), c.q.shape(3)};
          if (!t.entry->combine) {
            results[t.index] =
                mx::reshape(partials[k].at(t.entry->out), shape, c.stream);
            continue;
          }
          const auto inputs = mx::depends(
              {partials[k].at(t.entry->o), partials[k].at(t.entry->lse)},
              partial_outputs);
          t.arrays[kO] = inputs[0];
          t.arrays[kLse] = inputs[1];
          const auto out = run(*t.entry->combine, t.arrays, c.stream);
          results[t.index] =
              mx::reshape(out.at(t.entry->combine_out), shape, c.stream);
        }
        return results;
      });
}

} // namespace executorch::extension::llm::helion_attention
