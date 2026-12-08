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
// "scale", "window", "min_live", "max_live", "ladder", "partial": spec,
// "combine": spec|null}]}, spec paths relative to the index; specs are MLX
// metal_kernel records (name, source, header, input_names, output_names,
// output_shapes, output_dtypes, grid, threadgroup, optional init_value and
// atomic_outputs).
// A sliding-window kernel's window is its entry's "window", else the index's;
// an entry with neither is not used. Partial inputs: q [G, H/G*T, D],
// k, v [G, S, D], pos int64 [T], like (q); its outputs, by name: out, or o and
// lse for the combine, which may also read o and lse and whose output is out.
// Flat storage grows its buffer as the sequence does, so an index holds an
// entry per buffer size S; a call whose S has none runs MLX's attention. When
// several entries match, the last one wins.
//
// T-ladder: a call no entry takes runs, if it can, the entry of the smallest
// larger row count T' among the entries marked "ladder": true that takes the
// padded call. q is zero-padded to T' rows, which follow the call's rows (live
// = position + T'), and the extra rows' outputs are dropped; the kernels write
// no K/V. A full call whose extra rows would pass its buffer's end slides back
// instead: the padded rows end at the buffer's end, the extra rows in front of
// the call's rows are earlier positions, whose K/V is written. Sliding-window
// attention needs T' <= slots - window + 1. A ladder kernel promises what
// makes that exact: rows independent of each other, causal masking from pos,
// and sliding-window slots placed relative to the last row's position, so the
// extra rows stay hidden from the call's rows and every key those read lies
// among the slots the kernel places.
//
// Split: a call no single entry takes (more rows than the largest rung, or a
// gap in the rungs' live ranges), in a shape with rungs, runs as consecutive
// parts from the front, each the most rows one entry (exact, or a rung padding
// them) takes from where the previous part ended, on those rows from their own
// position; at most ceil(T / largest rung) + 1 parts, else MLX's attention.
// Every row's K/V is written before a call attends. A full row reads only keys
// up to its own position, so the later rows' keys a part's kernel finds in the
// buffer are masked, as the stale keys a rewound or cloned buffer holds past
// live are for any call. A sliding-window ring holds the call's last slots
// positions, and T <= slots - window + 1 keeps every key a part's rows read
// among them: slots the call's later rows overwrote read as positions older
// than any part row's window. MG_HELION_LADDER=0 leaves padding and splitting
// out.
//
// The batched hook takes one layer's decode calls of a step together: every
// partial after every call's K/V write, q copy and positions, then every
// combine after every partial, so the partials (and the combines) are encoded
// together and run concurrently. Same kernels on the same inputs as the
// per-call hook; padded and split calls run per call. MG_BATCHED_ATTN=0
// leaves it out.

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
  // Whether the T-ladder may pad calls with fewer rows to this entry.
  bool ladder = false;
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

// A key without its rows: kind, heads, kv heads, head dim, buffer slots, KV
// dtype.
using RungKey = std::tuple<int, int, int, int, int, int>;

struct Index {
  std::map<Key, std::vector<Entry>> table;
  // The rows with ladder entries per call shape, ascending: the T-ladder's
  // rungs.
  std::map<RungKey, std::vector<int>> rungs;
  // The rows with any entry per call shape, ascending: a split's part sizes.
  std::map<RungKey, std::vector<int>> sizes;
  bool ladder = true;
};

inline RungKey rung_key(const AttentionCall& c) {
  return {
      c.kind == AttentionCall::Kind::SWA ? 1 : 0,
      c.q.shape(1),
      c.k.shape(1),
      c.q.shape(3),
      c.k.shape(2),
      dtype_code(c.k.dtype())};
}

// The last entry of `key` (a ladder entry, if `rung`) that takes the call at
// `live` keys, or nullptr.
inline const Entry* entry_at(
    const Index& index,
    const Key& key,
    const AttentionCall& c,
    int live,
    bool rung = false) {
  const auto it = index.table.find(key);
  if (it == index.table.end()) {
    return nullptr;
  }
  const Entry* entry = nullptr;
  for (const auto& e : it->second) {
    const bool scale_ok =
        std::abs(e.scale - c.scale) <= 1e-6 * std::max(1.0, std::abs(e.scale));
    const bool window_ok = !e.window || *e.window == c.window;
    if (scale_ok && window_ok && e.min_live <= live && live < e.max_live &&
        (e.ladder || !rung)) {
      entry = &e;
    }
  }
  return entry;
}

// A run of an entry's kernels over `rows` of a call's rows, its query
// zero-padded to `padded` rows: `offset` rows in front of the call's rows (a
// full call slid back to end at its buffer's end), the rest after them.
struct Part {
  const Entry* entry;
  int rows, padded, offset;
};

// The part for `rows` of a call's rows from `position`: an exact entry, else
// the smallest ladder rung that takes them padded (`rungs`: the shape's).
inline std::optional<Part> part_at(
    const Index& index,
    const AttentionCall& c,
    const RungKey& shape,
    const std::vector<int>* rungs,
    int rows,
    int position) {
  const auto [kind, H, G, D, S, kv] = shape;
  const Key exact{kind, rows, H, G, D, S, kv};
  if (const Entry* e = entry_at(index, exact, c, position + rows)) {
    return Part{e, rows, rows, 0};
  }
  if (!index.ladder || !rungs) {
    return std::nullopt;
  }
  for (const int rung : *rungs) {
    if (rung <= rows) {
      continue;
    }
    if (kind == 0 ? rung > S : rung > S - c.window + 1) {
      break;
    }
    const int first = kind == 0 ? std::min(position, S - rung) : position;
    const Key padded{kind, rung, H, G, D, S, kv};
    if (const Entry* e = entry_at(index, padded, c, first + rung, true)) {
      return Part{e, rows, rung, position - first};
    }
  }
  return std::nullopt;
}

// A call's parts, in row order; none: MLX's attention.
using Plan = std::vector<Part>;

// Consecutive parts from the front, each the most rows one entry takes where
// the previous part ended, the first short of the whole call; at most
// ceil(T / largest rung) + 1 of them. Empty if they cannot cover the call or
// its shape has no rungs.
inline Plan split(const Index& index, const AttentionCall& c) {
  const int T = c.q.shape(2);
  const auto shape = rung_key(c);
  const auto rungs = index.rungs.find(shape);
  const auto sizes = index.sizes.find(shape);
  if (!index.ladder || c.q.dtype() != c.k.dtype() ||
      rungs == index.rungs.end() || sizes == index.sizes.end()) {
    return {};
  }
  const size_t most =
      (T + rungs->second.back() - 1) / rungs->second.back() + size_t{1};
  Plan plan;
  for (int done = 0; done < T;) {
    const int left = T - done, position = c.position + done;
    std::optional<Part> part;
    if (done > 0) {
      part = part_at(index, c, shape, &rungs->second, left, position);
    }
    for (auto it = sizes->second.rbegin(); it != sizes->second.rend() && !part;
         ++it) {
      if (*it < left) {
        part = part_at(index, c, shape, &rungs->second, *it, position);
      }
    }
    if (!part || plan.size() == most) {
      return {};
    }
    plan.push_back(*part);
    done += part->rows;
  }
  return plan;
}

// A call's plan: one part (exact, or padded on the T-ladder), else a split.
// Prints one line per distinct call shape and choice.
inline Plan find_entry(const Index& index, const AttentionCall& c) {
  const int T = c.q.shape(2);
  const auto shape = rung_key(c);
  const auto [kind, H, G, D, S, kv] = shape;
  const auto rungs = index.rungs.find(shape);
  Plan plan;
  if (c.q.dtype() == c.k.dtype()) {
    if (const auto part = part_at(
            index,
            c,
            shape,
            rungs == index.rungs.end() ? nullptr : &rungs->second,
            T,
            c.position)) {
      plan = {*part};
    } else {
      plan = split(index, c);
    }
  }
  // Calls are serialized by the MLX graph lock, so these need no lock of their
  // own.
  static std::set<std::pair<Key, const Entry*>> announced;
  static std::set<std::pair<Key, std::vector<std::pair<const Entry*, int>>>>
      announced_parts;
  const Key key{kind, T, H, G, D, S, kv};
  bool first;
  if (plan.size() == 1 && plan[0].padded == T) {
    first = announced.insert({key, plan[0].entry}).second;
  } else {
    std::vector<std::pair<const Entry*, int>> parts;
    for (const auto& part : plan) {
      parts.emplace_back(part.entry, part.rows);
    }
    first = announced_parts.insert({key, std::move(parts)}).second;
  }
  if (first) {
    std::string choice = plan.empty() ? "MLX" : "Helion";
    if (plan.size() == 1 && plan[0].padded > T) {
      choice += ", rows padded to " + std::to_string(plan[0].padded);
      if (plan[0].offset > 0) {
        choice += " (" + std::to_string(plan[0].offset) + " in front)";
      }
    } else if (plan.size() > 1) {
      choice += ", split into rows";
      for (const auto& part : plan) {
        choice += " " + std::to_string(part.rows);
        if (part.padded > part.rows) {
          choice += "->" + std::to_string(part.padded);
        }
      }
    }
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
        c.position + T,
        c.window,
        choice.c_str());
  }
  return plan;
}

// Runs an entry's kernels on a call over `rows` rows: `offset` zero rows, the
// call's rows, then zero rows up to `rows` (the T-ladder), from position -
// offset; the zero rows' outputs are dropped.
inline mx::array
attend(const Entry& entry, const AttentionCall& c, int rows, int offset = 0) {
  const int T = c.q.shape(2), H = c.q.shape(1), D = c.q.shape(3);
  const int G = c.k.shape(1), S = c.k.shape(2);
  const int first = c.position - offset;
  // Positions per (first position, rows), shared by the layers of a step.
  // Calls are serialized by the MLX graph lock. Never destroyed: MLX may be
  // gone at exit.
  static auto& positions = *new std::map<std::pair<int, int>, mx::array>();
  if (positions.size() > 256) {
    positions.clear();
  }
  auto pos = positions.find({first, rows});
  if (pos == positions.end()) {
    pos = positions
              .emplace(
                  std::make_pair(first, rows),
                  mx::arange(first, first + rows, mx::int64, c.stream))
              .first;
  }
  const auto q = rows == T
      ? c.q
      : mx::pad(
            c.q,
            {{0, 0}, {0, 0}, {offset, rows - offset - T}, {0, 0}},
            mx::array(0.0f, c.q.dtype()),
            "constant",
            c.stream);
  std::array<std::optional<mx::array>, kArgs> arrays{
      pos->second,
      mx::reshape(q, {G, H / G * rows, D}, c.stream),
      mx::reshape(c.k, {G, S, D}, c.stream),
      mx::reshape(c.v, {G, S, D}, c.stream),
      std::nullopt,
      std::nullopt};
  auto outputs = run(entry.partial, arrays, c.stream);
  size_t out = entry.out;
  if (entry.combine) {
    arrays[kO] = outputs.at(entry.o);
    arrays[kLse] = outputs.at(entry.lse);
    outputs = run(*entry.combine, arrays, c.stream);
    out = entry.combine_out;
  }
  const auto result = mx::reshape(outputs.at(out), {1, H, rows, D}, c.stream);
  return rows == T
      ? result
      : mx::slice(result, {0, 0, offset, 0}, {1, H, offset + T, D}, c.stream);
}

// Runs a call's plan: each part on its rows, from its own position.
inline mx::array attend(const Plan& plan, const AttentionCall& c) {
  if (plan.size() == 1) {
    return attend(*plan[0].entry, c, plan[0].padded, plan[0].offset);
  }
  const int H = c.q.shape(1), D = c.q.shape(3);
  std::vector<mx::array> outputs;
  int done = 0;
  for (const auto& part : plan) {
    const auto q =
        mx::slice(c.q, {0, 0, done, 0}, {1, H, done + part.rows, D}, c.stream);
    const AttentionCall part_call{
        c.kind, q, c.k, c.v, c.position + done, c.window, c.scale, c.stream};
    outputs.push_back(attend(*part.entry, part_call, part.padded, part.offset));
    done += part.rows;
  }
  return mx::concatenate(outputs, 2, c.stream);
}

// Reads an index. Throws on a malformed one.
inline std::shared_ptr<Index> load_index(const std::string& path) {
  const std::string dir = path.substr(0, path.find_last_of('/') + 1);
  const auto j = read_json(path);
  auto index = std::make_shared<Index>();
  const std::optional<int> index_window = j.contains("window")
      ? std::optional<int>(j.at("window").get<int>())
      : std::nullopt;
  int without_window = 0;
  for (const auto& e : j.at("kernels")) {
    const auto kind = e.at("kind").get<std::string>();
    if (kind != "full" && kind != "swa") {
      throw std::runtime_error("helion attention: unknown kind " + kind);
    }
    if (e.at("rows").get<int>() < 1) {
      throw std::runtime_error("helion attention: an entry with no rows");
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
    entry.ladder = e.value("ladder", false);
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
    index->table[key].push_back(std::move(entry));
  }
  for (const auto& [key, entries] : index->table) {
    const auto& [kind, rows, H, G, D, S, kv] = key;
    if (std::any_of(entries.begin(), entries.end(), [](const Entry& e) {
          return e.ladder;
        })) {
      index->rungs[{kind, H, G, D, S, kv}].push_back(rows);
    }
    index->sizes[{kind, H, G, D, S, kv}].push_back(rows);
  }
  for (auto* rows_of : {&index->rungs, &index->sizes}) {
    for (auto& [shape, rows] : *rows_of) {
      std::sort(rows.begin(), rows.end());
    }
  }
  std::fprintf(
      stderr,
      "HELION_ATTN: %zu keys from %s\n",
      index->table.size(),
      path.c_str());
  if (without_window) {
    std::fprintf(
        stderr,
        "HELION_ATTN: WARNING: %d sliding-window entries of %s have no window "
        "and are not used; MLX's attention runs instead. Give the index its "
        "window (Muse Glimmer: \"window\": 2048 at the top level).\n",
        without_window,
        path.c_str());
  }
  return index;
}

// Installs the hooks from MG_HELION_ATTN, if set. Throws on a malformed index.
inline void install_from_env() {
  const char* index_path = std::getenv("MG_HELION_ATTN");
  if (!index_path || !*index_path) {
    return;
  }
  const auto index = load_index(index_path);
  const char* ladder = std::getenv("MG_HELION_LADDER");
  index->ladder = !(ladder && std::string(ladder) == "0");
  set_attention_override(
      [index](const AttentionCall& c) -> std::optional<mx::array> {
        const Plan plan = find_entry(*index, c);
        if (plan.empty()) {
          return std::nullopt;
        }
        return attend(plan, c);
      });
  const char* batched = std::getenv("MG_BATCHED_ATTN");
  if (batched && std::string(batched) == "0") {
    set_batched_attention_override(nullptr);
    return;
  }
  set_batched_attention_override(
      [index](const std::vector<AttentionCall>& calls)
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
          // Declined, padded and split calls run per call
          // (attention_override(), then the policy).
          const int T = c.q.shape(2), H = c.q.shape(1), D = c.q.shape(3);
          const Plan plan = find_entry(*index, c);
          if (plan.size() != 1 || plan[0].padded != T) {
            continue;
          }
          const Entry* entry = plan[0].entry;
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
