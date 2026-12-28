#pragma once

#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <string>
#include <vector>

// Writes a two-layer diffusion (or, for arch "llama", autoregressive) model
// with random weights, large enough to decode and small enough to write in a
// test.

static constexpr uint32_t kDiffusionVocab = 256;
static constexpr llama_token kDiffusionMask = 7;

enum diffusion_fixture_shift { kShiftAbsent, kShiftOn, kShiftOff };

static void diffusion_fixture_tensor(gguf_context *gguf, ggml_context *ggml,
                                     const std::string &name, int64_t columns,
                                     int64_t rows, uint32_t &seed) {
  ggml_tensor *tensor =
      rows == 0 ? ggml_new_tensor_1d(ggml, GGML_TYPE_F32, columns)
                : ggml_new_tensor_2d(ggml, GGML_TYPE_F32, columns, rows);
  ggml_set_name(tensor, name.c_str());
  float *data = static_cast<float *>(tensor->data);
  for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
    seed = seed * 1664525u + 1013904223u;
    data[i] = rows == 0
                  ? 1.0f
                  : (static_cast<float>(seed >> 8) / 16777216.0f - 0.5f) * 0.5f;
  }
  gguf_add_tensor(gguf, tensor);
}

static bool write_diffusion_model(const char *path, const std::string &arch,
                                  diffusion_fixture_shift shift = kShiftOff,
                                  bool with_mask = true) {
  const uint32_t embd = 64, ff = 128, blocks = 2;
  gguf_context *gguf = gguf_init_empty();
  const auto set = [&](const char *key, uint32_t value) {
    gguf_set_val_u32(gguf, (arch + "." + key).c_str(), value);
  };
  gguf_set_val_str(gguf, "general.architecture", arch.c_str());
  gguf_set_val_str(gguf, "general.name", "llamadart diffusion test");
  set("context_length", 512);
  set("embedding_length", embd);
  set("block_count", blocks);
  set("feed_forward_length", ff);
  set("attention.head_count", 4);
  set("vocab_size", kDiffusionVocab);
  gguf_set_val_f32(gguf, (arch + ".attention.layer_norm_rms_epsilon").c_str(),
                   1e-5f);
  if (shift != kShiftAbsent) {
    gguf_set_val_bool(gguf, "diffusion.shift_logits", shift == kShiftOn);
  }

  std::vector<std::string> pieces = {"<unk>", "<s>", "</s>"};
  std::vector<float> scores(kDiffusionVocab, 0.0f);
  std::vector<int32_t> types(kDiffusionVocab, LLAMA_TOKEN_TYPE_NORMAL);
  types[0] = LLAMA_TOKEN_TYPE_UNKNOWN;
  types[1] = types[2] = LLAMA_TOKEN_TYPE_CONTROL;
  while (pieces.size() < kDiffusionVocab) {
    const int token = static_cast<int>(pieces.size());
    pieces.push_back({static_cast<char>('a' + token % 26),
                      static_cast<char>('a' + token / 26)});
  }
  pieces[5] = "\xe2\x96\x81";
  pieces[6] = "\n";
  pieces[kDiffusionMask] = "<mask>";
  types[kDiffusionMask] = LLAMA_TOKEN_TYPE_CONTROL;
  std::vector<const char *> texts;
  for (const auto &piece : pieces) {
    texts.push_back(piece.c_str());
  }
  gguf_set_val_str(gguf, "tokenizer.ggml.model", "llama");
  gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", texts.data(), texts.size());
  gguf_set_arr_data(gguf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32,
                    scores.data(), scores.size());
  gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,
                    types.data(), types.size());
  if (with_mask) {
    gguf_set_val_u32(gguf, "tokenizer.ggml.mask_token_id", kDiffusionMask);
  }

  ggml_init_params params{};
  params.mem_size = 16u * 1024 * 1024;
  ggml_context *ggml = ggml_init(params);
  uint32_t seed = 1;
  const auto add = [&](const std::string &name, int64_t columns, int64_t rows) {
    diffusion_fixture_tensor(gguf, ggml, name + ".weight", columns, rows, seed);
  };
  add("token_embd", embd, kDiffusionVocab);
  for (uint32_t block = 0; block < blocks; ++block) {
    const std::string prefix = "blk." + std::to_string(block) + ".";
    add(prefix + "attn_q", embd, embd);
    add(prefix + "attn_k", embd, embd);
    add(prefix + "attn_v", embd, embd);
    add(prefix + "attn_output", embd, embd);
    add(prefix + "ffn_up", embd, ff);
    add(prefix + "ffn_down", ff, embd);
    add(prefix + "ffn_gate", embd, ff);
    add(prefix + "attn_norm", embd, 0);
    add(prefix + "ffn_norm", embd, 0);
  }
  add("output_norm", embd, 0);
  add("output", embd, kDiffusionVocab);
  const bool written = gguf_write_to_file(gguf, path, false);
  gguf_free(gguf);
  ggml_free(ggml);
  return written;
}
