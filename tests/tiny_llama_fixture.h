#pragma once

#include "gguf.h"
#include "grammar_top_k_fixture.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace tiny_llama_fixture {

inline void add_tensor(gguf_context *gguf, ggml_context *ggml, const std::string &name,
                int64_t columns, int64_t rows, bool is_norm) {
  ggml_tensor *tensor =
      rows == 0 ? ggml_new_tensor_1d(ggml, GGML_TYPE_F32, columns)
                : ggml_new_tensor_2d(ggml, GGML_TYPE_F32, columns, rows);
  ggml_set_name(tensor, name.c_str());
  static uint32_t seed = 1;
  float *data = static_cast<float *>(tensor->data);
  for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
    seed = seed * 1664525u + 1013904223u;
    data[i] = is_norm
                  ? 1.0f
                  : (static_cast<float>(seed >> 8) / 16777216.0f - 0.5f) * 0.1f;
  }
  gguf_add_tensor(gguf, tensor);
}

// The text of a token of the model that make_model writes with a vocabulary:
// two lowercase letters, which a grammar can name without escaping.
inline std::string vocabulary_piece(llama_token token) {
  return {static_cast<char>('a' + token % 26),
          static_cast<char>('a' + token / 26)};
}

const llama_token kGrammarToken = 3;
const llama_token kRejectedToken = 4;
const llama_token kSpaceToken = 5;
const llama_token kNewlineToken = 6;

inline void add_model_vocabulary(
    gguf_context *gguf, uint32_t vocab_size,
    std::initializer_list<vocabulary_piece_override> extra_pieces = {}) {
  std::vector<std::string> pieces = {"<unk>", "<s>", "</s>"};
  std::vector<float> scores(vocab_size, 0.0f);
  std::vector<int32_t> types(vocab_size, LLAMA_TOKEN_TYPE_NORMAL);
  types[0] = LLAMA_TOKEN_TYPE_UNKNOWN;
  types[1] = types[2] = LLAMA_TOKEN_TYPE_CONTROL;
  while (pieces.size() < vocab_size) {
    pieces.push_back(
        vocabulary_piece(static_cast<llama_token>(pieces.size())));
  }
  // The space that the tokenizer puts in front of a text, and the newline
  // that llama.cpp looks up when it loads the vocabulary.
  pieces[kSpaceToken] = "\xe2\x96\x81";
  pieces[kNewlineToken] = "\n";
  pieces[220] = "<think>";
  pieces[221] = "</think>";
  pieces[222] = "<tool_call>";
  types[220] = types[221] = types[222] = LLAMA_TOKEN_TYPE_CONTROL;
  pieces[223] = "<0xE2>";
  types[223] = LLAMA_TOKEN_TYPE_BYTE;
  for (const auto &extra : extra_pieces) {
    pieces.at(extra.id) = extra.piece;
    types.at(extra.id) = extra.type;
  }
  std::vector<const char *> texts;
  for (const std::string &piece : pieces) {
    texts.push_back(piece.c_str());
  }
  gguf_set_val_str(gguf, "tokenizer.ggml.model", "llama");
  gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", texts.data(),
                   texts.size());
  gguf_set_arr_data(gguf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32,
                    scores.data(), scores.size());
  gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,
                    types.data(), types.size());
}

// Writes a two-layer model with random weights: a llama decoder, or a bert
// encoder for llama_encode, which a decoder cannot run. It is large enough to
// load, offload and evaluate, and needs no download. It has no tokenizer
// unless with_vocabulary asks for one, which a grammar sampler needs.
// shared_mtp selects a Gemma4/assistant pair whose draft reads target KV.
inline int make_model(
    const char *path, bool is_encoder, bool with_vocabulary = false,
    bool mtp_head = false, bool shared_mtp = false,
    std::initializer_list<vocabulary_piece_override> extra_pieces = {},
    uint32_t vocab_size = 256, bool with_tts_template = false,
    std::vector<const char *> decision_labels = {}) {
  const uint32_t context_length = 512;
  const uint32_t embedding_length = shared_mtp && mtp_head ? 64 : 128;
  const uint32_t feed_forward_length = 256;
  const uint32_t block_count = shared_mtp ? 2 : mtp_head ? 1 : 2;
  const std::string arch = shared_mtp
                               ? mtp_head ? "gemma4-assistant" : "gemma4"
                               : mtp_head ? "qwen35" : is_encoder ? "bert" : "llama";

  gguf_context *gguf = gguf_init_empty();
  const auto set_u32 = [&](const char *key, uint32_t value) {
    gguf_set_val_u32(gguf, (arch + "." + key).c_str(), value);
  };
  gguf_set_val_str(gguf, "general.architecture", arch.c_str());
  gguf_set_val_str(gguf, "general.name", "llamadart exit teardown test");
  if (!decision_labels.empty()) {
    gguf_set_arr_str(gguf, (arch + ".decision.labels").c_str(),
                     decision_labels.data(), decision_labels.size());
  }
  if (with_tts_template) {
    gguf_set_val_str(gguf, "tokenizer.chat_template.tts", "{{ messages }}");
  }
  set_u32("context_length", context_length);
  set_u32("embedding_length", embedding_length);
  set_u32("block_count", block_count);
  set_u32("feed_forward_length", feed_forward_length);
  set_u32("attention.head_count", 4);
  set_u32("vocab_size", vocab_size);
  if (shared_mtp) {
    set_u32("attention.head_count_kv", 4);
    set_u32("attention.key_length", 32);
    set_u32("attention.value_length", 32);
    set_u32("attention.key_length_swa", 32);
    set_u32("attention.value_length_swa", 32);
    set_u32("attention.sliding_window", 256);
    const bool pattern[] = {true, false};
    gguf_set_arr_data(gguf, (arch + ".attention.sliding_window_pattern").c_str(),
                      GGUF_TYPE_BOOL, pattern, 2);
    if (mtp_head) {
      set_u32("embedding_length_out", 128);
      set_u32("nextn_predict_layers", 2);
    } else {
      set_u32("embedding_length_per_layer_input", 0);
    }
  } else if (mtp_head) {
    // A component fixture with one dense MTP block and no recurrent trunk.
    set_u32("nextn_predict_layers", 1);
    set_u32("ssm.conv_kernel", 4);
    set_u32("ssm.inner_size", embedding_length);
    set_u32("ssm.state_size", 32);
    set_u32("ssm.time_step_rank", 4);
    set_u32("ssm.group_count", 4);
    const int32_t sections[] = {8, 8, 0, 0};
    gguf_set_arr_data(gguf, "qwen35.rope.dimension_sections", GGUF_TYPE_INT32,
                      sections, 4);
  }
  gguf_set_val_f32(gguf,
                   (arch + (is_encoder ? ".attention.layer_norm_epsilon"
                                       : ".attention.layer_norm_rms_epsilon"))
                       .c_str(),
                   1e-5f);
  if (with_vocabulary) {
    add_model_vocabulary(gguf, vocab_size, extra_pieces);
  } else {
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "no_vocab");
  }
  if (is_encoder) {
    gguf_set_val_u32(gguf, "tokenizer.ggml.token_type_count", 1);
  }

  ggml_init_params params{};
  params.mem_size = 16u * 1024 * 1024;
  ggml_context *ggml = ggml_init(params);
  assert(ggml != nullptr);
  const auto add = [&](const std::string &name, int64_t columns, int64_t rows) {
    add_tensor(gguf, ggml, name + ".weight", columns, rows, rows == 0);
  };
  // A norm with a bias, as bert has them.
  const auto add_norm = [&](const std::string &name) {
    add(name, embedding_length, 0);
    add_tensor(gguf, ggml, name + ".bias", embedding_length, 0, false);
  };
  if (shared_mtp) {
    add("token_embd", embedding_length, vocab_size);
    add("output_norm", embedding_length, 0);
    add("rope_freqs", 16, 0);
    if (mtp_head) {
      add("nextn.post_projection", embedding_length, 128);
      add("nextn.pre_projection", 256, embedding_length);
    }
    for (uint32_t block = 0; block < block_count; ++block) {
      const std::string prefix = "blk." + std::to_string(block) + ".";
      add(prefix + "attn_norm", embedding_length, 0);
      add(prefix + "attn_q", embedding_length, 128);
      add(prefix + "attn_output", 128, embedding_length);
      add(prefix + "attn_q_norm", 32, 0);
      add(prefix + "post_attention_norm", embedding_length, 0);
      if (!mtp_head) {
        add(prefix + "attn_k", embedding_length, 128);
        add(prefix + "attn_v", embedding_length, 128);
        add(prefix + "attn_k_norm", 32, 0);
      } else {
        add(prefix + "layer_output_scale", 1, 0);
      }
      add(prefix + "ffn_norm", embedding_length, 0);
      add(prefix + "post_ffw_norm", embedding_length, 0);
      add(prefix + "ffn_up", embedding_length, feed_forward_length);
      add(prefix + "ffn_gate", embedding_length, feed_forward_length);
      add(prefix + "ffn_down", feed_forward_length, embedding_length);
    }
  } else {
    add("token_embd", embedding_length, vocab_size);
    if (is_encoder) {
      add("position_embd", embedding_length, context_length);
      add_norm("token_embd_norm");
    }
    for (uint32_t block = 0; block < block_count; ++block) {
      const std::string prefix = "blk." + std::to_string(block) + ".";
      add(prefix + "attn_q", embedding_length,
          embedding_length * (mtp_head ? 2 : 1));
      add(prefix + "attn_k", embedding_length, embedding_length);
      add(prefix + "attn_v", embedding_length, embedding_length);
      add(prefix + "attn_output", embedding_length, embedding_length);
      add(prefix + "ffn_up", embedding_length, feed_forward_length);
      add(prefix + "ffn_down", feed_forward_length, embedding_length);
      if (is_encoder) {
        add_norm(prefix + "attn_output_norm");
        add_norm(prefix + "layer_output_norm");
      } else {
        add(prefix + "attn_norm", embedding_length, 0);
        add(prefix + (mtp_head ? "post_attention_norm" : "ffn_norm"),
            embedding_length, 0);
        add(prefix + "ffn_gate", embedding_length, feed_forward_length);
        if (mtp_head) {
          add(prefix + "attn_q_norm", 32, 0);
          add(prefix + "attn_k_norm", 32, 0);
          add(prefix + "nextn.eh_proj", 2 * embedding_length, embedding_length);
          add(prefix + "nextn.enorm", embedding_length, 0);
          add(prefix + "nextn.hnorm", embedding_length, 0);
        }
      }
    }
    if (!is_encoder) {
      add("output_norm", embedding_length, 0);
      add("output", embedding_length, vocab_size);
    }
  }

  const bool written = gguf_write_to_file(gguf, path, false);
  gguf_free(gguf);
  ggml_free(ggml);
  return written ? 0 : 1;
}

inline int make_speculative_draft_model(const char *path, const std::string &type) {
  constexpr int64_t width = 128;
  constexpr int64_t ff = 256;
  constexpr int64_t vocab = 256;
  constexpr int64_t reduced_vocab = 64;
  constexpr int64_t block_size = 4;
  constexpr int64_t slots = block_size - 1;
  constexpr int64_t rank = 4;
  const bool eagle = type == "draft-eagle3";
  const bool dspark = type == "draft-dspark";
  const bool dflash2 = type == "draft-dflash2";
  const bool lilicorr = type == "draft-lilicorr";
  const bool reduced = !dflash2 && !lilicorr;
  const std::string arch = eagle ? "eagle3" : "dflash";

  auto *gguf = gguf_init_empty();
  auto *ggml = ggml_init({16u * 1024 * 1024, nullptr, false});
  assert(gguf != nullptr && ggml != nullptr);
  gguf_set_val_str(gguf, "general.architecture", arch.c_str());
  gguf_set_val_str(gguf, "general.name", type.c_str());
  const auto set = [&](const std::string &key, uint32_t value) {
    gguf_set_val_u32(gguf, (arch + "." + key).c_str(), value);
  };
  set("context_length", 512);
  set("embedding_length", width);
  set("block_count", 1);
  set("feed_forward_length", ff);
  set("attention.head_count", 4);
  set("vocab_size", vocab);
  gguf_set_val_f32(gguf, (arch + ".attention.layer_norm_rms_epsilon").c_str(),
                   1e-5f);
  const int32_t target_layers[] = {0, 1, 2};
  gguf_set_arr_data(gguf, (arch + ".target_layers").c_str(), GGUF_TYPE_INT32,
                    target_layers, eagle ? 3 : 2);
  if (eagle) {
    set("target_hidden_size", width);
  } else {
    set("block_size", block_size);
    gguf_set_val_u32(gguf, "tokenizer.ggml.mask_token_id", 7);
  }
  add_model_vocabulary(gguf, vocab);

  const auto tensor = [&](const std::string &name, int64_t columns,
                          int64_t rows = 0, int64_t planes = 0,
                          float value = 0.0f) {
    const int64_t dimensions[] = {columns, rows, planes};
    auto *weight = ggml_new_tensor(ggml, GGML_TYPE_F32,
                                   planes ? 3 : rows ? 2 : 1, dimensions);
    ggml_set_name(weight, name.c_str());
    auto *data = static_cast<float *>(weight->data);
    std::fill_n(data, ggml_nelements(weight), value);
    gguf_add_tensor(gguf, weight);
    return data;
  };
  const auto weight = [&](const std::string &name, int64_t columns,
                          int64_t rows = 0) {
    return tensor(name + ".weight", columns, rows, 0, rows == 0 ? 1.0f : 0.0f);
  };
  const auto affine = [&](const std::string &name, int64_t input, int64_t out) {
    weight(name, input, out);
    tensor(name + ".bias", out);
  };

  // Fixed logits keep the natural and suppressed tokens independent of
  // floating-point differences between backends.
  auto *embeddings = weight("token_embd", width, vocab);
  for (int64_t token = 0; token < vocab; ++token) {
    embeddings[token * width] = 1.0f;
  }
  auto *output = weight("output", width, reduced ? reduced_vocab : vocab);
  output[(reduced ? 32 : 2) * width] = 1.0f;
  output[(reduced ? 33 : 3) * width] = 0.5f;
  weight("output_norm", width);
  weight("fc", (eagle ? 3 : 2) * width, width);
  if (reduced) {
    auto *d2t = ggml_new_tensor_1d(ggml, GGML_TYPE_I64, reduced_vocab);
    ggml_set_name(d2t, "d2t");
    auto *mapping = static_cast<int64_t *>(d2t->data);
    for (int64_t i = 0; i < reduced_vocab; ++i) {
      mapping[i] = i < 32 ? i : 160 + i;
    }
    gguf_add_tensor(gguf, d2t);
  }
  weight("blk.0.attn_norm", width);
  if (eagle) {
    weight("blk.0.attn_norm_2", width);
  } else {
    weight("enc.output_norm", width);
    weight("blk.0.attn_q_norm", width / 4);
    weight("blk.0.attn_k_norm", width / 4);
  }
  const int64_t attention_width = eagle ? 2 * width : width;
  weight("blk.0.attn_q", attention_width, width);
  weight("blk.0.attn_k", attention_width, width);
  auto *values = weight("blk.0.attn_v", attention_width, width);
  auto *attention_output = weight("blk.0.attn_output", width, width);
  if (eagle) {
    // EAGLE3's residual comes from the target features, so pass the token
    // embedding through attention to set the sign of the decoder output.
    values[0] = 1.0f;
    attention_output[0] = 1.0f;
  }
  weight("blk.0.ffn_norm", width);
  weight("blk.0.ffn_gate", width, ff);
  weight("blk.0.ffn_up", width, ff);
  weight("blk.0.ffn_down", ff, width);

  if (dspark) {
    weight("markov_w1", rank, vocab);
    weight("markov_w2", rank, reduced_vocab);
  }
  if (dflash2) {
    set("selector_rank", rank);
    set("selector_top_k", 1);
    set("conv_kernel_size", 1);
    set("conv_group_size", width);
    weight("selector_predecessor", rank, vocab);
    weight("selector_successor", rank, vocab);
    weight("selector_hidden", width, rank);
    for (const char *part : {"attn", "ffn"}) {
      const std::string prefix = std::string("blk.0.") + part + "_conv_";
      tensor(prefix + "base", width, 1, 2);
      weight(prefix + "proj", width, 2);
    }
  }
  if (lilicorr) {
    constexpr int64_t hidden = width;
    constexpr int64_t mlp = 32;
    gguf_set_val_u32(gguf, "lilicorr.hidden_size", hidden);
    gguf_set_val_u32(gguf, "lilicorr.candidate_topk", 1);
    gguf_set_val_u32(gguf, "lilicorr.num_heads", 1);
    gguf_set_val_u32(gguf, "lilicorr.num_layers", 1);
    gguf_set_val_u32(gguf, "lilicorr.factor_dim", rank);
    gguf_set_val_u32(gguf, "lilicorr.mlp_hidden_size", mlp);
    gguf_set_val_f32(gguf, "lilicorr.vector_eps", 1e-5f);
    gguf_set_val_f32(gguf, "lilicorr.logit_scale", 1.0f);
    affine("lilicorr.pass_hidden_proj", width, hidden);
    weight("blk.2.ffn_norm", 5);
    tensor("blk.2.ffn_norm.bias", 5);
    affine("blk.2.ffn_up", 5, hidden);
    affine("blk.2.ffn_down", hidden, hidden);
    weight("lilicorr.slot_embedding", hidden, slots);
    weight("lilicorr.rank_embedding", hidden, 1);
    tensor("lilicorr.attention_bias.bias", slots, slots, 1);
    affine("lilicorr.context_proj", width, hidden);
    weight("blk.1.attn_norm", hidden);
    weight("blk.1.ffn_norm", hidden);
    affine("lilicorr.layers.0.attn.in_proj", hidden, 3 * hidden);
    affine("blk.1.attn_output", hidden, hidden);
    affine("blk.1.ffn_up", hidden, mlp);
    affine("blk.1.ffn_down", mlp, hidden);
    weight("lilicorr.output_norm", hidden);
    weight("lilicorr.anchor_norm", hidden);
    affine("lilicorr.factor_input_proj", 3 * hidden, hidden);
    affine("lilicorr.out_head", hidden, rank);
    affine("lilicorr.in_head", hidden, rank);
    affine("lilicorr.anchor_out_head", hidden, rank);
  }

  const bool written = gguf_write_to_file(gguf, path, false);
  gguf_free(gguf);
  ggml_free(ggml);
  return written ? 0 : 1;
}

} // namespace tiny_llama_fixture
