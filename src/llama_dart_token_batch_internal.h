#pragma once

#include "llama.h"

#include <cstdint>
#include <memory>
#include <vector>

// Upstream reads an embedding row of a `llama_batch` at a width only its
// private headers know (the encoder input of DFlash and EAGLE3, the draft
// state of MTP hook batches), so only a batch of token ids converts here.
static inline bool llama_dart_is_token_batch(const llama_batch &batch) {
  return batch.token != nullptr && batch.embd == nullptr;
}

struct llama_dart_token_batch_rejection {
  int32_t entry = -1;
  const char *field = nullptr;
};

// llama_batch -> llama_batch_ext, filled as upstream's llama_batch_compat does,
// then evaluated. Unlike llama_decode, an oversized batch or an invalid
// sequence id is a -1 return, not an abort or an out-of-bounds read. A rejected
// entry is named in `rejection`; a failure inside llama_process is not.
static inline int32_t llama_dart_process_token_batch(
    llama_context *ctx, const llama_batch &batch, llama_process_type type,
    llama_dart_token_batch_rejection &rejection) {
  const auto reject = [&rejection](int32_t entry, const char *field) {
    rejection.entry = entry;
    rejection.field = field;
    return -1;
  };
  std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> ext(
      llama_batch_ext_init(ctx), llama_batch_ext_free);
  if (!ext) {
    return reject(-1, "batch");
  }
  std::vector<llama_pos> next_position;
  if (batch.pos == nullptr && batch.n_tokens > 0) {
    llama_memory_t memory = llama_get_memory(ctx);
    next_position.resize(llama_n_seq_max(ctx));
    for (size_t sequence = 0; sequence < next_position.size(); ++sequence) {
      next_position[sequence] =
          llama_memory_seq_pos_max(memory, static_cast<llama_seq_id>(sequence)) +
          1;
    }
  }
  static const llama_seq_id default_sequence = 0;
  for (int32_t i = 0; i < batch.n_tokens; ++i) {
    const int32_t count = batch.n_seq_id ? batch.n_seq_id[i] : 1;
    const llama_seq_id *sequences =
        batch.seq_id ? batch.seq_id[i] : &default_sequence;
    if (count <= 0) {
      return reject(i, "n_seq_id");
    }
    if (sequences == nullptr) {
      return reject(i, "seq_id");
    }
    const int32_t index =
        llama_batch_ext_add_token(ext.get(), sequences[0], batch.token[i]);
    if (index < 0) {
      return reject(i, index == -1   ? "n_tokens"
                       : index == -2 ? "token"
                                     : "seq_id");
    }
    for (int32_t s = 1; s < count; ++s) {
      if (!llama_batch_ext_add_seq(ext.get(), index, sequences[s])) {
        return reject(i, "seq_id");
      }
    }
    // add_token accepted sequences[0], so it indexes a position slot.
    const llama_pos position =
        batch.pos ? batch.pos[i]
                  : next_position[static_cast<size_t>(sequences[0])]++;
    const bool output =
        batch.logits ? batch.logits[i] != 0 : i == batch.n_tokens - 1;
    if (!llama_batch_ext_set_pos(ext.get(), index, &position)) {
      return reject(i, "pos");
    }
    if (!llama_batch_ext_set_output_logits(ext.get(), index, output)) {
      return reject(i, "logits");
    }
  }
  return llama_process(ctx, type, ext.get());
}
