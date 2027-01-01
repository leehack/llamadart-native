#pragma once

#include "common.h"
#include "speculative.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

// Rollback probing clears memory and decodes dummy tokens. Check
// every sequence before allowing that probe to run on a caller-owned target.
inline bool llama_dart_mtp_target_is_empty(llama_context *context) {
  const auto memory = llama_get_memory(context);
  if (memory == nullptr) {
    return false;
  }
  for (uint32_t sequence = 0; sequence < llama_n_seq_max(context); ++sequence) {
    if (llama_memory_seq_pos_max(memory, sequence) >= 0) {
      return false;
    }
  }
  return true;
}

#if LLAMADART_SPECULATIVE_HAS_COMMON_BATCH
inline void llama_dart_mtp_clear_probe(llama_context *target,
                                       llama_context *draft) {
  llama_synchronize(target);
  llama_synchronize(draft);
  llama_memory_clear(llama_get_memory(draft), true);
  llama_memory_clear(llama_get_memory(target), true);
}

#if LLAMADART_SPECULATIVE_HAS_BATCH_STATE
static inline std::vector<float> llama_dart_mtp_zero_state(const llama_model *model) {
#if LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH
  const int32_t width = llama_model_n_embd_nextn(model);
#else
  const int32_t width = llama_model_n_embd_out(model);
#endif
  return std::vector<float>(width, 0.0f);
}
#endif

// A shared-KV MTP draft reads the target's cache, so both probe decodes must
// finish before either cache is rolled back or cleared.
inline std::pair<common_context_seq_rm_type, common_context_seq_rm_type>
llama_dart_mtp_decode_and_rollback(llama_context *target,
                                   llama_context *draft) {
  const auto no = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
  const auto decode = [](llama_context *context) {
    const llama_tokens tokens = {0, 0};
    common_batch batch = common_batch_get_one(context, tokens);
#if LLAMADART_SPECULATIVE_HAS_BATCH_STATE
    const auto zeros = llama_dart_mtp_zero_state(llama_get_model(context));
    for (int32_t index = 0; index < batch.size(); ++index) {
      batch.set_embd_state(index, {zeros.data(), 1, zeros.size()});
    }
#endif
    return llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
  };
  if (!decode(target)) {
    return {no, no};
  }
  if (!decode(draft)) {
    return {no, no};
  }
  const auto rollback = [](llama_context *context) {
    if (!llama_memory_seq_rm(llama_get_memory(context), 0, 1, -1)) {
      return COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    }
    return llama_n_rs_seq(context) > 0 ? COMMON_CONTEXT_SEQ_RM_TYPE_RS
                                     : COMMON_CONTEXT_SEQ_RM_TYPE_PART;
  };
  // A shared draft's seq_rm is a no-op; check it while both positions still
  // exist in the target, then check the target's real rollback.
  const auto draft_type = rollback(draft);
  const auto target_type = rollback(target);
  return {target_type, draft_type};
}
#endif

inline std::pair<common_context_seq_rm_type, common_context_seq_rm_type>
llama_dart_mtp_probe_rollback(llama_context *target, llama_context *draft) {
#if LLAMADART_SPECULATIVE_HAS_COMMON_BATCH
  const auto no = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
  if (!llama_get_memory(target) || !llama_get_memory(draft)) {
    return {no, no};
  }
  std::pair<common_context_seq_rm_type, common_context_seq_rm_type> result;
  std::exception_ptr failure;
  try {
    result = llama_dart_mtp_decode_and_rollback(target, draft);
  } catch (...) {
    failure = std::current_exception();
  }
  // Clearing throws as well once the GPU is lost. The probe's own error wins.
  try {
    llama_dart_mtp_clear_probe(target, draft);
  } catch (...) {
    if (!failure) {
      failure = std::current_exception();
    }
  }
  if (failure) {
    std::rethrow_exception(failure);
  }
  return result;
#else
  return {common_context_can_seq_rm(target), common_context_can_seq_rm(draft)};
#endif
}

// Upstream restricts the expert cache to the target context. Keep draft
// microbatch sizing independent: it also controls DFlash's attention mask.
inline void llama_dart_disable_draft_moe_cache(llama_context_params &params) {
#if LLAMADART_CONTEXT_HAS_MOE_CACHE
  params.moe_cache_size = 0;
#endif
#if LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE
  params.moe_cache_host_size = 0;
#endif
  (void)params;
}

#if LLAMADART_SPECULATIVE_HAS_COMMON_BATCH
// Speculative processing consumes the entries, never renders this batch.
// Preserve llama_batch's implicit sequence/output defaults. A draft context
// supplies the next text position when the caller omits its position array.
inline bool llama_dart_copy_process_batch(llama_batch source, int32_t n_embd,
                                          int32_t n_pos, common_batch &result,
                                          llama_pos first_position = 0) {
  result.clear();
  if (source.n_tokens < 0 || (n_pos != 1 && n_pos != GGML_MROPE_SECTIONS)) {
    return false;
  }
  if (source.n_tokens == 0) {
    return true;
  }
  if ((!source.token && !source.embd) || (source.seq_id && !source.n_seq_id) ||
      (source.embd && (n_embd <= 0 || (n_pos > 1 && !source.pos)))) {
    return false;
  }
  for (int32_t i = 0; i < source.n_tokens; ++i) {
    if (!source.seq_id) {
      continue;
    }
    if (source.n_seq_id[i] <= 0 || !source.seq_id[i]) {
      return false;
    }
    // All public wrapper speculative handles currently own one sequence.
    for (int32_t j = 0; j < source.n_seq_id[i]; ++j) {
      if (source.seq_id[i][j] != 0) {
        return false;
      }
    }
  }
  result.n_pos = source.embd ? n_pos : 1;
  result.tokens.reserve(source.n_tokens);
  for (int32_t i = 0; i < source.n_tokens; ++i) {
    common_batch::token entry{};
    entry.id = source.token ? source.token[i] : LLAMA_TOKEN_NULL;
    for (int32_t p = 0; p < result.n_pos; ++p) {
      entry.pos[p] =
          source.pos ? source.pos[static_cast<size_t>(p) * source.n_tokens + i]
                     : first_position + i;
    }
    entry.seq_id = source.seq_id ? source.seq_id[i][0] : 0;
    if (source.seq_id) {
      entry.seq_ids_extra.assign(source.seq_id[i] + 1,
                                 source.seq_id[i] + source.n_seq_id[i]);
    }
    entry.output = source.logits ? source.logits[i] != 0
                                 : source.embd || i == source.n_tokens - 1;
    if (source.embd) {
      entry.embd = {source.embd + static_cast<size_t>(i) * n_embd, 1,
                    static_cast<size_t>(n_embd)};
    }
    result.tokens.push_back(std::move(entry));
  }
  return true;
}
#endif

inline bool llama_dart_speculative_process_compat(
    common_speculative *spec, llama_batch batch, llama_context *target_context,
    llama_context *draft_context = nullptr) {
#if LLAMADART_SPECULATIVE_HAS_COMMON_BATCH
  int32_t n_embd = 0;
  int32_t n_pos = 1;
  if (batch.embd && target_context) {
    const auto *model = llama_get_model(target_context);
    n_embd = llama_model_n_embd_inp(model);
    const auto rope = llama_model_rope_type(model);
    if (rope == LLAMA_ROPE_TYPE_MROPE || rope == LLAMA_ROPE_TYPE_IMROPE) {
      n_pos = GGML_MROPE_SECTIONS;
    }
  }
  common_batch converted;
  llama_pos first_position = 0;
  if (!batch.pos && draft_context) {
    const auto memory = llama_get_memory(draft_context);
    if (memory) {
      first_position = llama_memory_seq_pos_max(memory, 0) + 1;
    }
  }
  if (!llama_dart_copy_process_batch(batch, n_embd, n_pos, converted,
                                     first_position)) {
    return false;
  }
  return common_speculative_process(spec, converted);
#else
  (void)target_context;
  (void)draft_context;
  return common_speculative_process(spec, batch);
#endif
}

struct llama_dart_speculative_embedding_requirements {
  bool need_embd_nextn = false;
};

// Preserve the historical next-token embedding query after upstream removed
// common_speculative_need_embd_nextn. Upstream speculative implementations
// now enable their required target outputs during initialization.
inline llama_dart_speculative_embedding_requirements
llama_dart_speculative_embedding_requirements_for(
    const std::vector<common_speculative_type> &types) {
  llama_dart_speculative_embedding_requirements result;
  for (const auto type : types) {
    if (type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP) {
      result.need_embd_nextn = true;
    }
  }
  return result;
}

inline bool llama_dart_type_mask_has(uint32_t type_mask,
                                     common_speculative_type type) {
  return (type_mask & (1u << static_cast<uint32_t>(type))) != 0;
}

static inline std::vector<common_speculative_type>
llama_dart_speculative_types_from_mask(uint32_t mask) {
  // Preserve legacy caller bits when upstream adds a strategy in the middle.
  constexpr common_speculative_type types[] = {
      COMMON_SPECULATIVE_TYPE_NONE,
      COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE,
      COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,
      COMMON_SPECULATIVE_TYPE_DRAFT_MTP,
      COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,
      COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,
#if LLAMADART_SPECULATIVE_HAS_DFLASH2
      COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,
      COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR,
#endif
      COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,
      COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,
      COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,
      COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
      COMMON_SPECULATIVE_TYPE_NGRAM_CACHE,
  };
  std::vector<common_speculative_type> result;
  if (!(mask & 1u)) {
    for (size_t bit = 1; bit < sizeof(types) / sizeof(types[0]); ++bit) {
      if (mask & (1u << bit)) {
        result.push_back(types[bit]);
      }
    }
  }
  if (result.empty()) {
    result.push_back(COMMON_SPECULATIVE_TYPE_NONE);
  }
  return result;
}

static inline std::vector<common_speculative_type>
llama_dart_speculative_types_from_names(const std::vector<std::string> &names) {
  auto types = common_speculative_types_from_names(names);
  for (const auto type : types) {
    if (common_speculative_type_to_str(type) == "draft-dfly") {
      throw std::invalid_argument("unsupported speculative type: draft-dfly");
    }
  }
  return types;
}

// Block drafts yield a whole block per round, so the draft context needs one
// output per drafted token.
inline bool llama_dart_is_block_draft_type(common_speculative_type type) {
  return type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
#if LLAMADART_SPECULATIVE_HAS_DFLASH2
         type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
         type == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR ||
#endif
         type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
}

inline bool llama_dart_is_non_mtp_draft_type(common_speculative_type type) {
  return type == COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE ||
         type == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 ||
         llama_dart_is_block_draft_type(type);
}

inline bool llama_dart_type_mask_has_non_mtp_draft_context(uint32_t type_mask) {
  for (int bit = 0; bit < static_cast<int>(COMMON_SPECULATIVE_TYPE_COUNT); ++bit) {
    const auto type = static_cast<common_speculative_type>(bit);
    if (llama_dart_type_mask_has(type_mask, type) &&
        llama_dart_is_non_mtp_draft_type(type)) {
      return true;
    }
  }
  return false;
}

inline bool llama_dart_type_mask_has_draft_context(uint32_t type_mask) {
  return llama_dart_type_mask_has(type_mask, COMMON_SPECULATIVE_TYPE_DRAFT_MTP) ||
         llama_dart_type_mask_has_non_mtp_draft_context(type_mask);
}

inline int llama_dart_count_draft_context_types(uint32_t type_mask) {
  int count = 0;
  for (int bit = 0; bit < static_cast<int>(COMMON_SPECULATIVE_TYPE_COUNT); ++bit) {
    const auto type = static_cast<common_speculative_type>(bit);
    if (llama_dart_type_mask_has(type_mask, type) &&
        (type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
         llama_dart_is_non_mtp_draft_type(type))) {
      ++count;
    }
  }
  return count;
}

inline void llama_dart_apply_speculative_draft_output_limits(
    llama_context_params &context_params,
    const std::vector<common_speculative_type> &types, int32_t draft_token_max,
    bool backend_sampling) {
  context_params.n_outputs_max = 1;
  context_params.n_outputs_max_per_seq = 1;

  const bool has_block_draft =
      std::any_of(types.begin(), types.end(), [](common_speculative_type type) {
        return llama_dart_is_block_draft_type(type);
      });
  if (!has_block_draft) {
    return;
  }

  const uint32_t block_outputs =
      1u + static_cast<uint32_t>(std::max(0, draft_token_max));
  context_params.n_outputs_max = block_outputs;
  if (backend_sampling) {
    context_params.n_outputs_max_per_seq = block_outputs;
  }
}

// Strategies whose draft tokens come from the draft context's logits, which a
// backend sampler on that context can bias. DFlash2 and LiliCorr read their
// candidates from h_nextn, and the n-gram strategies have no draft context.
inline bool llama_dart_speculative_supports_draft_logit_sampler(
    const std::vector<common_speculative_type> &types) {
  return std::any_of(types.begin(), types.end(), [](common_speculative_type type) {
    return type == COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
  });
}

// Validates caller biases against the target vocabulary and merges them with
// the suppressed end-of-generation tokens into sorted, unique, nonzero
// entries, because the backend logit-bias sampler asserts each token is in
// range and writes duplicate rows racily on a GPU. Duplicates add up, and
// -INFINITY dominates any finite bias. out_suppressed receives the sorted
// tokens biased to -INFINITY. Returns false, writing nothing, for a negative
// count, missing entries, an out-of-range token, a NaN or +INFINITY bias, or
// finite biases that add up to +INFINITY.
inline bool llama_dart_normalize_speculative_logit_bias(
    const llama_logit_bias *entries, int32_t count, int32_t target_vocab_size,
    const std::vector<llama_token> &eog_tokens,
    std::vector<llama_logit_bias> &out_merged,
    std::vector<llama_token> &out_suppressed) {
  if (count < 0 || (count > 0 && entries == nullptr)) {
    return false;
  }
  std::map<llama_token, float> merged;
  for (int32_t i = 0; i < count; ++i) {
    const llama_logit_bias &entry = entries[i];
    if (entry.token < 0 || entry.token >= target_vocab_size ||
        std::isnan(entry.bias) || entry.bias == INFINITY) {
      return false;
    }
    auto inserted = merged.emplace(entry.token, entry.bias);
    if (inserted.second) {
      continue;
    }
    float &bias = inserted.first->second;
    bias = bias == -INFINITY || entry.bias == -INFINITY ? -INFINITY
                                                         : bias + entry.bias;
    if (bias == INFINITY) {
      return false;
    }
  }
  for (const llama_token token : eog_tokens) {
    merged[token] = -INFINITY;
  }
  out_merged.clear();
  out_suppressed.clear();
  for (const auto &entry : merged) {
    if (entry.second == 0.0f) {
      continue;
    }
    out_merged.push_back({entry.first, entry.second});
    if (entry.second == -INFINITY) {
      out_suppressed.push_back(entry.first);
    }
  }
  return true;
}

// The length of the longest prefix of the first limit draft tokens that
// contains no suppressed token. suppressed is sorted.
inline int32_t llama_dart_truncate_suppressed_draft(
    const std::vector<llama_token> &draft,
    const std::vector<llama_token> &suppressed, int32_t limit) {
  const int32_t end =
      std::min(static_cast<int32_t>(draft.size()), std::max(0, limit));
  for (int32_t i = 0; i < end; ++i) {
    if (std::binary_search(suppressed.begin(), suppressed.end(),
                           draft[static_cast<size_t>(i)])) {
      return i;
    }
  }
  return end;
}
