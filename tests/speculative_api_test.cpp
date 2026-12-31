#ifdef NDEBUG
#error "Wrapper contract tests require active assertions in every configuration"
#endif

#if LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH
#include "llama-model.h"
#endif

#include "gguf_file_test_support.h"
#include "llama_dart_speculative_internal.h"
#include "llama_dart_speculative_compat.h"
#include "llama_dart_wrapper.h"
#include "log.h"
#include "tiny_llama_fixture.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

template <typename T, typename = void>
struct has_moe_cache_field : std::false_type {};

template <typename T>
struct has_moe_cache_field<T, std::void_t<decltype(T::moe_cache_size)>>
    : std::true_type {};

// A failed/miswired build probe must not silently compile the guard as a no-op
// when these headers actually contain the cache budget.
static_assert(bool(LLAMADART_CONTEXT_HAS_MOE_CACHE) ==
              has_moe_cache_field<llama_context_params>::value);

template <typename T, typename = void>
struct has_moe_host_cache_field : std::false_type {};
template <typename T>
struct has_moe_host_cache_field<T, std::void_t<decltype(T::moe_cache_host_size)>>
    : std::true_type {};

static_assert(bool(LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE) ==
              has_moe_host_cache_field<llama_context_params>::value);

template <typename T, typename = void>
struct has_nextn_width : std::false_type {};
template <typename T>
struct has_nextn_width<T, std::void_t<decltype(
    llama_model_n_embd_nextn(std::declval<const T *>()))>> : std::true_type {};

static_assert(bool(LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH) ==
              has_nextn_width<llama_model>::value);

#if LLAMADART_SPECULATIVE_HAS_COMMON_BATCH
template <typename T, typename = void>
struct has_batch_state : std::false_type {};

template <typename T>
struct has_batch_state<T, std::void_t<decltype(&T::set_embd_state)>>
    : std::true_type {};

static_assert(bool(LLAMADART_SPECULATIVE_HAS_BATCH_STATE) ==
              has_batch_state<common_batch>::value);
#endif

static void test_draft_moe_cache() {
  auto target = llama_context_default_params();
  target.n_batch = 512;
  target.n_ubatch = 128;
#if LLAMADART_CONTEXT_HAS_MOE_CACHE
  target.moe_cache_size = 64 * 1024 * 1024;
#endif
#if LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE
  target.moe_cache_host_size = 32 * 1024 * 1024;
#endif
  auto draft = target;
  llama_dart_disable_draft_moe_cache(draft);
#if LLAMADART_CONTEXT_HAS_MOE_CACHE
  assert(draft.moe_cache_size == 0);
  assert(target.moe_cache_size == 64 * 1024 * 1024);
#endif
#if LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE
  assert(draft.moe_cache_host_size == 0);
  assert(target.moe_cache_host_size == 32 * 1024 * 1024);
#endif
  assert(draft.n_batch == 512 && draft.n_ubatch == 128);
  // The same operation also accepts the already-disabled/default case.
  llama_dart_disable_draft_moe_cache(draft);
  assert(draft.n_batch == 512 && draft.n_ubatch == 128);
}

static void expect_requirements(common_speculative_type type,
                                bool need_embd_nextn) {
  const auto requirements =
      llama_dart_speculative_embedding_requirements_for({type});
  assert(requirements.need_embd_nextn == need_embd_nextn);
}

static void test_nextn_query_export() {
  for (const auto types : {
           std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
           std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
           std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
           std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
           std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
           std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
           std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_DRAFT_MTP,
                                                COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
       }) {
    auto *session = new llama_dart_speculative();
    session->embedding_requirements =
        llama_dart_speculative_embedding_requirements_for(types);
    assert(llama_dart_speculative_need_embd_nextn(session) ==
           session->embedding_requirements.need_embd_nextn);
    llama_dart_speculative_free(session);
  }
}

static void expect_draft_output_limits(
    std::vector<common_speculative_type> types, int32_t draft_token_max,
    bool backend_sampling, uint32_t expected_total,
    uint32_t expected_per_sequence) {
  auto params = llama_context_default_params();
  params.n_outputs_max = 99;
  params.n_outputs_max_per_seq = 99;

  llama_dart_apply_speculative_draft_output_limits(
      params, types, draft_token_max, backend_sampling);

  assert(params.n_outputs_max == expected_total);
  assert(params.n_outputs_max_per_seq == expected_per_sequence);
}

static uint32_t type_bit(common_speculative_type type) {
  return 1u << static_cast<uint32_t>(type);
}

static void test_public_type_mask() {
  const std::vector<common_speculative_type> expected = {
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
  for (size_t bit = 0; bit < expected.size(); ++bit) {
    const std::vector<common_speculative_type> single{expected[bit]};
    assert(llama_dart_speculative_types_from_mask(1u << bit) == single);
    assert(llama_dart_speculative_types_from_names(
               {common_speculative_type_to_str(expected[bit])}) == single);
  }
  const std::vector<common_speculative_type> none{COMMON_SPECULATIVE_TYPE_NONE};
  assert(llama_dart_speculative_types_from_mask(0) == none);
  assert(llama_dart_speculative_types_from_mask(1u << expected.size()) == none);
  assert(llama_dart_speculative_types_from_mask(1u | (1u << 4)) == none);
  const std::vector<common_speculative_type> mixed{
      COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, COMMON_SPECULATIVE_TYPE_NGRAM_CACHE};
  assert(llama_dart_speculative_types_from_mask((1u << 4) | (1u << (expected.size() - 1))) == mixed);
  for (const char *name : {"draft-dfly", "mtp", "unknown"}) {
    try {
      (void)llama_dart_speculative_types_from_names({"ngram-simple", name});
      assert(false && "unsupported strategy accepted");
    } catch (const std::invalid_argument &error) {
      assert(std::strstr(error.what(), name));
    }
  }
}

static void test_mtp_zero_state_width() {
#if LLAMADART_SPECULATIVE_HAS_BATCH_STATE
#if defined(LLAMADART_TEST_CPU_BACKEND)
  assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#endif
  llama_backend_init();
  const gguf_file_test::temp_directory temp("speculative-zero-state");
  const auto path = (temp.path / "model.gguf").u8string();
  assert(tiny_llama_fixture::make_model(path.c_str(), false, true) == 0);
  auto params = llama_model_default_params();
  ggml_backend_dev_t devices[] = {nullptr};
  params.devices = devices;
  params.n_gpu_layers = 0;
  auto *model = llama_dart_model_load_from_file(path.c_str(), params);
  assert(model);
  const int32_t width = llama_model_n_embd_out(model);
  assert(width > 0);
  const auto equal = llama_dart_mtp_zero_state(model);
  assert(equal == std::vector<float>(width, 0.0f));
#if LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH
  // Exercise unequal widths without loading a full hyper-connection model.
  model->hparams.n_embd_nextn_impl = width * 2;
  assert(llama_dart_mtp_zero_state(model) == std::vector<float>(width * 2, 0.0f));
#endif
  llama_dart_exit_free(model);
#endif
}

static void test_draft_context_type_mask() {
  std::vector<common_speculative_type> external = {
      COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,
      COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK};
#if LLAMADART_SPECULATIVE_HAS_DFLASH2
  external.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2);
  external.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR);
#endif
  for (const auto type : external) {
    const uint32_t mask = type_bit(type);
    assert(llama_dart_type_mask_has_draft_context(mask));
    assert(llama_dart_type_mask_has_non_mtp_draft_context(mask));
    assert(llama_dart_count_draft_context_types(mask) == 1);
    assert(llama_dart_count_draft_context_types(
               mask | type_bit(COMMON_SPECULATIVE_TYPE_DRAFT_MTP)) == 2);
    assert(llama_dart_count_draft_context_types(
               mask | type_bit(COMMON_SPECULATIVE_TYPE_NGRAM_MOD)) == 1);
  }
  const uint32_t mtp = type_bit(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
  assert(llama_dart_type_mask_has_draft_context(mtp));
  assert(!llama_dart_type_mask_has_non_mtp_draft_context(mtp));
  for (const auto type : {COMMON_SPECULATIVE_TYPE_NONE,
                          COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,
                          COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,
                          COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,
                          COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
                          COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}) {
    assert(!llama_dart_type_mask_has_draft_context(type_bit(type)));
    assert(llama_dart_count_draft_context_types(type_bit(type)) == 0);
  }
}

static bool same_biases(const std::vector<llama_logit_bias> &actual,
                        const std::vector<llama_logit_bias> &expected) {
  return std::equal(actual.begin(), actual.end(), expected.begin(),
                    expected.end(),
                    [](const llama_logit_bias &a, const llama_logit_bias &b) {
                      return a.token == b.token && a.bias == b.bias;
                    });
}

static void test_draft_bias_rejects_invalid_input() {
  const std::vector<llama_logit_bias> sentinel = {{9, 9.0f}};
  const std::vector<llama_token> sentinel_suppressed = {9};
  const auto rejects = [&](const llama_logit_bias *entries, int32_t count) {
    auto merged = sentinel;
    auto suppressed = sentinel_suppressed;
    const bool accepted = llama_dart_normalize_speculative_logit_bias(
        entries, count, 16, {}, merged, suppressed);
    return !accepted && same_biases(merged, sentinel) &&
           suppressed == sentinel_suppressed;
  };
  const llama_logit_bias valid = {3, 1.0f};
  assert(rejects(&valid, -1));
  assert(rejects(nullptr, 1));
  for (const llama_logit_bias invalid : {
           llama_logit_bias{-1, 1.0f}, llama_logit_bias{16, 1.0f},
           llama_logit_bias{3, NAN}, llama_logit_bias{3, INFINITY}}) {
    const llama_logit_bias entries[] = {valid, invalid};
    assert(rejects(entries, 2));
  }
  const llama_logit_bias overflow[] = {{3, 3e38f}, {3, 3e38f}};
  assert(rejects(overflow, 2));

  std::vector<llama_logit_bias> merged;
  std::vector<llama_token> suppressed;
  assert(llama_dart_normalize_speculative_logit_bias(nullptr, 0, 16, {}, merged,
                                                     suppressed));
  assert(merged.empty() && suppressed.empty());
}

static void test_draft_bias_merges_and_suppresses() {
  const llama_logit_bias entries[] = {
      {7, 1.5f},  {2, 4.0f},   {7, 2.0f},   {5, -INFINITY}, {5, 9.0f},
      {11, 1.0f}, {11, -1.0f}, {12, -3e38f}, {12, -3e38f},  {15, 2.0f},
  };
  std::vector<llama_logit_bias> merged;
  std::vector<llama_token> suppressed;
  assert(llama_dart_normalize_speculative_logit_bias(
      entries, 10, 16, {2, 14}, merged, suppressed));
  // Duplicates add up, -INFINITY dominates a finite bias on its token, an
  // end-of-generation token overrides a caller bias, a net-zero entry is
  // dropped, and the result is sorted and unique.
  assert(same_biases(merged, {{2, -INFINITY},
                              {5, -INFINITY},
                              {7, 3.5f},
                              {12, -INFINITY},
                              {14, -INFINITY},
                              {15, 2.0f}}));
  assert((suppressed == std::vector<llama_token>{2, 5, 12, 14}));
}

static void test_draft_logit_sampler_strategies() {
  for (const auto type :
       {COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, COMMON_SPECULATIVE_TYPE_DRAFT_MTP,
        COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,
        COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK}) {
    assert(llama_dart_speculative_supports_draft_logit_sampler({type}));
    assert(llama_dart_speculative_supports_draft_logit_sampler(
        {COMMON_SPECULATIVE_TYPE_NGRAM_MOD, type}));
  }
  std::vector<common_speculative_type> others = {
      COMMON_SPECULATIVE_TYPE_NONE,          COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,
      COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,
      COMMON_SPECULATIVE_TYPE_NGRAM_MOD,     COMMON_SPECULATIVE_TYPE_NGRAM_CACHE};
#if LLAMADART_SPECULATIVE_HAS_DFLASH2
  others.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2);
  others.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR);
#endif
  for (const auto type : others) {
    assert(!llama_dart_speculative_supports_draft_logit_sampler({type}));
  }
}

static void test_draft_truncation() {
  constexpr llama_token a = 4, b = 6, eog = 2;
  const std::vector<llama_token> suppressed = {eog, 9};
  assert(llama_dart_truncate_suppressed_draft({a, eog, b}, suppressed, 3) == 1);
  assert(llama_dart_truncate_suppressed_draft({eog, a}, suppressed, 2) == 0);
  assert(llama_dart_truncate_suppressed_draft({a, b, eog}, suppressed, 2) == 2);
  assert(llama_dart_truncate_suppressed_draft({a, b}, {}, 5) == 2);
  assert(llama_dart_truncate_suppressed_draft({a, b}, {}, 0) == 0);
}

static llama_dart_speculative *make_generic_contract_backend(common_speculative_type type) {
  common_params_speculative params;
  params.types = {type};
  params.ngram_simple.size_n = 1;
  params.ngram_simple.size_m = 4;
  params.ngram_map_k.size_n = 1;
  params.ngram_map_k.size_m = 4;
  params.ngram_map_k.min_hits = 1;

  auto *mtp = new llama_dart_speculative();
  mtp->spec = common_speculative_init(params, 1);
  assert(mtp->spec != nullptr);
  return mtp;
}

static const std::vector<llama_token> kDraftPrompt = {
    99, 10, 11, 12, 13, 14, 42, 43, 44, 45, 46, 47,
};

#if LLAMADART_SPECULATIVE_HAS_COMMON_BATCH
static void test_generic_process_batch() {
  auto batch = llama_batch_init(2, 0, 1);
  batch.n_tokens = 2;
  for (int32_t i = 0; i < 2; ++i) {
    batch.token[i] = 42 + i;
    batch.pos[i] = 8 + i;
    batch.n_seq_id[i] = 1;
    batch.seq_id[i][0] = 0;
    batch.logits[i] = i == 0;
  }
  common_batch converted;
  assert(llama_dart_copy_process_batch(batch, 0, 1, converted));
  assert(converted.size() == 2 && converted.n_pos == 1);
  for (int32_t i = 0; i < 2; ++i) {
    const auto &entry = converted.tokens[i];
    assert(entry.id == batch.token[i] && entry.pos[0] == batch.pos[i]);
    assert(entry.seq_id == 0 && entry.seq_ids_extra.empty());
    assert(entry.output == (i == 0) && entry.embd.data == nullptr);
  }
  auto missing = batch;
  missing.logits = nullptr;
  assert(llama_dart_copy_process_batch(missing, 0, 1, converted));
  assert(!converted.tokens[0].output && converted.tokens[1].output);
  missing = batch;
  missing.pos = nullptr;
  missing.seq_id = nullptr;
  missing.n_seq_id = nullptr;
  assert(llama_dart_copy_process_batch(missing, 0, 1, converted, 15));
  assert(converted.tokens[0].pos[0] == 15 && converted.tokens[1].pos[0] == 16);
  assert(converted.tokens[0].seq_id == 0 && converted.tokens[1].seq_id == 0);
  missing = batch;
  missing.token = nullptr;
  assert(!llama_dart_copy_process_batch(missing, 0, 1, converted));
  missing = batch;
  missing.n_seq_id = nullptr;
  assert(!llama_dart_copy_process_batch(missing, 0, 1, converted));
  batch.n_seq_id[0] = 0;
  assert(!llama_dart_copy_process_batch(batch, 0, 1, converted));
  batch.n_seq_id[0] = 1;
  batch.seq_id[0][0] = 1;
  assert(!llama_dart_copy_process_batch(batch, 0, 1, converted));
  batch.seq_id[0][0] = 0;

  // Both draftless backends use the exported generic batch conversion path.
  for (auto type : {COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,
                    COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE}) {
    auto *session = make_generic_contract_backend(type);
    assert(llama_dart_speculative_process_batch(session, batch));
    assert(!llama_dart_speculative_process_batch(session, missing));
    llama_dart_speculative_free(session);
  }
  llama_batch_free(batch);

  float embeddings[] = {1, 2, 3, 4, 5, 6};
  llama_pos positions[] = {10, 11, 20, 21, 30, 31, 40, 41};
  int32_t counts[] = {1, 1};
  llama_seq_id sequence = 0;
  llama_seq_id *sequences[] = {&sequence, &sequence};
  int8_t outputs[] = {0, 1};
  llama_batch media{2, nullptr, embeddings, positions, counts, sequences, outputs};
  assert(llama_dart_copy_process_batch(media, 3, 4, converted));
  assert(converted.n_pos == 4);
  for (int32_t i = 0; i < 2; ++i) {
    const auto &entry = converted.tokens[i];
    assert(entry.id == LLAMA_TOKEN_NULL);
    assert(entry.embd.data == embeddings + i * 3);
    assert(entry.embd.n_rows == 1 && entry.embd.n_embd == 3);
    for (int32_t p = 0; p < 4; ++p) {
      assert(entry.pos[p] == positions[p * 2 + i]);
    }
    assert(entry.output == (i == 1));
  }
  assert(!llama_dart_copy_process_batch(media, 0, 4, converted));
  media.logits = nullptr;
  assert(llama_dart_copy_process_batch(media, 3, 4, converted));
  assert(converted.tokens[0].output && converted.tokens[1].output);
  auto missing_media_position = media;
  missing_media_position.pos = nullptr;
  assert(!llama_dart_copy_process_batch(missing_media_position, 3, 4, converted));
  assert(!llama_dart_copy_process_batch(media, 3, 2, converted));
  media.n_tokens = -1;
  assert(!llama_dart_copy_process_batch(media, 3, 4, converted));
  assert(llama_dart_copy_process_batch(llama_batch{}, 0, 1, converted));
  assert(converted.size() == 0);
}
#endif

static int32_t generic_contract_draft(llama_dart_speculative *mtp, int32_t draft_token_max,
                                  llama_token *out_tokens,
                                  int32_t out_capacity) {
  return llama_dart_speculative_draft(
      mtp, 0, static_cast<llama_pos>(kDraftPrompt.size()), 42,
      kDraftPrompt.data(), static_cast<int32_t>(kDraftPrompt.size()),
      draft_token_max, out_tokens, out_capacity);
}

static void test_generic_accept_requires_draft() {
  auto *mtp = make_generic_contract_backend(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
  llama_dart_speculative_accept(mtp, 0, 1);
  llama_dart_speculative_free(mtp);

  mtp = make_generic_contract_backend(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
  const std::vector<llama_token> no_match = {1, 2, 3, 4, 5, 6, 7, 8};
  llama_token output[4] = {};
  assert(llama_dart_speculative_draft(mtp, 0, static_cast<llama_pos>(no_match.size()),
                              99, no_match.data(),
                              static_cast<int32_t>(no_match.size()), 4, output,
                              4) == 0);
  llama_dart_speculative_accept(mtp, 0, 1);
  llama_dart_speculative_free(mtp);
}

static void test_generic_draft_clamps_and_failed_draft() {
  auto *mtp = make_generic_contract_backend(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
  assert(llama_dart_speculative_begin(mtp, 0, kDraftPrompt.data(),
                              static_cast<int32_t>(kDraftPrompt.size())));
  llama_token output[6] = {};
  assert(generic_contract_draft(mtp, 6, output, 2) == 2);
  llama_dart_speculative_free(mtp);

  mtp = make_generic_contract_backend(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
  assert(llama_dart_speculative_begin(mtp, 0, kDraftPrompt.data(),
                                      static_cast<int32_t>(kDraftPrompt.size())));
  assert(generic_contract_draft(mtp, 6, output, 3) == 3);
  llama_dart_speculative_free(mtp);

  mtp = make_generic_contract_backend(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
  assert(llama_dart_speculative_begin(mtp, 0, kDraftPrompt.data(),
                              static_cast<int32_t>(kDraftPrompt.size())));
  assert(generic_contract_draft(mtp, 2, output, 6) == 2);
  llama_dart_speculative_free(mtp);

  mtp = make_generic_contract_backend(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
  assert(llama_dart_speculative_begin(mtp, 0, kDraftPrompt.data(),
                              static_cast<int32_t>(kDraftPrompt.size())));
  assert(generic_contract_draft(mtp, 4, output, 6) == 4);
  assert(mtp->has_last_draft);
  assert(generic_contract_draft(mtp, 4, nullptr, 6) == -1);
  assert(!mtp->has_last_draft);
  llama_dart_speculative_accept(mtp, 0, 0);
  assert(!mtp->has_last_draft);
  llama_dart_speculative_free(mtp);
}

static void test_generic_repeated_accept_and_sequence_validation() {
  auto *mtp = make_generic_contract_backend(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
  assert(!llama_dart_speculative_begin(mtp, -1, kDraftPrompt.data(),
                               static_cast<int32_t>(kDraftPrompt.size())));
  assert(!llama_dart_speculative_begin(mtp, 1, kDraftPrompt.data(),
                               static_cast<int32_t>(kDraftPrompt.size())));
  assert(llama_dart_speculative_begin(mtp, 0, kDraftPrompt.data(),
                              static_cast<int32_t>(kDraftPrompt.size())));

  llama_token output[4] = {};
  assert(llama_dart_speculative_draft(
             mtp, -1, static_cast<llama_pos>(kDraftPrompt.size()), 42,
             kDraftPrompt.data(), static_cast<int32_t>(kDraftPrompt.size()), 4,
             output, 4) == -1);
  assert(llama_dart_speculative_draft(
             mtp, 1, static_cast<llama_pos>(kDraftPrompt.size()), 42,
             kDraftPrompt.data(), static_cast<int32_t>(kDraftPrompt.size()), 4,
             output, 4) == -1);

  assert(generic_contract_draft(mtp, 4, output, 4) == 4);
  assert(mtp->has_last_draft);
  llama_dart_speculative_accept(mtp, -1, 0);
  llama_dart_speculative_accept(mtp, 1, 0);
  assert(mtp->has_last_draft);
  llama_dart_speculative_accept(mtp, 0, 1);
  assert(!mtp->has_last_draft);
  llama_dart_speculative_accept(mtp, 0, 0);
  assert(!mtp->has_last_draft);
  llama_dart_speculative_free(mtp);
}

// Optional model-backed guard qualification: a small ordinary decoder is
// enough to check caller-state preservation, but does not qualify MTP output.
static void test_mtp_fresh_target_contract(const char *model_path,
                                          const char *mtp_path) {
  llama_backend_init();
  auto model_params = llama_model_default_params();
  ggml_backend_dev_t devices[] = {nullptr};
  model_params.devices = devices;
  model_params.n_gpu_layers = 0;
  auto *model = llama_model_load_from_file(model_path, model_params);
  assert(model != nullptr);
  llama_model *draft_model = nullptr;
  if (mtp_path != nullptr) {
    model_params.load_mtp = true;
    draft_model = llama_model_load_from_file(mtp_path, model_params);
    assert(draft_model != nullptr);
  }
  auto params = llama_context_default_params();
  params.n_ctx = 256;
  params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
  params.n_batch = 32;
  params.n_ubatch = 32;
  params.n_seq_max = 2;
  params.n_threads = 2;
  params.n_threads_batch = 2;
  auto *target = llama_init_from_model(model, params);
  assert(target != nullptr);
  const auto memory = llama_get_memory(target);
  assert(llama_dart_mtp_target_is_empty(target));

  auto batch = llama_batch_init(2, 0, 1);
  batch.n_tokens = 2;
  for (int32_t i = 0; i < 2; ++i) {
    batch.token[i] = 1;
    batch.pos[i] = i;
    batch.n_seq_id[i] = 1;
    batch.logits[i] = i == 1;
  }
  for (llama_seq_id sequence = 0; sequence < 2; ++sequence) {
    for (int32_t i = 0; i < 2; ++i) {
      batch.seq_id[i][0] = sequence;
    }
    assert(llama_decode(target, batch) == 0);
    assert(!llama_dart_mtp_target_is_empty(target));
    const size_t state_size = llama_state_get_size(target);
    std::vector<uint8_t> before(state_size), after(state_size);
    assert(llama_state_get_data(target, before.data(), before.size()) ==
           state_size);
    llama_dart_speculative_params speculative_params{};
    speculative_params.type_names = "draft-mtp";
    auto *speculative = llama_dart_speculative_init(
        model, draft_model, target, params, &speculative_params);
    assert(speculative == nullptr);
    assert(llama_state_get_size(target) == state_size);
    assert(llama_state_get_data(target, after.data(), after.size()) ==
           state_size);
    assert(before == after);
    assert(llama_memory_seq_pos_max(memory, sequence) == 1);

    // These strategies already support populated targets. The MTP probe must
    // not erase their prompt or impose its initialization precondition.
    for (const auto *type : {"ngram-simple", "draft-simple"}) {
      speculative_params.type_names = type;
      speculative = llama_dart_speculative_init(model, model, target, params,
                                                &speculative_params);
      assert(speculative != nullptr);
      assert(llama_memory_seq_pos_max(memory, sequence) == 1);
      llama_dart_speculative_free(speculative);
      assert(llama_memory_seq_pos_max(memory, sequence) == 1);
    }
    llama_memory_clear(memory, true);
    assert(llama_dart_mtp_target_is_empty(target));
  }
  llama_batch_free(batch);
  llama_free(target);
  if (draft_model != nullptr) {
    llama_model_free(draft_model);
  }
  llama_model_free(model);
  llama_backend_free();
  std::puts("MTP fresh-target rejection and non-MTP preservation passed (not "
            "MTP model qualification)");
}

static void test_mtp_generation(llama_model *model, llama_context *target,
                                llama_context_params params,
                                llama_dart_speculative *speculative) {
  constexpr int32_t output_count = 16;
  const auto greedy = [](llama_context *context, int32_t index) {
    const float *logits = llama_get_logits_ith(context, index);
    assert(logits != nullptr);
    const auto vocabulary = llama_model_get_vocab(llama_get_model(context));
    const int32_t count = llama_vocab_n_tokens(vocabulary);
    return static_cast<llama_token>(
        std::max_element(logits, logits + count) - logits);
  };
  const auto decode = [](llama_context *context,
                         const std::vector<llama_token> &tokens,
                         llama_pos position,
                         llama_dart_speculative *spec) {
    auto batch = llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 1);
    batch.n_tokens = static_cast<int32_t>(tokens.size());
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
      batch.token[i] = tokens[i];
      batch.pos[i] = position + i;
      batch.n_seq_id[i] = 1;
      batch.seq_id[i][0] = 0;
      batch.logits[i] = true;
    }
    assert(llama_decode(context, batch) == 0);
    if (spec) {
      assert(llama_dart_speculative_process_batch(spec, batch));
    }
    llama_batch_free(batch);
  };

  std::vector<llama_token> prompt = {1, 3, 4, 5};
  auto *baseline = llama_init_from_model(model, params);
  assert(baseline != nullptr);
  decode(baseline, prompt, 0, nullptr);
  std::vector<llama_token> expected;
  auto next = greedy(baseline, -1);
  for (int32_t i = 0; i < output_count; ++i) {
    expected.push_back(next);
    decode(baseline, {next}, static_cast<llama_pos>(prompt.size()) + i,
           nullptr);
    next = greedy(baseline, -1);
  }
  llama_free(baseline);

  assert(llama_dart_mtp_target_is_empty(target));
  decode(target, prompt, 0, speculative);
  assert(llama_dart_speculative_begin(speculative, 0, prompt.data(),
                                      static_cast<int32_t>(prompt.size())));
  next = greedy(target, -1);
  auto past = static_cast<llama_pos>(prompt.size());
  std::vector<llama_token> actual;
  int32_t drafted = 0;
  while (actual.size() < expected.size()) {
    llama_token candidate = LLAMA_TOKEN_NULL;
    assert(llama_dart_speculative_draft(
               speculative, 0, past, next, prompt.data(),
               static_cast<int32_t>(prompt.size()), 1, &candidate, 1) == 1);
    ++drafted;
    assert(llama_memory_seq_rm(
        llama_get_memory(llama_dart_speculative_get_draft_context(speculative)),
        0, past, -1));
    decode(target, {next, candidate}, past, speculative);
    const auto verified = greedy(target, 0);
    const bool accepted = candidate == verified;
    actual.push_back(next);
    prompt.push_back(next);
    if (accepted) {
      if (actual.size() < expected.size()) actual.push_back(candidate);
      prompt.push_back(candidate);
    }
    next = accepted ? greedy(target, 1) : verified;
    llama_dart_speculative_accept(speculative, 0, accepted ? 1 : 0);
    past += accepted ? 2 : 1;
    assert(llama_memory_seq_rm(llama_get_memory(target), 0, past, -1));
    assert(llama_memory_seq_rm(
        llama_get_memory(llama_dart_speculative_get_draft_context(speculative)),
        0, past, -1));
  }
  assert(drafted > 0);
  assert(actual == expected);
  std::puts("MTP greedy generation matches baseline after rollback probing");
}

static void test_mtp_rollback_probe(const char *model_path,
                                    const char *mtp_path) {
  llama_backend_init();
  auto model_params = llama_model_default_params();
  ggml_backend_dev_t devices[] = {nullptr};
  model_params.devices = devices;
  model_params.n_gpu_layers = 0;
  auto *model = llama_model_load_from_file(model_path, model_params);
  model_params.load_mtp = true;
  auto *draft_model = llama_model_load_from_file(mtp_path, model_params);
  assert(model != nullptr && draft_model != nullptr);
  auto params = llama_context_default_params();
  params.n_ctx = 256;
  params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
  params.n_batch = 32;
  params.n_ubatch = 32;
  params.n_threads = params.n_threads_batch = 2;
  auto *target = llama_init_from_model(model, params);
  assert(target != nullptr);
  llama_dart_speculative_params speculative_params{};
  speculative_params.type_names = "draft-mtp";
  auto *speculative = llama_dart_speculative_init(model, draft_model, target,
                                                  params, &speculative_params);
  assert(speculative != nullptr);
  assert(llama_dart_speculative_get_draft_context(speculative) != nullptr);
  llama_dart_speculative_free(speculative);
  assert(llama_dart_mtp_target_is_empty(target));

  // A failed real decode rejects the pair. Abort each context in turn to
  // check cleanup and recovery, including shared target memory.
  const ggml_abort_callback abort = [](void *) { return true; };
  for (const bool abort_target : {true, false}) {
    llama_set_abort_callback(target, abort_target ? abort : nullptr, nullptr);
    params.abort_callback = abort_target ? nullptr : abort;
    speculative = llama_dart_speculative_init(model, draft_model, target,
                                              params, &speculative_params);
    assert(speculative == nullptr);
    assert(llama_dart_mtp_target_is_empty(target));
  }
  llama_set_abort_callback(target, nullptr, nullptr);
  params.abort_callback = nullptr;
  // Failure must not poison the target or prevent a later valid MTP init.
  speculative = llama_dart_speculative_init(model, draft_model, target, params,
                                            &speculative_params);
  assert(speculative != nullptr);
  test_mtp_generation(model, target, params, speculative);
  llama_dart_speculative_free(speculative);
  llama_free(target);
  llama_model_free(draft_model);
  llama_model_free(model);
  llama_backend_free();
  std::puts("MTP component rollback acceptance, per-context rejection, and "
            "recovery passed");
}

// Optional trained recurrent target coverage. The independent generated head
// isolates rollback classification from model-family/dimension compatibility.
static void test_mtp_recurrent_rollback_types(const char *target_path,
                                             const char *draft_path) {
  llama_backend_init();
  auto model_params = llama_model_default_params();
  ggml_backend_dev_t devices[] = {nullptr};
  model_params.devices = devices;
  model_params.n_gpu_layers = 0;
  auto *model = llama_model_load_from_file(target_path, model_params);
  model_params.load_mtp = true;
  auto *draft_model = llama_model_load_from_file(draft_path, model_params);
  assert(model != nullptr && draft_model != nullptr);
  for (const uint32_t snapshots : {0u, 2u}) {
    auto params = llama_context_default_params();
    params.n_ctx = 128;
    params.n_batch = params.n_ubatch = 8;
    params.n_threads = params.n_threads_batch = 2;
    params.n_rs_seq = snapshots;
    auto *target = llama_init_from_model(model, params);
    assert(target != nullptr);
    assert(llama_n_rs_seq(target) == snapshots);
    params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    params.ctx_other = target;
    params.n_rs_seq = 0;
    auto *draft = llama_init_from_model(draft_model, params);
    assert(draft != nullptr);
    const auto types = llama_dart_mtp_probe_rollback(target, draft);
    assert(types.first == (snapshots == 0 ? COMMON_CONTEXT_SEQ_RM_TYPE_FULL
                                        : COMMON_CONTEXT_SEQ_RM_TYPE_RS));
    assert(types.second == COMMON_CONTEXT_SEQ_RM_TYPE_PART);
    assert(llama_dart_mtp_target_is_empty(target));
    assert(llama_dart_mtp_target_is_empty(draft));
    llama_free(draft);
    llama_free(target);
  }
  llama_model_free(draft_model);
  llama_model_free(model);
  llama_backend_free();
  std::puts("Recurrent FULL/RS probe classification and cleanup passed (not "
            "MTP-family qualification)");
}

static llama_model *load_bias_model(const char *path, bool load_mtp = false,
                                   ggml_backend_dev_t gpu = nullptr) {
  auto model_params = llama_model_default_params();
  ggml_backend_dev_t devices[] = {gpu, nullptr};
  model_params.devices = devices;
  model_params.n_gpu_layers = gpu == nullptr ? 0 : 99;
  model_params.load_mtp = load_mtp;
  auto *model = llama_model_load_from_file(path, model_params);
  assert(model != nullptr);
  return model;
}

static llama_context_params draft_bias_context_params() {
  auto params = llama_context_default_params();
  params.n_ctx = 256;
  params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
  params.n_batch = params.n_ubatch = 32;
  params.n_threads = params.n_threads_batch = 2;
  return params;
}

struct draft_bias_case {
  const char *type_names = "draft-simple";
  bool backend_sampling = false;
  std::vector<llama_logit_bias> biases;
  bool ignore_eos = false;
  bool supports_logit_sampler = true;
  int32_t max_tokens = 1;
  llama_token favored_token = LLAMA_TOKEN_NULL;
  llama_token natural_token = LLAMA_TOKEN_NULL;
};

static std::vector<llama_token> draft_with_bias(llama_model *model,
                                               llama_model *draft_model,
                                               const draft_bias_case &config) {
  const auto params = draft_bias_context_params();
  auto *target = llama_init_from_model(model, params);
  assert(target != nullptr);
  llama_dart_speculative_params speculative_params{};
  speculative_params.type_names = config.type_names;
  speculative_params.draft_token_max = 4;
  speculative_params.backend_sampling = config.backend_sampling;
  auto *speculative = llama_dart_speculative_init_ext(
      model, draft_model, target, params, &speculative_params,
      config.biases.data(), static_cast<int32_t>(config.biases.size()),
      config.ignore_eos);
  assert(speculative != nullptr);
  assert((speculative->draft_sampler_chain != nullptr) ==
         (config.supports_logit_sampler &&
          (!config.biases.empty() || config.ignore_eos)));

  std::vector<llama_token> prompt = {1, 3, 4, 5};
  auto batch = llama_batch_init(static_cast<int32_t>(prompt.size()), 0, 1);
  batch.n_tokens = static_cast<int32_t>(prompt.size());
  for (int32_t i = 0; i < batch.n_tokens; ++i) {
    batch.token[i] = prompt[static_cast<size_t>(i)];
    batch.pos[i] = i;
    batch.n_seq_id[i] = 1;
    batch.seq_id[i][0] = 0;
    batch.logits[i] = true;
  }
  assert(llama_decode(target, batch) == 0);
  assert(llama_dart_speculative_process_batch(speculative, batch));
  llama_batch_free(batch);
  assert(llama_dart_speculative_begin(speculative, 0, prompt.data(),
                                      static_cast<int32_t>(prompt.size())));
  std::vector<llama_token> drafted(config.max_tokens);
  const int32_t count = llama_dart_speculative_draft(
      speculative, 0, static_cast<llama_pos>(prompt.size()), 6, prompt.data(),
      static_cast<int32_t>(prompt.size()), config.max_tokens, drafted.data(),
      config.max_tokens);
  assert(count >= 0 && count <= config.max_tokens);
  drafted.resize(static_cast<size_t>(count));
  if (count > 0) {
    llama_dart_speculative_accept(speculative, 0, 0);
  }
  llama_dart_speculative_free(speculative);
  llama_free(target);
  return drafted;
}

// Biases reach the logits that a draft model's drafter samples: a strong
// bias makes a token the draft, -INFINITY removes the natural one, and
// ignore_eos removes end-of-generation tokens even against a caller bias.
static void expect_draft_logit_bias(llama_model *model, llama_model *draft_model,
                                    draft_bias_case config,
                                    const std::vector<llama_token> &eog) {
  const auto with = [&](std::vector<llama_logit_bias> biases, bool ignore_eos) {
    config.biases = std::move(biases);
    config.ignore_eos = ignore_eos;
    const auto drafted = draft_with_bias(model, draft_model, config);
    if (drafted.empty()) {
      return LLAMA_TOKEN_NULL;
    }
    assert(drafted.size() > 1 || config.max_tokens == 1);
    return drafted.front();
  };
  const llama_token natural = with({}, false);
  assert(natural != LLAMA_TOKEN_NULL);
  assert(std::find(eog.begin(), eog.end(), natural) == eog.end());
  assert(config.natural_token == LLAMA_TOKEN_NULL ||
         natural == config.natural_token);

  const llama_token favored = config.favored_token != LLAMA_TOKEN_NULL
                                  ? config.favored_token
                                  : natural == 7 ? 8 : 7;
  assert(natural != favored);
  assert(with({{favored, 1000.0f}}, false) == favored);

  const llama_token replacement = with({{natural, -INFINITY}}, false);
  assert(replacement != LLAMA_TOKEN_NULL && replacement != natural);

  for (const llama_token token : eog) {
    assert(with({{token, 1000.0f}}, false) == token);
    const llama_token suppressed = with({{token, 1000.0f}}, true);
    assert(suppressed != LLAMA_TOKEN_NULL);
    assert(std::find(eog.begin(), eog.end(), suppressed) == eog.end());
  }
}

// An invalid bias is refused before the target or the draft is touched.
static void test_draft_bias_refuses_invalid_init(llama_model *model) {
  const auto params = draft_bias_context_params();
  auto *target = llama_init_from_model(model, params);
  assert(target != nullptr);
  llama_dart_speculative_params speculative_params{};
  speculative_params.type_names = "draft-simple";
  const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
  const llama_logit_bias out_of_range = {n_vocab, 1.0f};
  const llama_logit_bias positive_infinity = {3, INFINITY};
  for (const auto &arguments :
       {std::make_pair(&out_of_range, 1), std::make_pair(&positive_infinity, 1),
        std::make_pair(&out_of_range, -1),
        std::make_pair(static_cast<const llama_logit_bias *>(nullptr), 1)}) {
    assert(llama_dart_speculative_init_ext(model, model, target, params,
                                           &speculative_params, arguments.first,
                                           arguments.second, true) == nullptr);
    assert(llama_dart_last_error() == nullptr);
    assert(llama_dart_mtp_target_is_empty(target));
  }
  llama_free(target);
}

static int32_t ngram_draft(llama_dart_speculative *speculative,
                           const std::vector<llama_token> &prompt,
                           std::vector<llama_token> &out) {
  out.assign(4, LLAMA_TOKEN_NULL);
  const int32_t count = llama_dart_speculative_draft(
      speculative, 0, static_cast<llama_pos>(prompt.size()), 42, prompt.data(),
      static_cast<int32_t>(prompt.size()), 4, out.data(), 4);
  assert(count >= 0);
  out.resize(static_cast<size_t>(count));
  return count;
}

// An n-gram draft copies prompt tokens, so suppression cuts it before the
// first suppressed token. A draft cut to nothing is accepted as zero tokens,
// which makes ngram-map-k stop drafting from that key.
static void test_ngram_draft_suppression(llama_model *model, llama_token eog) {
  const auto params = draft_bias_context_params();
  auto *target = llama_init_from_model(model, params);
  assert(target != nullptr);
  llama_dart_speculative_params speculative_params{};
  speculative_params.type_names = "ngram-map-k";
  speculative_params.ngram_size_n = 1;
  speculative_params.ngram_size_m = 4;
  speculative_params.ngram_min_hits = 1;
  const auto session = [&](std::vector<llama_logit_bias> biases,
                           bool ignore_eos,
                           const std::vector<llama_token> &prompt) {
    auto *speculative = llama_dart_speculative_init_ext(
        model, nullptr, target, params, &speculative_params, biases.data(),
        static_cast<int32_t>(biases.size()), ignore_eos);
    assert(speculative != nullptr);
    assert(llama_dart_speculative_begin(speculative, 0, prompt.data(),
                                        static_cast<int32_t>(prompt.size())));
    return speculative;
  };
  std::vector<llama_token> drafted;

  static unsigned internal_accepts = 0;
  internal_accepts = 0;
  llama_dart_test_speculative_set_internal_accept_hook(
      [] { ++internal_accepts; });
  const std::vector<llama_token> no_match = {1, 3, 4, 5};
  auto *speculative = session({}, false, no_match);
  assert(ngram_draft(speculative, no_match, drafted) == 0);
  assert(drafted.empty() && !speculative->has_last_draft);
  assert(internal_accepts == 0);
  llama_dart_speculative_free(speculative);

  auto prompt = kDraftPrompt;
  speculative = session({}, true, prompt);
  assert(ngram_draft(speculative, prompt, drafted) == 4);
  assert((drafted == std::vector<llama_token>{43, 44, 45, 46}));
  llama_dart_speculative_free(speculative);

  speculative = session({{45, -INFINITY}, {43, 2.0f}}, false, prompt);
  assert(ngram_draft(speculative, prompt, drafted) == 2);
  assert((drafted == std::vector<llama_token>{43, 44}));
  llama_dart_speculative_free(speculative);

  prompt[8] = eog;
  speculative = session({}, false, prompt);
  assert(ngram_draft(speculative, prompt, drafted) == 4);
  assert((drafted == std::vector<llama_token>{43, eog, 45, 46}));
  llama_dart_speculative_free(speculative);
  speculative = session({}, true, prompt);
  assert(ngram_draft(speculative, prompt, drafted) == 1);
  assert((drafted == std::vector<llama_token>{43}));
  llama_dart_speculative_free(speculative);

  prompt = kDraftPrompt;
  prompt[7] = eog;
  speculative = session({}, true, prompt);
  assert(ngram_draft(speculative, prompt, drafted) == 0);
  assert(!speculative->has_last_draft);
  assert(internal_accepts == 1);
  llama_dart_test_speculative_set_internal_accept_hook(nullptr);
  // The key comes round again, now followed by an unsuppressed token, but the
  // zero acceptance recorded for it leaves nothing to draft.
  auto unsuppressed = kDraftPrompt;
  unsuppressed[7] = 50;
  unsuppressed.insert(unsuppressed.end(), {43, 42});
  assert(ngram_draft(speculative, unsuppressed, drafted) == 0);
  llama_dart_speculative_free(speculative);
  speculative = session({}, true, kDraftPrompt);
  assert(ngram_draft(speculative, kDraftPrompt, drafted) == 4);
  assert(ngram_draft(speculative, unsuppressed, drafted) == 4);
  assert((drafted == std::vector<llama_token>{50, 44, 45, 46}));
  llama_dart_speculative_free(speculative);

  llama_free(target);
}

static void test_draft_bias(const char *eog_model_path) {
  llama_backend_init();
  auto *model = load_bias_model(eog_model_path);
  const auto *vocab = llama_model_get_vocab(model);
  std::vector<llama_token> eog;
  for (llama_token token = 0; token < llama_vocab_n_tokens(vocab); ++token) {
    if (llama_vocab_is_eog(vocab, token)) eog.push_back(token);
  }
  assert(eog.size() > 1);
  test_draft_bias_refuses_invalid_init(model);
  draft_bias_case config;
  for (const bool backend_sampling : {false, true}) {
    config.backend_sampling = backend_sampling;
    expect_draft_logit_bias(model, model, config, eog);
  }
  test_ngram_draft_suppression(model, eog.back());
  llama_model_free(model);
  llama_backend_free();
  std::puts("draft-simple and n-gram draft biases passed");
}

static void test_draft_bias_short_vocab(const char *target_path,
                                        const char *draft_path) {
  llama_backend_init();
  auto *model = load_bias_model(target_path);
  auto *draft_model = load_bias_model(draft_path);
  const auto vocab_size = [](const llama_model *m) {
    return llama_vocab_n_tokens(llama_model_get_vocab(m));
  };
  const llama_token target_only_token = vocab_size(draft_model);
  assert(target_only_token < vocab_size(model));

  const auto params = draft_bias_context_params();
  auto *target = llama_init_from_model(model, params);
  assert(target != nullptr);
  llama_dart_speculative_params speculative_params{};
  speculative_params.type_names = "draft-simple";
  speculative_params.draft_token_max = 4;
  const llama_logit_bias bias = {target_only_token, 1000.0f};
  auto *speculative = llama_dart_speculative_init_ext(
      model, draft_model, target, params, &speculative_params, &bias, 1, false);
  assert(speculative != nullptr);
  assert(speculative->draft_sampler_chain == nullptr);
  llama_dart_speculative_free(speculative);
  llama_free(target);
  llama_model_free(draft_model);
  llama_model_free(model);
  llama_backend_free();
}

static void test_mtp_draft_bias(const char *target_path, const char *mtp_path,
                                bool metal = false) {
  llama_backend_init();
  ggml_backend_dev_t gpu = nullptr;
  if (metal) {
    const auto backend = ggml_backend_reg_by_name("MTL");
    assert(backend != nullptr && ggml_backend_reg_dev_count(backend) > 0);
    gpu = ggml_backend_reg_dev_get(backend, 0);
    assert(gpu != nullptr);
  }
  auto *model = load_bias_model(target_path, false, gpu);
  auto *draft_model = load_bias_model(mtp_path, true, gpu);
  const auto *vocab = llama_model_get_vocab(model);
  std::vector<llama_token> eog;
  for (llama_token token = 0; token < llama_vocab_n_tokens(vocab); ++token) {
    if (llama_vocab_is_eog(vocab, token)) eog.push_back(token);
  }
  assert(!eog.empty());
  draft_bias_case config;
  config.type_names = "draft-mtp";
  // With backend sampling the bias chain replaces the one upstream attaches.
  for (const bool backend_sampling : {false, true}) {
    config.backend_sampling = backend_sampling;
    expect_draft_logit_bias(model, draft_model, config, eog);
  }
  llama_model_free(draft_model);
  llama_model_free(model);
  llama_backend_free();
  std::puts(metal ? "MTP draft biases passed on Metal"
                  : "MTP draft biases passed on CPU");
}

static void test_arch_draft_bias(const char *type, const char *target_path,
                                 const char *draft_path) {
  llama_backend_init();
  auto *model = load_bias_model(target_path);
  auto *draft_model = load_bias_model(draft_path);
  const auto *vocab = llama_model_get_vocab(model);
  const llama_token eos = llama_vocab_eos(vocab);
  assert(llama_vocab_is_eog(vocab, eos));

  draft_bias_case config;
  config.type_names = type;
  config.max_tokens = 4;
  // Both IDs are mapped by d2t beyond the 64 rows in the reduced head.
  config.favored_token = 197;
  config.natural_token = 192;
  config.supports_logit_sampler = std::strcmp(type, "draft-dflash2") != 0 &&
                                  std::strcmp(type, "draft-lilicorr") != 0;
  for (const bool backend_sampling : {false, true}) {
    config.backend_sampling = backend_sampling;
    if (config.supports_logit_sampler) {
      expect_draft_logit_bias(model, draft_model, config, {eos});
      continue;
    }
    config.biases.clear();
    config.ignore_eos = false;
    const auto natural = draft_with_bias(model, draft_model, config);
    assert(natural.size() > 1 && natural.front() == eos);
    config.biases = {{config.favored_token, 1000.0f}};
    assert(draft_with_bias(model, draft_model, config) == natural);
    config.biases = {{eos, -INFINITY}};
    assert(draft_with_bias(model, draft_model, config).empty());
    config.biases.clear();
    config.ignore_eos = true;
    assert(draft_with_bias(model, draft_model, config).empty());
  }

  llama_model_free(draft_model);
  llama_model_free(model);
  llama_backend_free();
  std::printf("%s draft biases passed\n", type);
}

static void run_ngram_cache_log_probe(const char *static_path,
                                      const char *dynamic_path) {
  common_log_set_verbosity_thold(LOG_LEVEL_TRACE);
  ggml_set_abort_callback([](const char *message) {
    // Flush the asynchronous error before the child exits on a fatal open.
    common_log_flush(common_log_main());
    std::fprintf(stderr, "%s\n", message);
    std::fflush(stderr);
    std::_Exit(101);
  });

  common_params_speculative params;
  params.types = {COMMON_SPECULATIVE_TYPE_NGRAM_CACHE};
  params.ngram_cache.lookup_cache_static = static_path;
  params.ngram_cache.lookup_cache_dynamic = dynamic_path;
  auto *speculative = common_speculative_init(params, 1);
  assert(speculative != nullptr);
  common_speculative_free(speculative);
  common_log_flush(common_log_main());
}

int main(int argc, char **argv) {
  if (argc == 4 && std::strcmp(argv[1], "--ngram-cache-log") == 0) {
    run_ngram_cache_log_probe(argv[2], argv[3]);
    return 0;
  }
  if (argc == 5 && std::strcmp(argv[1], "--draft-bias-arch") == 0) {
#if defined(LLAMADART_TEST_CPU_BACKEND)
    assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#endif
    test_arch_draft_bias(argv[2], argv[3], argv[4]);
    return 0;
  }
  if ((argc == 4 || argc == 5) &&
      std::strcmp(argv[1], "--draft-bias-shared-mtp") == 0) {
#if defined(LLAMADART_TEST_CPU_BACKEND)
    assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#endif
    assert(argc == 4 || std::strcmp(argv[4], "--gpu") == 0);
    test_mtp_draft_bias(argv[2], argv[3], argc == 5);
    return 0;
  }
  if (argc == 4 && std::strcmp(argv[1], "--draft-bias-short-vocab") == 0) {
#if defined(LLAMADART_TEST_CPU_BACKEND)
    assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#endif
    test_draft_bias_short_vocab(argv[2], argv[3]);
    return 0;
  }
  if (argc >= 3 && std::strcmp(argv[1], "--draft-bias") == 0) {
#if defined(LLAMADART_TEST_CPU_BACKEND)
    assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#endif
    if (argc == 3) {
      test_draft_bias(argv[2]);
    } else {
      assert(argc == 4);
      test_mtp_draft_bias(argv[2], argv[3]);
    }
    return 0;
  }
  if (argc == 4 && std::strcmp(argv[1], "--rollback-types") == 0) {
    test_mtp_recurrent_rollback_types(argv[2], argv[3]);
    return 0;
  }
  if (argc == 2 || argc == 3) {
#if defined(LLAMADART_TEST_CPU_BACKEND)
    assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#endif
    test_mtp_fresh_target_contract(argv[1], argc == 3 ? argv[2] : nullptr);
    if (argc == 3) {
      test_mtp_rollback_probe(argv[1], argv[2]);
    }
  } else {
    assert(argc == 1);
  }
  test_draft_moe_cache();
  test_nextn_query_export();
  assert(!llama_dart_speculative_need_embd_nextn(nullptr));

  expect_requirements(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, false);
  expect_requirements(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, false);
  expect_requirements(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, true);
  expect_requirements(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, false);
  expect_requirements(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, false);

  const auto combined = llama_dart_speculative_embedding_requirements_for({
      COMMON_SPECULATIVE_TYPE_DRAFT_MTP,
      COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
  });
  assert(combined.need_embd_nextn);

  expect_draft_output_limits({COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE}, 7, true, 1,
                             1);
  expect_draft_output_limits({COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH}, 7, false,
                             8, 1);
  expect_draft_output_limits({COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK}, 7, true, 8,
                             8);
  expect_draft_output_limits(
      {COMMON_SPECULATIVE_TYPE_NGRAM_MOD, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
      3, true, 4, 4);
#if LLAMADART_SPECULATIVE_HAS_DFLASH2
  expect_requirements(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2, false);
  expect_requirements(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, false);
  expect_draft_output_limits({COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2}, 7, false,
                             8, 1);
  expect_draft_output_limits({COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR}, 7, true,
                             8, 8);
  expect_draft_output_limits({COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE,
                              COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
                             3, true, 4, 4);
#endif
  test_draft_context_type_mask();
  test_public_type_mask();
  test_mtp_zero_state_width();
  test_draft_bias_rejects_invalid_input();
  test_draft_bias_merges_and_suppresses();
  test_draft_logit_sampler_strategies();
  test_draft_truncation();
  test_generic_accept_requires_draft();
  test_generic_draft_clamps_and_failed_draft();
  test_generic_repeated_accept_and_sequence_validation();
#if LLAMADART_SPECULATIVE_HAS_COMMON_BATCH
  test_generic_process_batch();
#endif
  return 0;
}
