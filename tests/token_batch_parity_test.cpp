#include "ggml-backend.h"
#include "llama.h"
#include "llama_dart_wrapper.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

// The deprecated llama_decode and llama_encode are the oracle.
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

namespace {

int g_failures = 0;
int g_cases = 0;

void fail(const std::string &name, const std::string &what) {
  std::fprintf(stderr, "FAIL %s: %s\n", name.c_str(), what.c_str());
  ++g_failures;
}

struct outcome {
  int32_t status = 0;
  std::vector<llama_pos> pos_max;
  std::vector<std::vector<float>> rows;
};

struct batch_case {
  std::string name;
  std::vector<llama_token> prefix;
  std::vector<llama_token> token;
  std::vector<llama_pos> pos;
  std::vector<std::vector<llama_seq_id>> seq;
  std::vector<int8_t> logits;
  bool has_pos = true, has_seq = true, has_logits = true;
  bool skip_legacy = false;
  bool zero_seq_count = false;
  int32_t expected_status = 0;
};

outcome run(llama_context *ctx, const batch_case &test, bool encode, bool shim,
            bool embeddings) {
  auto memory = llama_get_memory(ctx);
  if (memory) {
    llama_memory_clear(memory, true);
  }
  if (!test.prefix.empty()) {
    std::vector<llama_token> prefix = test.prefix;
    const int32_t status = llama_decode(
        ctx, llama_batch_get_one(prefix.data(), (int32_t)prefix.size()));
    if (status != 0) {
      fail(test.name, "prefix decode failed");
    }
  }
  std::vector<llama_token> token = test.token;
  std::vector<llama_pos> pos = test.pos;
  std::vector<int8_t> logits = test.logits;
  std::vector<std::vector<llama_seq_id>> seq = test.seq;
  std::vector<int32_t> counts;
  std::vector<llama_seq_id *> pointers;
  for (auto &entry : seq) {
    counts.push_back((int32_t)entry.size());
    pointers.push_back(entry.data());
  }
  if (test.zero_seq_count) {
    counts.assign(counts.size(), 0);
  }
  llama_batch batch{};
  batch.n_tokens = (int32_t)token.size();
  batch.token = token.data();
  batch.pos = test.has_pos ? pos.data() : nullptr;
  batch.n_seq_id = test.has_seq ? counts.data() : nullptr;
  batch.seq_id = test.has_seq ? pointers.data() : nullptr;
  batch.logits = test.has_logits ? logits.data() : nullptr;

  outcome result;
  if (shim) {
    result.status = encode ? llama_dart_encode(ctx, batch)
                           : llama_dart_decode(ctx, batch);
  } else {
    result.status = encode ? llama_encode(ctx, batch) : llama_decode(ctx, batch);
  }
  llama_synchronize(ctx);
  for (uint32_t s = 0; s < llama_n_seq_max(ctx); ++s) {
    result.pos_max.push_back(llama_memory_seq_pos_max(memory, (llama_seq_id)s));
  }
  if (result.status != 0) {
    return result;
  }
  const auto *model = llama_get_model(ctx);
  const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
  const int32_t n_embd = llama_model_n_embd_out(model);
  // Debug builds of upstream abort on a row that is not an output, so read
  // only the outputs, then the leading rows of the output buffer to pin their
  // order and count. An embeddings context outputs every row.
  std::vector<int32_t> outputs;
  for (int32_t i = 0; i < batch.n_tokens; ++i) {
    const bool flagged = test.has_logits ? test.logits[i] != 0
                                         : i == batch.n_tokens - 1;
    if (embeddings || flagged) {
      outputs.push_back(i);
    }
  }
  const auto copy_row = [](const float *row, int32_t width) {
    return row ? std::vector<float>(row, row + width) : std::vector<float>();
  };
  for (int32_t i : outputs) {
    if (embeddings) {
      result.rows.push_back(copy_row(llama_get_embeddings_ith(ctx, i), n_embd));
      result.rows.push_back(copy_row(llama_get_embeddings_seq(ctx, 0), n_embd));
    } else {
      result.rows.push_back(copy_row(llama_get_logits_ith(ctx, i), n_vocab));
    }
  }
  const float *buffer = embeddings ? llama_get_embeddings(ctx)
                                   : llama_get_logits(ctx);
  const int32_t width = embeddings ? n_embd : n_vocab;
  for (size_t k = 0; buffer != nullptr && k < outputs.size(); ++k) {
    result.rows.push_back(copy_row(buffer + k * width, width));
  }
  return result;
}

void compare(llama_context *ctx, const batch_case &test, bool encode,
             bool embeddings, const char *config) {
  ++g_cases;
  const std::string name = std::string(config) + "/" + test.name;
  const outcome actual = run(ctx, test, encode, true, embeddings);
  if (test.skip_legacy && actual.status != test.expected_status) {
    fail(name, "shim status " + std::to_string(actual.status) + ", expected " +
                   std::to_string(test.expected_status));
  }
  if (test.skip_legacy) {
    std::printf("ok   %s (shim only) status=%d\n", name.c_str(), actual.status);
    return;
  }
  const outcome expected = run(ctx, test, encode, false, embeddings);
  if (expected.status != actual.status) {
    fail(name, "legacy status " + std::to_string(expected.status) +
                   ", shim status " + std::to_string(actual.status));
  }
  if (expected.pos_max != actual.pos_max) {
    fail(name, "memory positions differ");
  }
  if (expected.rows.size() != actual.rows.size()) {
    fail(name, "output count differs");
  } else {
    size_t non_empty = 0;
    for (size_t i = 0; i < expected.rows.size(); ++i) {
      non_empty += !expected.rows[i].empty();
      if (expected.rows[i].size() != actual.rows[i].size() ||
          std::memcmp(expected.rows[i].data(), actual.rows[i].data(),
                      expected.rows[i].size() * sizeof(float)) != 0) {
        fail(name, "output row " + std::to_string(i) + " differs");
      }
    }
    if (expected.status == 0 && test.name != "no-output" && non_empty == 0) {
      fail(name, "no output row was compared");
    }
  }
  std::printf("ok   %s status=%d rows=%zu\n", name.c_str(), expected.status,
              expected.rows.size());
}

std::vector<llama_token> range(llama_token first, int count) {
  std::vector<llama_token> tokens;
  for (int i = 0; i < count; ++i) {
    tokens.push_back(first + i);
  }
  return tokens;
}

std::vector<batch_case> decoder_cases(int32_t n_seq_max, int32_t n_vocab,
                                      int32_t n_batch) {
  std::vector<batch_case> cases;
  {
    batch_case c;
    c.name = "get_one";
    c.token = range(1, 12);
    c.has_pos = c.has_seq = c.has_logits = false;
    cases.push_back(c);
  }
  {
    batch_case c;
    c.name = "auto-position-after-prefix";
    c.prefix = range(20, 7);
    c.token = range(40, 5);
    c.has_pos = c.has_seq = c.has_logits = false;
    cases.push_back(c);
  }
  {
    batch_case c;
    c.name = "explicit-single-sequence-many-outputs";
    c.token = range(3, 9);
    for (int i = 0; i < 9; ++i) {
      c.pos.push_back(i);
      c.seq.push_back({0});
      c.logits.push_back(i % 2);
    }
    cases.push_back(c);
  }
  {
    batch_case c;
    c.name = "explicit-position-gap-after-prefix";
    c.prefix = range(20, 4);
    c.token = range(60, 3);
    for (int i = 0; i < 3; ++i) {
      c.pos.push_back(4 + i);
      c.seq.push_back({0});
      c.logits.push_back(i == 2);
    }
    cases.push_back(c);
  }
  if (n_seq_max >= 2) {
    batch_case c;
    c.name = "two-sequences-interleaved";
    for (int i = 0; i < 8; ++i) {
      c.token.push_back(10 + i);
      c.pos.push_back(i / 2);
      c.seq.push_back({(llama_seq_id)(i % 2)});
      c.logits.push_back(i >= 6);
    }
    cases.push_back(c);

    batch_case shared;
    shared.name = "shared-prefix-then-split";
    for (int i = 0; i < 4; ++i) {
      shared.token.push_back(30 + i);
      shared.pos.push_back(i);
      shared.seq.push_back({0, 1});
      shared.logits.push_back(0);
    }
    for (int i = 0; i < 2; ++i) {
      shared.token.push_back(50 + i);
      shared.pos.push_back(4);
      shared.seq.push_back({(llama_seq_id)i});
      shared.logits.push_back(1);
    }
    cases.push_back(shared);

    batch_case reversed;
    reversed.name = "shared-prefix-reversed-sequence-order";
    for (int i = 0; i < 3; ++i) {
      reversed.token.push_back(70 + i);
      reversed.pos.push_back(i);
      reversed.seq.push_back({1, 0});
      reversed.logits.push_back(i == 2);
    }
    cases.push_back(reversed);

    batch_case auto_second;
    auto_second.name = "auto-position-second-sequence";
    auto_second.token = range(80, 4);
    for (int i = 0; i < 4; ++i) {
      auto_second.seq.push_back({1});
    }
    auto_second.has_pos = auto_second.has_logits = false;
    cases.push_back(auto_second);

    batch_case auto_second_after_first = auto_second;
    auto_second_after_first.name = "auto-position-second-sequence-after-first";
    auto_second_after_first.prefix = range(20, 7);
    cases.push_back(auto_second_after_first);
  }
  for (llama_seq_id invalid :
       {(llama_seq_id)n_seq_max, (llama_seq_id)255, (llama_seq_id)256,
        (llama_seq_id)-1}) {
    batch_case c;
    c.name = "explicit-position-invalid-sequence-" + std::to_string(invalid);
    c.token = range(5, 3);
    for (int i = 0; i < 3; ++i) {
      c.pos.push_back(i);
      c.seq.push_back({invalid});
      c.logits.push_back(i == 2);
    }
    c.expected_status = -1;
    cases.push_back(c);
  }
  {
    batch_case c;
    c.name = "auto-position-invalid-sequence";
    c.token = range(5, 3);
    for (int i = 0; i < 3; ++i) {
      c.seq.push_back({(llama_seq_id)n_seq_max});
    }
    c.has_pos = c.has_logits = false;
    c.expected_status = -1;
    c.skip_legacy = true; // upstream indexes its position table out of bounds
    cases.push_back(c);
  }
  for (llama_token invalid : {(llama_token)n_vocab, (llama_token)-1,
                              (llama_token)-7}) {
    batch_case c;
    c.name = "invalid-token-" + std::to_string(invalid);
    c.prefix = range(20, 3);
    c.token = {4, invalid, 6};
    c.has_pos = c.has_seq = c.has_logits = false;
    c.expected_status = -1;
    cases.push_back(c);
  }
  {
    batch_case c;
    c.name = "no-sequence-ids";
    c.token = range(5, 3);
    for (int i = 0; i < 3; ++i) {
      c.pos.push_back(i);
      c.seq.push_back({});
      c.logits.push_back(i == 2);
    }
    c.expected_status = -1;
    c.skip_legacy = true; // upstream gives an empty sequence set no defined result
    cases.push_back(c);
  }
  {
    // Non-null seq_id, so only the count check can refuse the batch.
    batch_case c;
    c.name = "zero-sequence-count";
    c.token = range(5, 3);
    for (int i = 0; i < 3; ++i) {
      c.pos.push_back(i);
      c.seq.push_back({0});
      c.logits.push_back(i == 2);
    }
    c.zero_seq_count = true;
    c.expected_status = -1;
    c.skip_legacy = true; // upstream gives an empty sequence set no defined result
    cases.push_back(c);
  }
  {
    batch_case c;
    c.name = "empty";
    c.prefix = range(20, 3);
    c.has_pos = c.has_seq = c.has_logits = false;
    c.expected_status = -1;
    cases.push_back(c);
  }
  {
    batch_case c;
    c.name = "no-output";
    c.token = range(9, 4);
    for (int i = 0; i < 4; ++i) {
      c.pos.push_back(i);
      c.seq.push_back({0});
      c.logits.push_back(0);
    }
    cases.push_back(c);
  }
  {
    batch_case c;
    c.name = "position-not-consecutive";
    c.prefix = range(20, 3);
    c.token = range(9, 2);
    for (int i = 0; i < 2; ++i) {
      c.pos.push_back(10 + i);
      c.seq.push_back({0});
      c.logits.push_back(i == 1);
    }
    c.expected_status = -1;
    cases.push_back(c);
  }
  {
    batch_case c;
    c.name = "larger-than-n_batch";
    for (int i = 0; i < n_batch + 1; ++i) {
      c.token.push_back(1 + i % 100);
    }
    c.has_pos = c.has_seq = c.has_logits = false;
    c.expected_status = -1;
    c.skip_legacy = true; // upstream decode aborts on GGML_ASSERT
    cases.push_back(c);
  }
  return cases;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s DECODER_MODEL ENCODER_MODEL\n", argv[0]);
    return 2;
  }
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  llama_backend_init();
#ifdef LLAMADART_TEST_CPU_BACKEND
  if (ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) == nullptr) {
    std::fprintf(stderr, "cannot load CPU backend\n");
    return 1;
  }
#endif
  ggml_backend_dev_t no_devices[] = {nullptr};
  auto model_params = llama_model_default_params();
  model_params.devices = no_devices;
  model_params.n_gpu_layers = 0;

  {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], model_params), llama_model_free);
    if (!model) {
      return 1;
    }
    const int32_t n_vocab =
        llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    struct config {
      const char *name;
      uint32_t n_seq_max;
      bool unified;
      bool embeddings;
    };
    for (const config &cfg :
         {config{"decoder-seq1", 1, false, false},
          config{"decoder-seq3-split", 3, false, false},
          config{"decoder-seq3-unified", 3, true, false},
          config{"decoder-seq2-unified-embeddings", 2, true, true}}) {
      auto params = llama_context_default_params();
      params.n_ctx = 512 * cfg.n_seq_max;
      params.n_batch = 64;
      params.n_ubatch = 16;
      params.n_seq_max = cfg.n_seq_max;
      params.kv_unified = cfg.unified;
      params.embeddings = cfg.embeddings;
      params.pooling_type =
          cfg.embeddings ? LLAMA_POOLING_TYPE_NONE : params.pooling_type;
      params.n_threads = params.n_threads_batch = 2;
      std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
          llama_init_from_model(model.get(), params), llama_free);
      if (!ctx) {
        return 1;
      }
      for (const auto &test :
           decoder_cases((int32_t)cfg.n_seq_max, n_vocab, 64)) {
        if (cfg.embeddings && test.name == "larger-than-n_batch") {
          continue;
        }
        compare(ctx.get(), test, false, cfg.embeddings, cfg.name);
      }
    }
  }
  {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[2], model_params), llama_model_free);
    if (!model) {
      return 1;
    }
    const int32_t n_vocab =
        llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    auto params = llama_context_default_params();
    params.n_ctx = 256;
    params.n_batch = 64;
    params.n_ubatch = 64;
    params.embeddings = true;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    params.n_threads = params.n_threads_batch = 2;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), params), llama_free);
    if (!ctx) {
      return 1;
    }
    for (bool encode : {true, false}) {
      const char *config = encode ? "encoder-encode" : "encoder-decode";
      batch_case one;
      one.name = "get_one";
      one.token = range(1, 12);
      one.has_pos = one.has_seq = one.has_logits = false;
      compare(ctx.get(), one, encode, true, config);

      batch_case explicit_case;
      explicit_case.name = "explicit";
      explicit_case.token = range(3, 9);
      for (int i = 0; i < 9; ++i) {
        explicit_case.pos.push_back(i);
        explicit_case.seq.push_back({0});
        explicit_case.logits.push_back(1);
      }
      compare(ctx.get(), explicit_case, encode, true, config);

      batch_case invalid;
      invalid.name = "invalid-token";
      invalid.token = {4, (llama_token)n_vocab, 6};
      invalid.has_pos = invalid.has_seq = invalid.has_logits = false;
      invalid.expected_status = -1;
      compare(ctx.get(), invalid, encode, true, config);

      batch_case empty;
      empty.name = "empty";
      empty.has_pos = empty.has_seq = empty.has_logits = false;
      empty.expected_status = -1;
      compare(ctx.get(), empty, encode, true, config);

      batch_case over;
      over.name = "larger-than-n_ubatch";
      over.token = range(1, 65);
      over.has_pos = over.has_seq = over.has_logits = false;
      over.expected_status = -1;
      compare(ctx.get(), over, encode, true, config);
    }
  }
  std::printf("%d cases, %d failures\n", g_cases, g_failures);
  return g_failures == 0 ? 0 : 1;
}
