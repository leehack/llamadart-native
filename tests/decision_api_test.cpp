#ifdef NDEBUG
#error "Wrapper contract tests require active assertions in every configuration"
#endif

#include "llama_dart_wrapper.h"
#include "tiny_llama_fixture.h"

#include "ggml-backend.h"
#include "llama-ext.h"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <new>
#include <string>
#include <string_view>

extern "C" LLAMADART_API void llama_dart_test_set_pool_span_type_hook(
    void (*hook)());

namespace {

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_dart_exit_free)>;
using context_ptr = std::unique_ptr<llama_context, decltype(&llama_dart_exit_free)>;
using batch_ptr = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;

model_ptr load_model(const char *path, ggml_backend_dev_t device = nullptr,
                     const llama_model_kv_override *overrides = nullptr) {
  ggml_backend_dev_t devices[] = {device, nullptr};
  auto params = llama_model_default_params();
  params.devices = devices;
  params.n_gpu_layers = device ? 99 : 0;
  params.kv_overrides = overrides;
  model_ptr model(llama_dart_model_load_from_file(path, params),
                  llama_dart_exit_free);
  assert(model);
  return model;
}

context_ptr make_context(llama_model *model, enum llama_pooling_type pooling) {
  auto params = llama_context_default_params();
  params.n_ctx = 128;
  params.n_batch = 32;
  params.n_ubatch = 32;
  params.n_threads = 2;
  params.n_threads_batch = 2;
  params.pooling_type = pooling;
  params.embeddings = true;
  context_ptr ctx(llama_dart_init_from_model(model, params),
                  llama_dart_exit_free);
  assert(ctx);
  return ctx;
}

void test_labels(const llama_model *model) {
  assert(llama_dart_model_decision_label_count(model) == 3);
  assert(llama_dart_model_decision_label(model, 1, nullptr, 0) == 3);

  std::array<char, 6> out;
  out.fill('!');
  assert(llama_dart_model_decision_label(model, 1, out.data(), 0) == 3);
  assert(out[0] == '!');
  assert(llama_dart_model_decision_label(model, 1, out.data(), 1) == 3);
  assert(out[0] == '\0' && out[1] == '!');
  assert(llama_dart_model_decision_label(model, 1, out.data(), 3) == 3);
  assert(out[0] == 'A' && out[1] == '\xc3' && out[2] == '\0' && out[3] == '!');
  assert(llama_dart_model_decision_label(model, 1, out.data(), 4) == 3);
  assert(std::string_view(out.data(), 4) == std::string_view("A\xc3\xa9\0", 4));
  assert(out[4] == '!');
  assert(llama_dart_model_decision_label(model, 2, out.data(), 4) == 0);
  assert(out[0] == '\0');

  out.fill('!');
  assert(llama_dart_model_decision_label(model, 3, out.data(), 4) == -1);
  assert(llama_dart_model_decision_label(model, UINT32_MAX, out.data(), 4) == -1);
  assert(llama_dart_model_decision_label(model, 0, out.data(), -1) == -1);
  assert(llama_dart_model_decision_label(model, 0, nullptr, 1) == -1);
  assert(out[0] == '!' && llama_dart_last_error() == nullptr);
}

void test_batch(llama_context *ctx) {
  batch_ptr batch(llama_dart_batch_ext_init(ctx), llama_batch_ext_free);
  assert(batch);
  assert(!llama_dart_batch_ext_set_pool_span(batch.get(), 0, 1));
  assert(llama_batch_ext_add_token(batch.get(), 0, 1) == 0);
  assert(!llama_dart_batch_ext_set_pool_span(batch.get(), -1, 1));
  assert(!llama_dart_batch_ext_set_pool_span(batch.get(), 1, 1));
  assert(!llama_dart_batch_ext_set_pool_span(batch.get(), 0, -1));
  assert(llama_dart_batch_ext_set_pool_span(batch.get(), 0, INT32_MAX));
  assert(llama_dart_batch_ext_set_pool_span(batch.get(), 0, 0));
  assert(!llama_dart_batch_ext_set_pool_span_type(batch.get(), 0, 0));
  assert(!llama_dart_batch_ext_set_pool_span_type(batch.get(), -1, 0));
  assert(!llama_dart_batch_ext_set_pool_span_type(batch.get(), 1, -1));
  assert(!llama_dart_batch_ext_set_pool_span_type(batch.get(), 1, 5));
  for (int32_t type = LLAMA_DART_POOL_SPAN_TYPE_DEFAULT;
       type <= LLAMA_DART_POOL_SPAN_TYPE_DECISION_OPTION; ++type) {
    assert(llama_dart_batch_ext_set_pool_span_type(batch.get(), INT32_MAX, type));
  }
  assert(llama_dart_last_error() == nullptr);

  llama_dart_test_set_pool_span_type_hook([] { throw std::bad_alloc(); });
  assert(!llama_dart_batch_ext_set_pool_span_type(
      batch.get(), 1, LLAMA_DART_POOL_SPAN_TYPE_DECISION_OPTION));
  assert(llama_dart_last_error() != nullptr);
  llama_dart_test_set_pool_span_type_hook(nullptr);
  assert(llama_dart_batch_ext_set_pool_span_type(
      batch.get(), 1, LLAMA_DART_POOL_SPAN_TYPE_DECISION_OPTION));
  assert(llama_dart_last_error() == nullptr);
}

void test_synthetic(const std::filesystem::path &dir) {
  const auto labels_file = dir / "decision_test_labels.gguf";
  const auto vector_file = dir / "decision_test_vector.gguf";
  assert(tiny_llama_fixture::make_model(labels_file.u8string().c_str(), false,
                                      true, false, false, {}, 256, false,
                                      {"first", "A\xc3\xa9", ""}) == 0);
  assert(tiny_llama_fixture::make_model(vector_file.u8string().c_str(), false,
                                      true) == 0);
  {
    auto labeled = load_model(labels_file.u8string().c_str());
    test_labels(labeled.get());

    auto model = load_model(vector_file.u8string().c_str());
    assert(llama_dart_model_decision_label_count(model.get()) == 0);
    assert(llama_dart_model_decision_label(model.get(), 0, nullptr, 0) == -1);

    auto ctx = make_context(model.get(), LLAMA_POOLING_TYPE_NONE);
    assert(llama_dart_context_n_spans_max(ctx.get()) == 1024);
    test_batch(ctx.get());
    float score = 7.0f;
    assert(llama_dart_get_pool_span_score(ctx.get(), -1, &score) ==
           LLAMA_DART_POOL_SPAN_SCORE_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_get_pool_span_score(ctx.get(), 1, nullptr) ==
           LLAMA_DART_POOL_SPAN_SCORE_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_get_pool_span_score(ctx.get(), 1, &score) ==
           LLAMA_DART_POOL_SPAN_SCORE_STATUS_UNSUPPORTED);
    assert(score == 7.0f && llama_dart_last_error() == nullptr);
  }
  {
    llama_model_kv_override overrides[2]{};
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(overrides[0].key, "llama.embedding_length_out");
    overrides[0].val_i64 = 1;
    auto model = load_model(vector_file.u8string().c_str(), nullptr, overrides);
    assert(llama_model_n_embd(model.get()) > 1 &&
           llama_model_n_embd_out(model.get()) == 1);

    auto ctx = make_context(model.get(), LLAMA_POOLING_TYPE_NONE);
    float score = 7.0f;
    assert(llama_dart_get_pool_span_score(ctx.get(), INT32_MAX, &score) ==
           LLAMA_DART_POOL_SPAN_SCORE_STATUS_MISSING);
    assert(llama_dart_get_pool_span_score(ctx.get(), 0, &score) ==
           LLAMA_DART_POOL_SPAN_SCORE_STATUS_MISSING);
    assert(score == 7.0f && llama_dart_last_error() == nullptr);

    auto pooled = make_context(model.get(), LLAMA_POOLING_TYPE_MEAN);
    assert(llama_dart_context_n_spans_max(pooled.get()) == 64);
    assert(llama_dart_get_pool_span_score(pooled.get(), 1, &score) ==
           LLAMA_DART_POOL_SPAN_SCORE_STATUS_UNSUPPORTED);
    assert(score == 7.0f && llama_dart_last_error() == nullptr);
  }
  std::filesystem::remove(labels_file);
  std::filesystem::remove(vector_file);
}

void test_live_labels(const char *path, ggml_backend_dev_t device) {
  auto model = load_model(path, device);
  const int32_t count = llama_dart_model_decision_label_count(model.get());
  assert(count == 512);
  char first[2] = {'!', '!'};
  assert(llama_dart_model_decision_label(model.get(), 0, first, sizeof(first)) == 1);
  assert(std::strcmp(first, "A") == 0);
  assert(llama_dart_model_decision_label(model.get(), count, nullptr, 0) == -1);
  std::printf("Nemotron: %d labels, first %s\n", count, first);
}

void test_live_spans(const char *path, ggml_backend_dev_t device) {
  auto model = load_model(path, device);
  auto ctx = make_context(model.get(), LLAMA_POOLING_TYPE_NONE);
  const uint32_t max_spans = llama_dart_context_n_spans_max(ctx.get());
  assert(max_spans == 1024);
  assert(llama_dart_model_decision_label_count(model.get()) == 0);

  constexpr std::array<int32_t, 4> spans{0, 3, 18, INT32_MAX};
  std::array<float, 3> out{7.0f, 8.0f, 9.0f};
  assert(llama_dart_get_pool_span_score(ctx.get(), spans[2], &out[1]) ==
         LLAMA_DART_POOL_SPAN_SCORE_STATUS_MISSING);

  batch_ptr batch(llama_dart_batch_ext_init(ctx.get()), llama_batch_ext_free);
  assert(batch);
  for (int32_t i = 0; i < static_cast<int32_t>(spans.size()); ++i) {
    assert(llama_batch_ext_add_token(batch.get(), 0, i + 1) == i);
    assert(llama_batch_ext_set_pos(batch.get(), i, &i));
    assert(llama_batch_ext_set_output_embd(batch.get(), i, true));
    assert(llama_dart_batch_ext_set_pool_span(batch.get(), i, spans[i]));
  }
  assert(llama_dart_batch_ext_set_pool_span_type(
      batch.get(), spans[1], LLAMA_DART_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE));
  for (int32_t span : {spans[2], spans[3]}) {
    assert(llama_dart_batch_ext_set_pool_span_type(
        batch.get(), span, LLAMA_DART_POOL_SPAN_TYPE_DECISION_OPTION));
  }
  assert(llama_dart_process(ctx.get(), LLAMA_DART_PROCESS_TYPE_DECODE,
                            batch.get()) == 0);

  for (int32_t span : {spans[2], spans[3]}) {
    assert(llama_dart_get_pool_span_score(ctx.get(), span, &out[1]) ==
           LLAMA_DART_POOL_SPAN_SCORE_STATUS_OK);
    const float *upstream = llama_get_embeddings_pool_span(ctx.get(), span);
    assert(upstream != nullptr && out[1] == *upstream && std::isfinite(out[1]));
    assert(out[0] == 7.0f && out[2] == 9.0f);
    std::printf("Span %d score: %.9g\n", span, out[1]);
  }
  const float last_score = out[1];
  assert(llama_dart_get_pool_span_score(ctx.get(), 1, &out[1]) ==
         LLAMA_DART_POOL_SPAN_SCORE_STATUS_MISSING);
  assert(out[1] == last_score && llama_dart_last_error() == nullptr);
}

} // namespace

int main(int argc, char **argv) {
  llama_backend_init();
#ifdef LLAMADART_TEST_CPU_BACKEND
  assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#endif
  if (argc == 2) {
    test_synthetic(std::filesystem::u8path(argv[1]));
  } else {
    assert(argc == 5);
    ggml_backend_dev_t device = nullptr;
    if (std::strcmp(argv[1], "metal") == 0) {
      auto metal = ggml_backend_reg_by_name("MTL");
      assert(metal != nullptr && ggml_backend_reg_dev_count(metal) > 0);
      device = ggml_backend_reg_dev_get(metal, 0);
      assert(device != nullptr);
    } else {
      assert(std::strcmp(argv[1], "cpu") == 0);
    }
    test_live_labels(argv[2], device);
    test_live_spans(argv[3], device);
    test_live_spans(argv[4], device);
  }
  llama_backend_free();
}
