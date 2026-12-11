#include "ggml-backend.h"
#include "gguf.h"
#include "llama_dart_control_vector_test_hooks.h"
#include "llama_dart_wrapper.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#ifdef NDEBUG
#error "Wrapper contract tests require active assertions"
#endif

namespace {

const uint32_t kEmbd = 64, kFf = 128, kVocab = 64;

void add_tensor(gguf_context *gguf, ggml_context *ggml, const std::string &name,
                int64_t columns, int64_t rows) {
  ggml_tensor *tensor =
      rows == 0 ? ggml_new_tensor_1d(ggml, GGML_TYPE_F32, columns)
                : ggml_new_tensor_2d(ggml, GGML_TYPE_F32, columns, rows);
  ggml_set_name(tensor, name.c_str());
  static uint32_t seed = 1;
  float *data = static_cast<float *>(tensor->data);
  for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
    seed = seed * 1664525u + 1013904223u;
    data[i] = rows == 0
                  ? 1.0f
                  : (static_cast<float>(seed >> 8) / 16777216.0f - 0.5f) * 0.1f;
  }
  gguf_add_tensor(gguf, tensor);
}

void make_model(const char *path, uint32_t blocks) {
  gguf_context *gguf = gguf_init_empty();
  const auto set = [&](const char *key, uint32_t value) {
    gguf_set_val_u32(gguf, (std::string("llama.") + key).c_str(), value);
  };
  gguf_set_val_str(gguf, "general.architecture", "llama");
  set("context_length", 128);
  set("embedding_length", kEmbd);
  set("block_count", blocks);
  set("feed_forward_length", kFf);
  set("attention.head_count", 4);
  set("vocab_size", kVocab);
  gguf_set_val_f32(gguf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
  gguf_set_val_str(gguf, "tokenizer.ggml.model", "no_vocab");
  ggml_init_params params{};
  params.mem_size = 16u * 1024 * 1024;
  ggml_context *ggml = ggml_init(params);
  const auto add = [&](const std::string &name, int64_t c, int64_t r) {
    add_tensor(gguf, ggml, name + ".weight", c, r);
  };
  add("token_embd", kEmbd, kVocab);
  for (uint32_t b = 0; b < blocks; ++b) {
    const std::string p = "blk." + std::to_string(b) + ".";
    add(p + "attn_q", kEmbd, kEmbd);
    add(p + "attn_k", kEmbd, kEmbd);
    add(p + "attn_v", kEmbd, kEmbd);
    add(p + "attn_output", kEmbd, kEmbd);
    add(p + "ffn_up", kEmbd, kFf);
    add(p + "ffn_down", kFf, kEmbd);
    add(p + "ffn_gate", kEmbd, kFf);
    add(p + "attn_norm", kEmbd, 0);
    add(p + "ffn_norm", kEmbd, 0);
  }
  add("output_norm", kEmbd, 0);
  add("output", kEmbd, kVocab);
  assert(gguf_write_to_file(gguf, path, false));
  gguf_free(gguf);
  ggml_free(ggml);
}

struct direction {
  const char *name;
  float value = 0.0f;
  ggml_type type = GGML_TYPE_F32;
  int64_t width = kEmbd;
  int64_t rows = 0;
};

void make_vectors(const char *path,
                  std::initializer_list<direction> directions) {
  gguf_context *gguf = gguf_init_empty();
  gguf_set_val_str(gguf, "general.architecture", "controlvector");
  ggml_init_params params{};
  params.mem_size = 64 * 1024;
  ggml_context *ggml = ggml_init(params);
  assert(ggml != nullptr);
  for (const auto &d : directions) {
    auto *tensor = d.rows == 0
                       ? ggml_new_tensor_1d(ggml, d.type, d.width)
                       : ggml_new_tensor_2d(ggml, d.type, d.width, d.rows);
    ggml_set_name(tensor, d.name);
    if (d.type == GGML_TYPE_F32) {
      auto *data = static_cast<float *>(tensor->data);
      for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
        data[i] = (i % 2 ? d.value : -d.value) * (1 + i % 5);
      }
    } else {
      std::memset(tensor->data, 0, ggml_nbytes(tensor));
    }
    gguf_add_tensor(gguf, tensor);
  }
  assert(gguf_write_to_file(gguf, path, false));
  gguf_free(gguf);
  ggml_free(ggml);
}

// A 128-byte GGUF that declares one F32 direction.1 and carries no data for it.
void make_header_only(const char *path, uint64_t elements) {
  std::string bytes = "GGUF";
  const auto u32 = [&](uint32_t value) {
    bytes.append(reinterpret_cast<const char *>(&value), sizeof(value));
  };
  const auto u64 = [&](uint64_t value) {
    bytes.append(reinterpret_cast<const char *>(&value), sizeof(value));
  };
  const auto text = [&](const std::string &value) {
    u64(value.size());
    bytes += value;
  };
  u32(3);
  u64(1); // tensors
  u64(1); // key-value pairs
  text("general.architecture");
  u32(GGUF_TYPE_STRING);
  text("controlvector");
  text("direction.1");
  u32(1);
  u64(elements);
  u32(GGML_TYPE_F32);
  u64(0);
  bytes.resize(128);
  std::ofstream file(path, std::ios::binary);
  assert(file.write(bytes.data(), bytes.size()));
}

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_dart_exit_free)>;
using context_ptr =
    std::unique_ptr<llama_context, decltype(&llama_dart_exit_free)>;

model_ptr load_model(const char *path) {
  auto params = llama_model_default_params();
  params.n_gpu_layers = 0;
  model_ptr model(llama_dart_model_load_from_file(path, params),
                  llama_dart_exit_free);
  assert(model);
  return model;
}

context_ptr make_context(llama_model *model) {
  auto params = llama_context_default_params();
  params.n_ctx = 64;
  params.n_batch = params.n_ubatch = 32;
  params.n_threads = params.n_threads_batch = 2;
  params.offload_kqv = params.op_offload = false;
  context_ptr ctx(llama_dart_init_from_model(model, params),
                  llama_dart_exit_free);
  assert(ctx);
  return ctx;
}

std::vector<float> logits(llama_context *ctx) {
  llama_memory_clear(llama_get_memory(ctx), true);
  std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
      llama_batch_ext_init(ctx), llama_batch_ext_free);
  assert(batch);
  const llama_token tokens[] = {3, 9, 27, 5};
  for (llama_pos pos = 0; pos < 4; ++pos) {
    const int index = llama_batch_ext_add_token(batch.get(), 0, tokens[pos]);
    assert(index >= 0);
    assert(llama_batch_ext_set_pos(batch.get(), index, &pos));
    assert(llama_batch_ext_set_output_logits(batch.get(), index, pos == 3));
  }
  assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
  const auto *last = llama_get_logits_ith(ctx, -1);
  assert(last);
  return {last, last + kVocab};
}

float logit_difference(const std::vector<float> &a,
                       const std::vector<float> &b) {
  float largest = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    assert(std::isfinite(a[i]) && std::isfinite(b[i]));
    largest = std::max(largest, std::abs(a[i] - b[i]));
  }
  return largest;
}

void assert_same(const char *scenario, const std::vector<float> &a,
                 const std::vector<float> &b) {
  const float difference = logit_difference(a, b);
  if (difference > 1e-4f) {
    std::fprintf(stderr, "%s: max logit difference %g exceeds 1e-4\n", scenario,
                 difference);
    std::abort();
  }
}

int32_t set(llama_context *ctx,
            std::initializer_list<llama_dart_control_vector> vectors,
            int32_t start = 0, int32_t end = 0) {
  return llama_dart_set_control_vectors(ctx, vectors.begin(), vectors.size(),
                                        start, end);
}

} // namespace

int main() {
#ifdef LLAMADART_TEST_CPU_BACKEND
  assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#endif
  llama_backend_init();
  const char *model_path = "control_vector_model.gguf";
  const char *one_layer_path = "control_vector_one_layer.gguf";
  const char *a = "control_vector_a.gguf";
  const char *a1 = "control_vector_a1.gguf";
  const char *a2 = "control_vector_a2.gguf";
  const char *b = "control_vector_b.gguf";
  const char *layer_four = "control_vector_l4.gguf";
  const char *missing = "control_vector_missing.gguf";
  make_model(model_path, 4);
  make_model(one_layer_path, 1);
  make_vectors(a, {{"direction.1", 0.5f}, {"direction.2", 3.0f}});
  make_vectors(a1, {{"direction.1", 0.5f}});
  make_vectors(a2, {{"direction.2", 3.0f}});
  make_vectors(b, {{"direction.1", 0.25f}});
  make_vectors(layer_four, {{"direction.4", 3.0f}});

  auto model = load_model(model_path);
  auto ctx = make_context(model.get());
  auto reference = make_context(model.get());
  const auto baseline = logits(ctx.get());
  assert(set(ctx.get(), {{a, 1.0f}}) == LLAMA_DART_CONTROL_VECTOR_STATUS_OK);
  const auto with_a = logits(ctx.get());
  assert(logit_difference(with_a, baseline) >= 1e-3f);
  assert(set(ctx.get(), {}, 4, 2) == LLAMA_DART_CONTROL_VECTOR_STATUS_OK);
  assert_same("clear restores baseline", logits(ctx.get()), baseline);

  assert(set(reference.get(), {{b, 1.0f}}) ==
         LLAMA_DART_CONTROL_VECTOR_STATUS_OK);
  const auto only_b = logits(reference.get());
  for (bool clear : {true, false}) {
    assert(set(ctx.get(), {{a, 1.0f}}) == LLAMA_DART_CONTROL_VECTOR_STATUS_OK);
    if (clear) {
      assert(set(ctx.get(), {}) == LLAMA_DART_CONTROL_VECTOR_STATUS_OK);
    }
    assert(set(ctx.get(), {{b, 1.0f}}) == LLAMA_DART_CONTROL_VECTOR_STATUS_OK);
    assert_same(clear ? "sparse replacement after clear"
                      : "direct sparse replacement",
                logits(ctx.get()), only_b);
  }

  const auto applied =
      [&](std::initializer_list<llama_dart_control_vector> vectors,
          int32_t start = 0, int32_t end = 0) {
        assert(set(ctx.get(), vectors, start, end) ==
               LLAMA_DART_CONTROL_VECTOR_STATUS_OK);
        return logits(ctx.get());
      };
  const auto twice_b = applied({{b, 2.0f}});
  assert_same("sum of weighted vectors", twice_b,
              applied({{b, 1.0f}, {b, 1.0f}}));
  assert(logit_difference(twice_b, only_b) >= 1e-3f);
  assert_same("layer 1 range", applied({{a, 1.0f}}, 1, 1),
              applied({{a1, 1.0f}}));
  assert_same("layer 2 range", applied({{a, 1.0f}}, 2, 2),
              applied({{a2, 1.0f}}));
  assert_same("default range", applied({{a, 1.0f}}, 1, 4), with_a);
  assert_same("upstream ignores final layer", applied({{layer_four, 1.0f}}),
              baseline);
  assert_same("restore A", applied({{a, 1.0f}}), with_a);

  const auto expect_error = [](int32_t status, int32_t expected,
                               const char *message) {
    assert(status == expected);
    const char *error = llama_dart_last_error();
    assert(error && std::strstr(error, message));
    assert(std::strstr(error, ".gguf") == nullptr);
  };
  const auto rejected = [&](int32_t status, const char *message) {
    expect_error(status, LLAMA_DART_CONTROL_VECTOR_STATUS_REJECTED, message);
    assert_same("rejection preserves the active vector", logits(ctx.get()),
                with_a);
  };
  rejected(set(ctx.get(), {{a, 1.0f}, {missing, 1.0f}}), "control vector 2");
  const char *bad_path = "control_vector_invalid.gguf";
  for (const direction invalid :
       {direction{"direction.5"}, direction{"direction.0"}, direction{"foo"},
        direction{"direction.1", 0.0f, GGML_TYPE_F16},
        direction{"direction.1", 0.0f, GGML_TYPE_F32, 32},
        direction{"direction.1", 0.0f, GGML_TYPE_F32, kEmbd, 2}}) {
    make_vectors(bad_path, {invalid});
    rejected(set(ctx.get(), {{bad_path, 1.0f}}), "control vector 1");
  }
  make_header_only(bad_path, uint64_t(1) << 50);
  rejected(set(ctx.get(), {{bad_path, 1.0f}}), "control vector 1");
  make_header_only(bad_path, kEmbd);
  rejected(set(ctx.get(), {{bad_path, 1.0f}}),
           "control vector 1 has tensor data past the end of the file");
  for (const direction unsupported :
       {direction{"foo"}, direction{"direction.1", 0.0f, GGML_TYPE_F16},
        direction{"direction.1", 0.0f, GGML_TYPE_F32, kEmbd, 2}}) {
    make_vectors(bad_path, {unsupported});
    rejected(set(ctx.get(), {{bad_path, 1.0f}}),
             "control vector 1 has a tensor that is not");
  }
  for (const float value : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity()}) {
    make_vectors(bad_path, {{"direction.1", value}});
    rejected(set(ctx.get(), {{b, 1.0f}, {bad_path, 1.0f}}),
             "control vector 2 makes the sum non-finite");
  }
  rejected(set(ctx.get(), {{b, 2.0e38f}, {b, 2.0e38f}}),
           "control vector 2 makes the sum non-finite");
  make_vectors(bad_path, {});
  rejected(set(ctx.get(), {{bad_path, 1.0f}}), "control vector 1");
  rejected(set(ctx.get(), {{nullptr, 1.0f}}), "control vector 1");
  rejected(set(ctx.get(), {{"", 1.0f}}), "control vector 1");
  rejected(set(ctx.get(), {{b, std::numeric_limits<float>::quiet_NaN()}}),
           "control vector 1");
  rejected(set(ctx.get(), {{b, std::numeric_limits<float>::infinity()}}),
           "control vector 1");
  rejected(llama_dart_set_control_vectors(ctx.get(), nullptr, 1, 0, 0),
           "vectors are NULL");
  rejected(set(ctx.get(), {{b, 1.0f}}, 3, 2), "layer range");
  rejected(set(ctx.get(), {{b, 1.0f}}, 1, 5), "layer range");
  rejected(set(ctx.get(), {{b, 1.0f}}, 4, 4), "layer range");
  expect_error(set(nullptr, {}), LLAMA_DART_CONTROL_VECTOR_STATUS_REJECTED,
               "context is NULL");
  assert(set(ctx.get(), {{b, 1.0f}}) == LLAMA_DART_CONTROL_VECTOR_STATUS_OK);
  assert(llama_dart_last_error() == nullptr);

  auto one_layer = load_model(one_layer_path);
  auto one_layer_ctx = make_context(one_layer.get());
  expect_error(set(one_layer_ctx.get(), {{b, 1.0f}}),
               LLAMA_DART_CONTROL_VECTOR_STATUS_REJECTED, "no layer");

  llama_dart_test_fail_next_control_vector_apply();
  expect_error(set(ctx.get(), {{b, 1.0f}}),
               LLAMA_DART_CONTROL_VECTOR_STATUS_CONTEXT_UNUSABLE, "injected");
  ctx.reset();
  reference.reset();
  one_layer_ctx.reset();
  model.reset();
  one_layer.reset();
  for (const auto *path :
       {model_path, one_layer_path, a, a1, a2, b, layer_four, bad_path}) {
    assert(std::remove(path) == 0);
  }
}
