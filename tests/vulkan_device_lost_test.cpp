#include "ggml-alloc.h"
#include "llama-context.h"
#include "llama_dart_wrapper.h"
#include "mtmd.h"
#include "tiny_llama_fixture.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {

using tiny_llama_fixture::add_tensor;

bool (*device_lost)();

void assert_latch(bool expected) {
  // The released baseline predates this export. It still exercises disposal.
  if (device_lost) {
    assert(device_lost() == expected);
  } else {
    assert(std::getenv("LLAMADART_TEST_BASELINE"));
  }
}

void assert_injected() {
  assert(std::getenv("LLAMADART_TEST_DEVICE_LOST_HIT"));
}

void arm(const char *fault) {
  assert(setenv("LLAMADART_TEST_DEVICE_LOST", fault, 1) == 0);
}

void assert_no_error() {
  const char *error = llama_dart_last_error();
  if (error != nullptr) {
    std::fprintf(stderr, "unexpected native error: %s\n", error);
  }
  assert(error == nullptr);
}

void assert_loss_status(int32_t status) {
  const char *error = llama_dart_last_error();
  std::fprintf(stderr, "status=%d, error=%s\n", status, error ? error : "(none)");
  assert(status == LLAMA_DART_STATUS_EXCEPTION);
  assert(error && std::strstr(error, "ErrorDeviceLost"));
  assert_injected();
  assert_latch(true);
}

llama_context_params context_params() {
  auto params = llama_context_default_params();
  params.n_ctx = 64;
  params.n_batch = 16;
  params.n_threads = params.n_threads_batch = 2;
  return params;
}

llama_model *load(const std::string &path, ggml_backend_dev_t device,
                  bool mtp = false, bool host_experts = false) {
  auto params = llama_model_default_params();
  params.load_mtp = mtp;
  const llama_model_tensor_buft_override overrides[] = {
      {"ffn_.*_exps", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
  if (host_experts) {
    params.tensor_buft_overrides = overrides;
  }
  params.n_gpu_layers = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU ? 0 : 99;
  ggml_backend_dev_t devices[] = {device, nullptr};
  params.devices = devices;
  auto *model = llama_dart_model_load_from_file(path.c_str(), params);
  assert(model);
  return model;
}

int32_t decode(llama_context *ctx, bool raw = false) {
  llama_token token = 7;
  const auto batch = llama_batch_get_one(&token, 1);
  return raw ? llama_decode(ctx, batch) : llama_dart_decode(ctx, batch);
}

void check_healthy_decode(llama_context *ctx) {
  assert(decode(ctx) == 0);
  assert_no_error();
  const auto *logits = llama_get_logits_ith(ctx, -1);
  assert(logits);
  for (int32_t i = 0; i < 256; ++i) {
    assert(std::isfinite(logits[i]));
  }
  std::printf("logits[7]=%a\n", static_cast<double>(logits[7]));
}

void free_tracked(void *object) {
  llama_dart_clear_last_error();
  llama_dart_exit_free(object);
  assert_no_error();
}

// A Qwen3 backbone and a scalar span head with deterministic synthetic weights.
void make_decision_model(const std::string &path) {
  constexpr int64_t width = 128;
  constexpr int64_t head = 32;
  constexpr int64_t inner = 256;
  auto *metadata = gguf_init_empty();
  auto *weights = ggml_init({4 * 1024 * 1024, nullptr, false});
  gguf_set_val_str(metadata, "general.architecture", "vllm-decision2");
  gguf_set_val_u32(metadata, "vllm-decision2.context_length", 512);
  gguf_set_val_u32(metadata, "vllm-decision2.embedding_length", width);
  gguf_set_val_u32(metadata, "vllm-decision2.block_count", 1);
  gguf_set_val_u32(metadata, "vllm-decision2.feed_forward_length", inner);
  gguf_set_val_u32(metadata, "vllm-decision2.attention.head_count", 4);
  gguf_set_val_f32(metadata, "vllm-decision2.attention.layer_norm_epsilon", 1e-5f);
  gguf_set_val_f32(metadata, "vllm-decision2.attention.layer_norm_rms_epsilon", 1e-5f);
  tiny_llama_fixture::add_model_vocabulary(metadata, 256);
  const auto add = [&](const std::string &name, int64_t columns, int64_t rows = 0) {
    add_tensor(metadata, weights, name + ".weight", columns, rows, rows == 0);
  };
  add("token_embd", width, 256);
  add("output_norm", width);
  for (const char *name : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
    add(std::string("blk.0.") + name, width, width);
  }
  for (const char *name : {"attn_norm", "ffn_norm"}) {
    add(std::string("blk.0.") + name, width);
  }
  add("blk.0.attn_q_norm", head);
  add("blk.0.attn_k_norm", head);
  add("blk.0.ffn_gate", width, inner);
  add("blk.0.ffn_up", width, inner);
  add("blk.0.ffn_down", inner, width);
  for (const char *name : {"option_norm", "query_norm"}) {
    add(std::string("decision.") + name, width);
    add_tensor(metadata, weights, std::string("decision.") + name + ".bias", width, 0, false);
  }
  for (const char *name : {"key", "query", "option_mlp", "query_mlp"}) {
    add(std::string("decision.") + name, width, head);
  }
  add_tensor(metadata, weights, "decision.option_mlp.bias", head, 0, false);
  add("decision.scorer_out", head, 1);
  assert(gguf_write_to_file(metadata, path.c_str(), false));
  gguf_free(metadata);
  ggml_free(weights);
}

void make_projector(const std::string &path) {
  auto *metadata = gguf_init_empty();
  auto *weights = ggml_init({64 * 1024, nullptr, false});
  gguf_set_val_str(metadata, "clip.projector_type", "mlp");
  gguf_set_val_bool(metadata, "clip.has_vision_encoder", true);
  gguf_set_val_u32(metadata, "clip.vision.embedding_length", 4);
  gguf_set_val_u32(metadata, "clip.vision.attention.head_count", 1);
  gguf_set_val_u32(metadata, "clip.vision.feed_forward_length", 4);
  gguf_set_val_u32(metadata, "clip.vision.block_count", 0);
  gguf_set_val_u32(metadata, "clip.vision.projection_dim", 128);
  gguf_set_val_f32(metadata, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
  gguf_set_val_u32(metadata, "clip.vision.image_size", 2);
  gguf_set_val_u32(metadata, "clip.vision.patch_size", 2);
  const float mean[] = {0.5f, 0.5f, 0.5f};
  gguf_set_arr_data(metadata, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
  gguf_set_arr_data(metadata, "clip.vision.image_std", GGUF_TYPE_FLOAT32, mean, 3);
  auto *patch = ggml_new_tensor_4d(weights, GGML_TYPE_F32, 2, 2, 3, 4);
  ggml_set_name(patch, "v.patch_embd.weight");
  std::memset(patch->data, 0, ggml_nbytes(patch));
  gguf_add_tensor(metadata, patch);
  add_tensor(metadata, weights, "v.position_embd.weight", 4, 1, false);
  add_tensor(metadata, weights, "mm.0.weight", 4, 4, false);
  add_tensor(metadata, weights, "mm.0.bias", 4, 0, false);
  add_tensor(metadata, weights, "mm.2.weight", 4, 128, false);
  add_tensor(metadata, weights, "mm.2.bias", 128, 0, false);
  assert(gguf_write_to_file(metadata, path.c_str(), false));
  gguf_free(metadata);
  ggml_free(weights);
}

// The tiny decoder with its dense feed-forward layers replaced by experts.
void make_moe_model(const std::string &path) {
  constexpr int64_t width = 128;
  constexpr int64_t inner = 256;
  constexpr int64_t experts = 4;
  auto *metadata = gguf_init_empty();
  auto *weights = ggml_init({16u * 1024 * 1024, nullptr, false});
  gguf_set_val_str(metadata, "general.architecture", "llama");
  gguf_set_val_u32(metadata, "llama.context_length", 512);
  gguf_set_val_u32(metadata, "llama.embedding_length", width);
  gguf_set_val_u32(metadata, "llama.block_count", 2);
  gguf_set_val_u32(metadata, "llama.feed_forward_length", inner);
  gguf_set_val_u32(metadata, "llama.attention.head_count", 4);
  gguf_set_val_u32(metadata, "llama.vocab_size", 256);
  gguf_set_val_u32(metadata, "llama.expert_count", experts);
  gguf_set_val_u32(metadata, "llama.expert_used_count", 2);
  gguf_set_val_f32(metadata, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
  tiny_llama_fixture::add_model_vocabulary(metadata, 256);
  const auto add = [&](const std::string &name, int64_t columns, int64_t rows) {
    add_tensor(metadata, weights, name + ".weight", columns, rows, rows == 0);
  };
  const auto add_experts = [&](const std::string &name, int64_t columns, int64_t rows) {
    auto *tensor = ggml_new_tensor_3d(weights, GGML_TYPE_F32, columns, rows, experts);
    ggml_set_name(tensor, (name + ".weight").c_str());
    auto *data = static_cast<float *>(tensor->data);
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
      data[i] = static_cast<float>(i % 17 - 8) * 0.005f;
    }
    gguf_add_tensor(metadata, tensor);
  };
  add("token_embd", width, 256);
  for (const std::string prefix : {"blk.0.", "blk.1."}) {
    for (const char *name : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
      add(prefix + name, width, width);
    }
    add(prefix + "attn_norm", width, 0);
    add(prefix + "ffn_norm", width, 0);
    add(prefix + "ffn_gate_inp", width, experts);
    add_experts(prefix + "ffn_gate_exps", width, inner);
    add_experts(prefix + "ffn_up_exps", width, inner);
    add_experts(prefix + "ffn_down_exps", inner, width);
  }
  add("output_norm", width, 0);
  add("output", width, 256);
  assert(gguf_write_to_file(metadata, path.c_str(), false));
  gguf_free(metadata);
  ggml_free(weights);
}

void projector_free(llama_model *model, const std::string &path, const char *fault) {
  auto params = mtmd_context_params_default();
  params.use_gpu = true;
  params.warmup = false;
  params.n_threads = 2;
  auto *projector = llama_dart_mtmd_init_from_file(path.c_str(), model, &params);
  assert(projector);
  unsigned char rgb[2 * 2 * 3] = {127};
  auto *bitmap = mtmd_bitmap_init(2, 2, rgb);
  auto *chunks = mtmd_input_chunks_init();
  const char *marker = mtmd_default_marker();
  const mtmd_input_text text{marker, std::strlen(marker), true, true};
  const mtmd_bitmap *images[] = {bitmap};
  assert(llama_dart_mtmd_tokenize(projector, chunks, &text, images, 1) == 0);
  const mtmd_input_chunk *image = nullptr;
  for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
    const auto *chunk = mtmd_input_chunks_get(chunks, i);
    if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
      image = chunk;
      break;
    }
  }
  assert(image);
  if (fault) {
    arm(fault);
  }
  const int32_t status = llama_dart_mtmd_encode_chunk(projector, image);
  std::fprintf(stderr, "projector status=%d\n", status);
  if (fault) {
    assert(status != 0);
    assert_injected();
    assert_latch(true);
  } else {
    assert(status == 0);
    assert_latch(false);
  }
  mtmd_input_chunks_free(chunks);
  mtmd_bitmap_free(bitmap);
  free_tracked(projector);
}

struct pending_gpu_work {
  ggml_context *metadata = ggml_init({3 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
  ggml_backend_buffer_t buffer;
  ggml_tensor *output;

  explicit pending_gpu_work(ggml_backend_t backend) {
    auto *input = ggml_new_tensor_1d(metadata, GGML_TYPE_F32, 32);
    output = ggml_add(metadata, input, input);
    auto *graph = ggml_new_graph(metadata);
    ggml_build_forward_expand(graph, output);
    buffer = llama_dart_ggml_backend_alloc_ctx_tensors(metadata, backend);
    assert(buffer);
    float values[32] = {1.0f};
    assert(llama_dart_ggml_backend_tensor_set(input, values, 0, sizeof(values)));
    assert(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
  }

  ~pending_gpu_work() {
    ggml_backend_buffer_free(buffer);
    ggml_free(metadata);
  }
};

void direct_backend_free(ggml_backend_dev_t device, const char *fault) {
  auto *backend = llama_dart_ggml_backend_dev_init(device, nullptr);
  assert(backend);
  assert(llama_dart_exit_track(backend, [](void *object) {
    ggml_backend_free(static_cast<ggml_backend_t>(object));
  }, LLAMA_DART_EXIT_STAGE_BACKEND));
  pending_gpu_work work(backend);
  arm(fault);
  free_tracked(backend);
  assert_injected();
  assert_latch(true);
}

void check_loss_error() {
  const char *error = llama_dart_last_error();
  std::fprintf(stderr, "read error=%s\n", error ? error : "(none)");
  assert_injected();
  assert_latch(true);
  assert(error && std::strstr(error, "ErrorDeviceLost"));
}

void buffer_read(ggml_backend_dev_t device, const char *fault) {
  auto *backend = llama_dart_ggml_backend_dev_init(device, nullptr);
  assert(backend);
  assert(llama_dart_exit_track(backend, [](void *object) {
    ggml_backend_free(static_cast<ggml_backend_t>(object));
  }, LLAMA_DART_EXIT_STAGE_BACKEND));
  {
    pending_gpu_work work(backend);
    ggml_backend_synchronize(backend);
    assert(!std::getenv("LLAMADART_TEST_DEVICE_LOST_HIT"));
    assert_latch(false);

    float value = -1.0f;
    if (fault) {
      // A synchronous tensor read runs its own Vulkan submission and wait.
      arm(fault);
    }
    const bool success = llama_dart_ggml_backend_tensor_get(work.output, &value, 0, sizeof(value));
    std::fprintf(stderr, "buffer read success=%d, value=%a\n",
                 success, static_cast<double>(value));
    if (fault) {
      check_loss_error();
      assert(!success && value == -1.0f);
    } else {
      assert(success && value == 2.0f);
      assert_no_error();
      assert_latch(false);
    }
  }
  free_tracked(backend);
}

// An upload through the staging buffer reads the caller's memory only when it
// synchronizes, before it returns. After a loss the caller frees that memory and
// cleanup synchronizes again.
void pending_write(ggml_backend_dev_t device, const char *fault) {
  auto *backend = llama_dart_ggml_backend_dev_init(device, nullptr);
  assert(backend);
  assert(llama_dart_exit_track(backend, [](void *object) {
    ggml_backend_free(static_cast<ggml_backend_t>(object));
  }, LLAMA_DART_EXIT_STAGE_BACKEND));
  {
    pending_gpu_work work(backend);
    ggml_backend_synchronize(backend);
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    auto *source = static_cast<float *>(
        mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    assert(source != MAP_FAILED);
    for (int i = 0; i < 32; ++i) {
      source[i] = 3.0f;
    }
    if (fault) {
      arm(fault);
    }
    for (int round = 0; round < 2; ++round) {
      bool threw_loss = false;
      try {
        if (round == 0) {
          ggml_backend_tensor_set_async(backend, work.output, source, 0, 32 * sizeof(float));
        }
        ggml_backend_synchronize(backend);
      } catch (const std::exception &error) {
        threw_loss = std::strstr(error.what(), "ErrorDeviceLost") != nullptr;
      }
      assert(threw_loss == (fault != nullptr));
      if (round == 0) {
        assert(munmap(source, page) == 0);
      }
    }
    if (fault) {
      assert_injected();
    } else {
      float value = 0.0f;
      assert(llama_dart_ggml_backend_tensor_get(work.output, &value, 0, sizeof(value)));
      assert(value == 3.0f);
    }
  }
  free_tracked(backend);
}

// The scheduler and the MoE cache wait for an event before they reuse memory.
void event_wait(ggml_backend_dev_t device, const char *fault) {
  auto *backend = llama_dart_ggml_backend_dev_init(device, nullptr);
  assert(backend);
  assert(llama_dart_exit_track(backend, [](void *object) {
    ggml_backend_free(static_cast<ggml_backend_t>(object));
  }, LLAMA_DART_EXIT_STAGE_BACKEND));
  auto *event = ggml_backend_event_new(device);
  assert(event);
  {
    pending_gpu_work work(backend);
    ggml_backend_event_record(event, backend);
    if (fault) {
      arm(fault);
    }
    bool threw_loss = false;
    try {
      ggml_backend_event_synchronize(event);
    } catch (const std::exception &error) {
      threw_loss = std::strstr(error.what(), "ErrorDeviceLost") != nullptr;
    }
    if (fault) {
      assert_injected();
    }
    assert(threw_loss == (fault != nullptr));
  }
  free_tracked(backend);
  ggml_backend_event_free(event);
}

void decision_batch(llama_context *ctx, int32_t start, llama_token first) {
  auto *batch = llama_dart_batch_ext_init(ctx);
  assert(batch);
  for (int32_t i = 0; i < 3; ++i) {
    const int32_t pos = start + i;
    assert(llama_batch_ext_add_token(batch, 0, first + i) == i);
    assert(llama_batch_ext_set_pos(batch, i, &pos));
    assert(llama_batch_ext_set_output_embd(batch, i, true));
    assert(llama_dart_batch_ext_set_pool_span(batch, i, i + 1));
    assert(llama_dart_batch_ext_set_pool_span_type(batch, i + 1,
        i == 0 ? LLAMA_DART_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE
               : LLAMA_DART_POOL_SPAN_TYPE_DECISION_OPTION));
  }
  // The wrapper evaluates synchronously. Use upstream's asynchronous entry
  // point to leave downloads outstanding for the score getter to synchronize.
  assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
  llama_batch_ext_free(batch);
}

std::unique_ptr<pending_gpu_work> delayed_read(llama_context *ctx, const std::string &mode, const char *fault) {
  const bool score = mode == "read-score";
  const bool embedding = mode == "read-embedding";
  const bool token = mode == "read-token";
  auto *sampler = token ? llama_sampler_init_greedy() : nullptr;
  const auto decode_token = [ctx](llama_token value) {
    assert(llama_decode(ctx, llama_batch_get_one(&value, 1)) == 0);
  };

  float previous_score = 0;
  if (score) {
    decision_batch(ctx, 0, 7);
    assert(llama_dart_get_pool_span_score(ctx, 2, &previous_score) == 0);
    assert(std::isfinite(previous_score));
  } else {
    decode_token(7);
    if (embedding) {
      const auto *row = llama_get_embeddings_ith(ctx, -1);
      assert(row && std::isfinite(row[0]));
    } else {
      const auto *row = llama_get_logits_ith(ctx, -1);
      assert(row && std::isfinite(row[0]));
      if (token) {
        assert(llama_dart_sampler_sample(sampler, ctx, -1) != LLAMA_TOKEN_NULL);
      }
    }
  }
  assert_no_error();
  assert_latch(false);

  assert(setenv("LLAMADART_TEST_TRACK_SUBMIT", "1", 1) == 0);
  if (score) {
    decision_batch(ctx, 3, 19);
  } else {
    decode_token(19);
  }
  std::unique_ptr<pending_gpu_work> score_work;
  if (score) {
    // Scalar spans are copied to unpinned host vectors, so the decode can
    // finish their downloads itself. Leave work on the same scheduler to
    // force the score reader to observe a loss even with a cached score.
    auto *backend = ggml_backend_sched_get_backend(ctx->get_sched(), 0);
    assert(backend &&
           std::strcmp(ggml_backend_dev_name(ggml_backend_get_device(backend)), "Vulkan0") == 0);
    score_work = std::make_unique<pending_gpu_work>(backend);
  }
  assert(!std::getenv("LLAMADART_TEST_DEVICE_LOST_HIT"));
  assert_latch(false);
  if (fault) {
    arm(fault);
  }

  if (score) {
    constexpr float untouched = -123.0f;
    float result = untouched;
    const int32_t status = llama_dart_get_pool_span_score(ctx, 2, &result);
    std::fprintf(stderr, "score status=%d previous=%a result=%a\n",
                 status, static_cast<double>(previous_score), static_cast<double>(result));
    if (fault) {
      check_loss_error();
      assert(result == untouched);
      assert(status == LLAMA_DART_STATUS_EXCEPTION);
    } else {
      assert(status == 0 && std::isfinite(result) && result != previous_score);
    }
  } else if (token) {
    const llama_token result = llama_dart_sampler_sample(sampler, ctx, -1);
    std::fprintf(stderr, "sampled token=%d\n", result);
    if (fault) {
      check_loss_error();
      assert(result == LLAMA_TOKEN_NULL);
    } else {
      assert(result != LLAMA_TOKEN_NULL);
    }
  } else if (mode == "delayed-sync") {
    llama_dart_synchronize(ctx);
    if (fault) {
      check_loss_error();
    }
  } else {
    bool threw_loss = false;
    const float *row = nullptr;
    try {
      row = embedding ? llama_get_embeddings_ith(ctx, -1) : llama_get_logits_ith(ctx, -1);
    } catch (const std::exception &error) {
      std::fprintf(stderr, "raw read failed: %s\n", error.what());
      assert(std::strstr(error.what(), "ErrorDeviceLost"));
      threw_loss = true;
    }
    std::fprintf(stderr, "raw %s read returned %s\n", embedding ? "embedding" : "logits",
                 row ? "a row" : "no row");
    if (fault) {
      assert_injected();
      // Raw getters have no status or last-error channel.
      assert(row == nullptr);
      std::fprintf(stderr, "raw read threw device loss=%d\n", threw_loss);
    } else {
      assert(row && std::isfinite(row[0]));
    }
  }
  assert(std::getenv("LLAMADART_TEST_SUBMIT_OK"));
  if (sampler) {
    llama_sampler_free(sampler);
  }
  return score_work;
}

// Loses the device inside the copies of the memory, after a healthy synchronize.
void state_copy(llama_context *ctx, const std::string &mode, const char *fault) {
  assert(decode(ctx) == 0);
  assert_no_error();
  const bool full = mode == "state-full";
  const bool restore = mode == "state-restore";
  const uint32_t flags =
      restore || mode == "state-device" ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : 0;
  const size_t size = full ? llama_state_get_size(ctx)
                           : llama_dart_state_seq_get_size_ext(ctx, 0, flags);
  assert(size != 0);
  std::vector<uint8_t> state(size, 0xA5);

  // A short buffer keeps its own failure: no bytes and no caught exception.
  assert((full ? llama_state_get_data(ctx, state.data(), 1)
               : llama_dart_state_seq_get_data_ext(ctx, state.data(), 1, 0, flags)) == 0);
  assert_no_error();

  if (restore) {
    assert(llama_dart_state_seq_get_data_ext(ctx, state.data(), size, 0, flags) == size);
  }
  llama_dart_synchronize(ctx);
  assert_no_error();
  if (fault) {
    arm(fault);
  }
  size_t written = SIZE_MAX;
  if (full) {
    bool threw_loss = false;
    try {
      written = llama_state_get_data(ctx, state.data(), size);
    } catch (const std::exception &error) {
      threw_loss = std::strstr(error.what(), "ErrorDeviceLost") != nullptr;
    }
    assert(threw_loss == (fault != nullptr));
    assert(fault ? written == SIZE_MAX : written == size);
  } else {
    written = restore
                  ? llama_dart_state_seq_set_data_ext(ctx, state.data(), size, 0, flags)
                  : llama_dart_state_seq_get_data_ext(ctx, state.data(), size, 0, flags);
    std::fprintf(stderr, "copied bytes=%zu of %zu\n", written, size);
    if (fault) {
      check_loss_error();
      assert(written == 0);
    } else {
      assert(written == size);
      assert_no_error();
    }
  }
  if (fault) {
    assert_injected();
    return;
  }

  uint64_t hash = 14695981039346656037u;
  for (const uint8_t byte : state) {
    hash = (hash ^ byte) * 1099511628211u;
  }
  std::printf("state bytes=%zu hash=%016llx\n", size, static_cast<unsigned long long>(hash));

  // The saved state restores the logits of the next token.
  llama_token token = 19;
  assert(llama_dart_decode(ctx, llama_batch_get_one(&token, 1)) == 0);
  const float *row = llama_get_logits_ith(ctx, -1);
  const std::vector<float> expected(row, row + 256);
  llama_memory_clear(llama_get_memory(ctx), true);
  assert((full ? llama_state_set_data(ctx, state.data(), size)
               : llama_dart_state_seq_set_data_ext(ctx, state.data(), size, 0, flags)) == size);
  assert(llama_dart_decode(ctx, llama_batch_get_one(&token, 1)) == 0);
  row = llama_get_logits_ith(ctx, -1);
  assert(std::equal(expected.begin(), expected.end(), row));
  assert_latch(false);
}

} // namespace

int main(int argc, char **argv) {
  assert(argc == 3 || argc == 4);
  const std::string mode = argv[1];
  const std::string directory = argv[2];
  const char *fault = argc == 4 ? argv[3] : nullptr;
  const std::string model_path = directory + "/tiny.gguf";
  const std::string mtp_path = directory + "/mtp.gguf";
  const std::string dflash_path = directory + "/dflash.gguf";
  const std::string moe_path = directory + "/moe.gguf";
  const std::string projector_path = directory + "/projector.gguf";
  const std::string decision_path = directory + "/decision.gguf";
  if (mode == "fixtures") {
    assert(tiny_llama_fixture::make_model(model_path.c_str(), false, true) == 0);
    assert(tiny_llama_fixture::make_model(mtp_path.c_str(), false, true, true) == 0);
    assert(tiny_llama_fixture::make_speculative_draft_model(dflash_path.c_str(), "draft-dflash") == 0);
    make_moe_model(moe_path);
    make_decision_model(decision_path);
    make_projector(projector_path);
    return 0;
  }

  device_lost = reinterpret_cast<bool (*)()>(dlsym(RTLD_DEFAULT, "llama_dart_gpu_device_lost"));
  assert_latch(false);
  llama_dart_set_log_level(0);
  ggml_backend_load_all_from_path(std::getenv("LLAMADART_BIN_DIR"));
  llama_backend_init();
  auto *gpu = ggml_backend_dev_by_name("Vulkan0");
  auto *cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
  assert(gpu && cpu);
  assert(std::strstr(ggml_backend_dev_description(gpu), "llvmpipe"));
  if (mode == "backend") {
    direct_backend_free(gpu, fault);
  } else if (mode == "read-buffer") {
    buffer_read(gpu, fault);
  } else if (mode == "pending-write") {
    pending_write(gpu, fault);
  } else if (mode == "event-wait") {
    event_wait(gpu, fault);
  } else if (mode == "delayed-sync" || mode.rfind("read-", 0) == 0) {
    auto *model = load(mode == "read-score" ? decision_path : model_path, gpu);
    auto params = context_params();
    params.embeddings = mode == "read-embedding" || mode == "read-score";
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    auto *ctx = llama_dart_init_from_model(model, params);
    assert(ctx);
    auto score_work = delayed_read(ctx, mode, fault);
    free_tracked(ctx);
    score_work.reset();
    free_tracked(model);
  } else if (mode.rfind("state-", 0) == 0) {
    auto *model = load(model_path, gpu);
    auto *ctx = llama_dart_init_from_model(model, context_params());
    assert(ctx);
    state_copy(ctx, mode, fault);
    free_tracked(ctx);
    free_tracked(model);
  } else {
    const bool moe = mode == "moe";
    auto *model = load(moe ? moe_path : model_path, gpu, false, moe);
    if (mode == "projector") {
      projector_free(model, projector_path, fault);
      free_tracked(model);
    } else if (mode == "ctx-init") {
      arm(fault);
      assert(llama_dart_init_from_model(model, context_params()) == nullptr);
      assert_no_error();
      assert_injected();
      assert_latch(true);
      free_tracked(model);
    } else {
      auto params = context_params();
      if (moe) {
        assert(setenv("LLAMA_MOE_CACHE_DIRECT_IO", "1", 1) == 0);
        params.moe_cache_size = 4 * 1024 * 1024;
      }
      auto *ctx = llama_dart_init_from_model(model, params);
      assert(ctx);
      if (moe) {
        // Uploads experts from the direct I/O reader, which then waits for the
        // device when it is freed.
        assert(decode(ctx) == 0);
      }
      llama_dart_speculative *spec = nullptr;
      llama_model *draft_model = nullptr;
      const bool mtp = mode == "mtp" || mode == "mtp-init";
      if (mtp || mode == "dflash") {
        draft_model = load(mtp ? mtp_path : dflash_path, gpu, mtp);
        llama_dart_speculative_params draft_params{};
        draft_params.type_names = mtp ? "draft-mtp" : "draft-dflash";
        draft_params.draft_token_max = 4;
        if (mode == "mtp-init") {
          arm(fault);
        }
        spec = llama_dart_speculative_init(model, draft_model, ctx, context_params(), &draft_params);
        if (mode != "mtp-init") {
          assert(spec);
          assert(llama_dart_speculative_get_draft_context(spec));
        }
        if (mode == "dflash") {
          // As a DFlash draft trained on the attention input leaves it.
          const_cast<llama_cparams &>(ctx->get_cparams()).embeddings_layer_inp_attn = true;
        }
      }
      if (!fault) {
        check_healthy_decode(ctx);
        assert_latch(false);
      } else if (mode == "mtp-init") {
        assert(spec == nullptr);
        assert_loss_status(LLAMA_DART_STATUS_EXCEPTION);
      } else if (mode == "raw-free") {
        assert(decode(ctx, true) == 0);
        arm(fault);
      } else {
        arm(fault);
        assert_loss_status(decode(ctx));
        if (mode == "decode") {
          try {
            assert(llama_get_logits_ith(ctx, -1) == nullptr);
            std::puts("raw read after failed decode returned no row");
          } catch (const std::exception &error) {
            assert(std::strstr(error.what(), "ErrorDeviceLost"));
            std::puts("raw read after failed decode threw device loss");
          }
        }
      }
      if (mode == "teardown") {
        llama_dart_clear_last_error();
        llama_dart_exit_teardown();
        assert_no_error();
      } else {
        if (spec) {
          llama_dart_clear_last_error();
          llama_dart_speculative_free(spec);
          assert_no_error();
          assert(!ctx->get_cparams().embeddings_layer_inp_attn);
        }
        if (draft_model) {
          free_tracked(draft_model);
        }
        free_tracked(ctx);
        if (mode == "reload") {
          assert(llama_dart_init_from_model(model, context_params()) == nullptr);
          auto *cpu_model = load(model_path, cpu);
          auto *cpu_ctx = llama_dart_init_from_model(cpu_model, context_params());
          assert(cpu_ctx);
          check_healthy_decode(cpu_ctx);
          free_tracked(cpu_ctx);
          free_tracked(cpu_model);
        }
        free_tracked(model);
      }
      if (fault) {
        assert_injected();
        assert_latch(true);
      }
    }
  }
  assert(llama_dart_exit_tracked_count() == 0);
  std::fprintf(stderr, "%s: cleanup completed with no tracked objects\n", mode.c_str());
}
