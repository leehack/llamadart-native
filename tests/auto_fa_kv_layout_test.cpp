#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "gguf_file_test_support.h"
#include "llama.h"
#include "llama_dart_wrapper.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef NDEBUG
#error "Wrapper contract tests require active assertions"
#endif

namespace {

constexpr uint32_t kEmbd = 64;
constexpr uint32_t kHeadCount = 2; // n_embd_head = 32, divisible by Q8_0 block size 32
constexpr uint32_t kFf = 128;
constexpr uint32_t kBlocks = 2;
constexpr uint32_t kVocab = 64;
constexpr uint32_t kCtx = 128;

constexpr const char *kRecreateLog =
    "flash attention disabled, recreating the memory with transposed V";
constexpr const char *kQuantizedVAutoLog =
    "enabling flash_attn since it is required for quantized V cache";
constexpr const char *kIncompatibleVTransLog = "incompatible V transposition";

struct log_state {
  std::string text;
};

void capture_log(ggml_log_level, const char *text, void *user_data) {
  if (text != nullptr) {
    static_cast<log_state *>(user_data)->text += text;
  }
}

size_t count_occurrences(const std::string &haystack, const char *needle) {
  const size_t len = std::strlen(needle);
  size_t count = 0;
  size_t pos = 0;
  while ((pos = haystack.find(needle, pos)) != std::string::npos) {
    ++count;
    pos += len;
  }
  return count;
}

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

void make_model(const char *path) {
  gguf_context *gguf = gguf_init_empty();
  const auto set = [&](const char *key, uint32_t value) {
    gguf_set_val_u32(gguf, (std::string("llama.") + key).c_str(), value);
  };
  gguf_set_val_str(gguf, "general.architecture", "llama");
  gguf_set_val_str(gguf, "general.name", "llamadart auto fa kv layout test");
  set("context_length", kCtx);
  set("embedding_length", kEmbd);
  set("block_count", kBlocks);
  set("feed_forward_length", kFf);
  set("attention.head_count", kHeadCount);
  set("vocab_size", kVocab);
  gguf_set_val_f32(gguf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
  gguf_set_val_str(gguf, "tokenizer.ggml.model", "no_vocab");

  ggml_init_params params{};
  params.mem_size = 16u * 1024 * 1024;
  ggml_context *ggml = ggml_init(params);
  assert(ggml != nullptr);
  const auto add = [&](const std::string &name, int64_t c, int64_t r) {
    add_tensor(gguf, ggml, name + ".weight", c, r);
  };
  add("token_embd", kEmbd, kVocab);
  for (uint32_t b = 0; b < kBlocks; ++b) {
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

ggml_backend_buffer_t wrap_cpu_buffer(ggml_backend_buffer_type_t buft,
                                      ggml_backend_buffer_t inner) {
  ggml_backend_buffer_i iface{};
  iface.free_buffer = [](ggml_backend_buffer_t buf) {
    ggml_backend_buffer_free(static_cast<ggml_backend_buffer_t>(buf->context));
  };
  iface.get_base = [](ggml_backend_buffer_t buf) -> void * {
    return ggml_backend_buffer_get_base(
        static_cast<ggml_backend_buffer_t>(buf->context));
  };
  iface.init_tensor = [](ggml_backend_buffer_t buf,
                         ggml_tensor *tensor) -> ggml_status {
    return ggml_backend_buffer_init_tensor(
        static_cast<ggml_backend_buffer_t>(buf->context), tensor);
  };
  iface.memset_tensor = [](ggml_backend_buffer_t buf, ggml_tensor *tensor,
                           uint8_t value, size_t offset, size_t size) {
    auto inner_buf = static_cast<ggml_backend_buffer_t>(buf->context);
    if (inner_buf->iface.memset_tensor != nullptr) {
      inner_buf->iface.memset_tensor(inner_buf, tensor, value, offset, size);
    } else {
      std::memset(static_cast<uint8_t *>(tensor->data) + offset, value, size);
    }
  };
  iface.set_tensor = [](ggml_backend_buffer_t buf, ggml_tensor *tensor,
                        const void *data, size_t offset, size_t size) {
    auto inner_buf = static_cast<ggml_backend_buffer_t>(buf->context);
    inner_buf->iface.set_tensor(inner_buf, tensor, data, offset, size);
  };
  iface.get_tensor = [](ggml_backend_buffer_t buf, const ggml_tensor *tensor,
                        void *data, size_t offset, size_t size) {
    auto inner_buf = static_cast<ggml_backend_buffer_t>(buf->context);
    inner_buf->iface.get_tensor(inner_buf, tensor, data, offset, size);
  };
  iface.clear = [](ggml_backend_buffer_t buf, uint8_t value) {
    ggml_backend_buffer_clear(static_cast<ggml_backend_buffer_t>(buf->context),
                              value);
  };
  iface.reset = [](ggml_backend_buffer_t buf) {
    auto inner_buf = static_cast<ggml_backend_buffer_t>(buf->context);
    if (inner_buf->iface.reset != nullptr) {
      inner_buf->iface.reset(inner_buf);
    }
  };
  return ggml_backend_buffer_init(buft, iface, inner,
                                  ggml_backend_buffer_get_size(inner));
}

struct fake_gpu_state {
  const char *name;
  const char *description;
  bool decline_fa;
  ggml_backend_dev_t cpu_dev;
  ggml_backend_buffer_type_t cpu_buft;
  ggml_guid guid;
  ggml_backend_buffer_type buft;
  ggml_backend_device dev;

  fake_gpu_state(const char *name_in, const char *desc_in, bool decline_fa_in)
      : name(name_in),
        description(desc_in),
        decline_fa(decline_fa_in),
        cpu_dev(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)),
        cpu_buft(nullptr),
        guid{0x4c, 0x44, 0x46, 0x41, 0x54, 0x45, 0x53, 0x54,
             0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x62},
        buft{},
        dev{} {
    assert(cpu_dev != nullptr);
    cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);
    assert(cpu_buft != nullptr);
    if (decline_fa) {
      guid[15] = 0x01;
    } else {
      guid[15] = 0x02;
    }

    buft.device = &dev;
    buft.context = this;
    buft.iface.get_name = [](ggml_backend_buffer_type_t b) {
      return static_cast<fake_gpu_state *>(b->context)->name;
    };
    buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t b,
                                 size_t size) -> ggml_backend_buffer_t {
      auto *state = static_cast<fake_gpu_state *>(b->context);
      ggml_backend_buffer_t inner =
          ggml_backend_buft_alloc_buffer(state->cpu_buft, size);
      if (inner == nullptr) {
        return nullptr;
      }
      return wrap_cpu_buffer(b, inner);
    };
    buft.iface.get_alignment = [](ggml_backend_buffer_type_t b) {
      return ggml_backend_buft_get_alignment(
          static_cast<fake_gpu_state *>(b->context)->cpu_buft);
    };
    buft.iface.get_max_size = [](ggml_backend_buffer_type_t b) {
      return ggml_backend_buft_get_max_size(
          static_cast<fake_gpu_state *>(b->context)->cpu_buft);
    };
    buft.iface.get_alloc_size = [](ggml_backend_buffer_type_t b,
                                   const ggml_tensor *tensor) {
      return ggml_backend_buft_get_alloc_size(
          static_cast<fake_gpu_state *>(b->context)->cpu_buft, tensor);
    };
    // Mark as host-compatible so CPU supports fallback FLASH_ATTN_EXT inputs.
    buft.iface.is_host = [](ggml_backend_buffer_type_t) { return true; };

    // Keep dev.reg null so llama_context does not call CPU set_n_threads on
    // the wrapper backend whose context points at inner instead of CPU state.
    dev.reg = nullptr;
    dev.context = this;
    dev.iface.get_name = [](ggml_backend_dev_t d) {
      return static_cast<fake_gpu_state *>(d->context)->name;
    };
    dev.iface.get_description = [](ggml_backend_dev_t d) {
      return static_cast<fake_gpu_state *>(d->context)->description;
    };
    dev.iface.get_memory = [](ggml_backend_dev_t, size_t *free,
                              size_t *total) {
      *free = 1024ull * 1024 * 1024;
      *total = 1024ull * 1024 * 1024;
    };
    dev.iface.get_type = [](ggml_backend_dev_t) {
      return GGML_BACKEND_DEVICE_TYPE_GPU;
    };
    dev.iface.get_props = [](ggml_backend_dev_t d,
                             ggml_backend_dev_props *props) {
      props->name = d->iface.get_name(d);
      props->description = d->iface.get_description(d);
      props->type = d->iface.get_type(d);
      d->iface.get_memory(d, &props->memory_free, &props->memory_total);
      props->caps = {};
    };
    dev.iface.init_backend = [](ggml_backend_dev_t d,
                                const char *params) -> ggml_backend_t {
      auto *state = static_cast<fake_gpu_state *>(d->context);
      ggml_backend_t inner = ggml_backend_dev_init(state->cpu_dev, params);
      assert(inner != nullptr);
      ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(state->cpu_dev);
      if (cpu_reg != nullptr) {
        auto set_n_threads =
            reinterpret_cast<ggml_backend_set_n_threads_t>(
                ggml_backend_reg_get_proc_address(
                    cpu_reg, "ggml_backend_set_n_threads"));
        if (set_n_threads != nullptr) {
          set_n_threads(inner, 2);
        }
      }
      auto *wrapped = new ggml_backend{};
      wrapped->guid = &state->guid;
      wrapped->device = d;
      wrapped->context = inner;
      wrapped->iface.get_name = [](ggml_backend_t b) {
        return static_cast<fake_gpu_state *>(b->device->context)->name;
      };
      wrapped->iface.free = [](ggml_backend_t b) {
        ggml_backend_free(static_cast<ggml_backend_t>(b->context));
        delete b;
      };
      wrapped->iface.graph_compute = [](ggml_backend_t b,
                                        ggml_cgraph *cgraph) {
        return ggml_backend_graph_compute(
            static_cast<ggml_backend_t>(b->context), cgraph);
      };
      wrapped->iface.synchronize = [](ggml_backend_t b) {
        ggml_backend_synchronize(static_cast<ggml_backend_t>(b->context));
      };
      return wrapped;
    };
    dev.iface.get_buffer_type = [](ggml_backend_dev_t d) {
      return &static_cast<fake_gpu_state *>(d->context)->buft;
    };
    dev.iface.supports_op = [](ggml_backend_dev_t d, const ggml_tensor *op) {
      auto *state = static_cast<fake_gpu_state *>(d->context);
      if (state->decline_fa && op->op == GGML_OP_FLASH_ATTN_EXT) {
        return false;
      }
      return ggml_backend_dev_supports_op(state->cpu_dev, op);
    };
    dev.iface.supports_buft = [](ggml_backend_dev_t d,
                                 ggml_backend_buffer_type_t b) {
      auto *state = static_cast<fake_gpu_state *>(d->context);
      return b == &state->buft ||
             ggml_backend_dev_supports_buft(state->cpu_dev, b);
    };
  }
};

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;
using batch_ptr =
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;

model_ptr load_model(const char *path, fake_gpu_state &gpu) {
  ggml_backend_dev_t devices[] = {&gpu.dev, nullptr};
  auto params = llama_model_default_params();
  params.devices = devices;
  params.n_gpu_layers = 99;
  model_ptr model(llama_model_load_from_file(path, params), llama_model_free);
  assert(model != nullptr);
  return model;
}

llama_context_params make_ctx_params(llama_flash_attn_type fa_type,
                                     ggml_type type_v = GGML_TYPE_F16) {
  auto params = llama_context_default_params();
  params.n_ctx = kCtx;
  params.n_batch = 32;
  params.n_ubatch = 32;
  params.n_seq_max = 1;
  params.n_threads = 2;
  params.n_threads_batch = 2;
  params.offload_kqv = true;
  params.op_offload = true;
  params.flash_attn_type = fa_type;
  params.type_k = GGML_TYPE_F16;
  params.type_v = type_v;
  return params;
}

context_ptr init_ctx(llama_model *model, llama_flash_attn_type fa_type,
                     log_state &logs, ggml_type type_v = GGML_TYPE_F16) {
  logs.text.clear();
  return context_ptr(
      llama_init_from_model(model, make_ctx_params(fa_type, type_v)),
      llama_free);
}

std::vector<float> decode_tokens(llama_context *ctx,
                                 const std::vector<llama_token> &tokens,
                                 llama_pos pos_start) {
  batch_ptr batch(llama_batch_ext_init(ctx), llama_batch_ext_free);
  assert(batch != nullptr);
  for (size_t i = 0; i < tokens.size(); ++i) {
    const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
    const llama_pos pos = pos_start + static_cast<llama_pos>(i);
    const bool want_logits = i + 1 == tokens.size();
    assert(idx >= 0);
    assert(llama_batch_ext_set_pos(batch.get(), idx, &pos));
    assert(llama_batch_ext_set_output_logits(batch.get(), idx, want_logits));
  }
  const int status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
  assert(status == 0);
  const float *logits = llama_get_logits_ith(ctx, -1);
  assert(logits != nullptr);
  return {logits, logits + kVocab};
}

size_t argmax(const std::vector<float> &logits) {
  return static_cast<size_t>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
  assert(a.size() == b.size());
  float max_diff = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
  }
  return max_diff;
}

std::vector<uint8_t> save_state(llama_context *ctx) {
  const size_t size = llama_state_get_size(ctx);
  assert(size > 0);
  std::vector<uint8_t> buf(size);
  const size_t written = llama_state_get_data(ctx, buf.data(), buf.size());
  assert(written > 0 && written <= buf.size());
  buf.resize(written);
  return buf;
}

size_t load_state(llama_context *ctx, const std::vector<uint8_t> &state,
                  log_state &logs) {
  logs.text.clear();
  return llama_state_set_data(ctx, state.data(), state.size());
}

void test_declining_backend_f16(const char *model_path, log_state &logs) {
  fake_gpu_state gpu("FakeGPU0", "Declining FA test GPU", true);
  model_ptr model = load_model(model_path, gpu);

  const std::vector<llama_token> prompt = {1, 5, 11, 23};
  const std::vector<llama_token> cont = {7};

  context_ptr ctx_disabled =
      init_ctx(model.get(), LLAMA_FLASH_ATTN_TYPE_DISABLED, logs);
  assert(ctx_disabled != nullptr);
  assert(count_occurrences(logs.text, kRecreateLog) == 0);
  const auto logits_disabled = decode_tokens(ctx_disabled.get(), prompt, 0);
  const auto state_disabled = save_state(ctx_disabled.get());
  const auto cont_disabled = decode_tokens(ctx_disabled.get(), cont, 4);

  context_ptr ctx_enabled =
      init_ctx(model.get(), LLAMA_FLASH_ATTN_TYPE_ENABLED, logs);
  assert(ctx_enabled != nullptr);
  assert(count_occurrences(logs.text, kRecreateLog) == 0);
  decode_tokens(ctx_enabled.get(), prompt, 0);
  const auto state_enabled = save_state(ctx_enabled.get());

  context_ptr ctx_auto =
      init_ctx(model.get(), LLAMA_FLASH_ATTN_TYPE_AUTO, logs);
  assert(ctx_auto != nullptr);
  const size_t recreate_count = count_occurrences(logs.text, kRecreateLog);
  if (recreate_count != 1) {
    std::fprintf(stderr, "FAIL: expected 1 recreate log, got %zu\n",
                 recreate_count);
  }
  const size_t loaded_disabled =
      load_state(ctx_auto.get(), state_disabled, logs);
  if (loaded_disabled == 0) {
    std::fprintf(stderr,
                 "FAIL: DISABLED -> AUTO state load rejected (log: %s)\n",
                 logs.text.c_str());
  }
  assert(recreate_count == 1);
  assert(loaded_disabled > 0);

  const auto cont_auto_from_disabled = decode_tokens(ctx_auto.get(), cont, 4);
  assert(argmax(cont_auto_from_disabled) == argmax(cont_disabled));
  assert(max_abs_diff(cont_auto_from_disabled, cont_disabled) < 1e-4f);

  llama_memory_clear(llama_get_memory(ctx_auto.get()), true);
  const auto logits_auto = decode_tokens(ctx_auto.get(), prompt, 0);
  assert(argmax(logits_auto) == argmax(logits_disabled));
  assert(max_abs_diff(logits_auto, logits_disabled) < 1e-4f);
  const auto state_auto = save_state(ctx_auto.get());

  const size_t loaded_auto = load_state(ctx_disabled.get(), state_auto, logs);
  assert(loaded_auto > 0);
  const auto cont_disabled_from_auto =
      decode_tokens(ctx_disabled.get(), cont, 4);
  assert(argmax(cont_disabled_from_auto) == argmax(cont_disabled));
  assert(max_abs_diff(cont_disabled_from_auto, cont_disabled) < 1e-4f);

  const size_t loaded_enabled = load_state(ctx_auto.get(), state_enabled, logs);
  assert(loaded_enabled == 0);
  assert(logs.text.find(kIncompatibleVTransLog) != std::string::npos);

  std::puts("PASS: declining backend F16");
}

void test_declining_backend_q8_v(const char *model_path, log_state &logs) {
  fake_gpu_state gpu("FakeGPU0", "Declining FA test GPU", true);
  model_ptr model = load_model(model_path, gpu);

  context_ptr ctx_auto_q8 = init_ctx(model.get(), LLAMA_FLASH_ATTN_TYPE_AUTO,
                                     logs, GGML_TYPE_Q8_0);
  assert(ctx_auto_q8 != nullptr);
  assert(logs.text.find(kQuantizedVAutoLog) != std::string::npos);
  assert(count_occurrences(logs.text, kRecreateLog) == 0);

  context_ptr ctx_disabled_q8 = init_ctx(
      model.get(), LLAMA_FLASH_ATTN_TYPE_DISABLED, logs, GGML_TYPE_Q8_0);
  assert(ctx_disabled_q8 == nullptr);

  std::puts("PASS: declining backend Q8_0 V");
}

void test_accepting_backend_f16(const char *model_path, log_state &logs) {
  fake_gpu_state gpu("FakeGPU1", "Accepting FA test GPU", false);
  model_ptr model = load_model(model_path, gpu);

  const std::vector<llama_token> prompt = {1, 5, 11, 23};

  context_ptr ctx_enabled =
      init_ctx(model.get(), LLAMA_FLASH_ATTN_TYPE_ENABLED, logs);
  assert(ctx_enabled != nullptr);
  decode_tokens(ctx_enabled.get(), prompt, 0);
  const auto state_enabled = save_state(ctx_enabled.get());

  context_ptr ctx_disabled =
      init_ctx(model.get(), LLAMA_FLASH_ATTN_TYPE_DISABLED, logs);
  assert(ctx_disabled != nullptr);
  decode_tokens(ctx_disabled.get(), prompt, 0);
  const auto state_disabled = save_state(ctx_disabled.get());

  context_ptr ctx_auto =
      init_ctx(model.get(), LLAMA_FLASH_ATTN_TYPE_AUTO, logs);
  assert(ctx_auto != nullptr);
  assert(count_occurrences(logs.text, kRecreateLog) == 0);
  assert(load_state(ctx_auto.get(), state_enabled, logs) > 0);
  assert(load_state(ctx_auto.get(), state_disabled, logs) == 0);
  assert(logs.text.find(kIncompatibleVTransLog) != std::string::npos);

  std::puts("PASS: accepting backend F16");
}

} // namespace

int main() {
#ifdef LLAMADART_TEST_CPU_BACKEND
  assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#else
  ggml_backend_load_all();
#endif
  llama_backend_init();

  log_state logs;
  llama_log_set(capture_log, &logs);

  const gguf_file_test::temp_directory dir("llamadart-auto-fa-kv");
  const auto model_path = dir.path / "tiny-llama.gguf";
  make_model(model_path.u8string().c_str());

  test_declining_backend_f16(model_path.u8string().c_str(), logs);
  test_declining_backend_q8_v(model_path.u8string().c_str(), logs);
  test_accepting_backend_f16(model_path.u8string().c_str(), logs);

  llama_log_set(nullptr, nullptr);
  llama_backend_free();
  return 0;
}
