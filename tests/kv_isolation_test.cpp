#include "ggml-backend.h"
#include "llama.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kOwnTokens = 48;
constexpr int kOffset = 37;
constexpr int kHole = 29;

using own_prompt = std::array<llama_token, kOwnTokens>;
using foreign_prompt = std::array<llama_token, kOffset + kHole>;

struct layout {
  const char *name;
  int before;
  int between;
};

std::vector<float> decode_layout(llama_context *ctx, int vocab_size,
                                 const own_prompt &own,
                                 const foreign_prompt &foreign,
                                 const layout &placement) {
  llama_memory_clear(llama_get_memory(ctx), true);
  std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
      llama_batch_ext_init(ctx), llama_batch_ext_free);
  if (!batch) {
    throw std::runtime_error("cannot allocate KV isolation batch");
  }
  const auto decode = [&](llama_seq_id seq, const llama_token *tokens,
                          int count, int position, bool logits = false) {
    if (count == 0) {
      return true;
    }
    llama_batch_ext_clear(batch.get());
    for (int i = 0; i < count; ++i) {
      const int index = llama_batch_ext_add_token(batch.get(), seq, tokens[i]);
      const llama_pos pos = position + i;
      if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &pos) ||
          !llama_batch_ext_set_output_logits(batch.get(), index, logits)) {
        throw std::runtime_error("cannot populate KV isolation batch");
      }
    }
    const int status =
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (status != 0) {
      std::fprintf(stderr, "%s: decode seq %d at %d failed (%d)\n",
                   placement.name, seq, position, status);
    }
    return status == 0;
  };

  constexpr int split = kOwnTokens / 2;
  const bool decoded =
      decode(1, foreign.data(), placement.before, 0) &&
      decode(0, own.data(), split, 0) &&
      decode(1, foreign.data() + placement.before, placement.between,
             placement.before) &&
      decode(0, own.data() + split, kOwnTokens - split - 1, split) &&
      decode(0, own.data() + kOwnTokens - 1, 1, kOwnTokens - 1, true);
  const float *logits = decoded ? llama_get_logits_ith(ctx, 0) : nullptr;
  if (logits == nullptr) {
    throw std::runtime_error("missing sequence 0 logits");
  }
  return {logits, logits + vocab_size};
}

double nmse(const std::vector<float> &reference,
            const std::vector<float> &actual) {
  double error = 0;
  double norm = 0;
  for (size_t i = 0; i < reference.size(); ++i) {
    const double expected = reference[i];
    const double delta = actual[i] - expected;
    error += delta * delta;
    norm += expected * expected;
  }
  return error / norm;
}

bool check_layouts(llama_model *model, int vocab_size, bool flash,
                   ggml_type cache_type) {
  auto params = llama_context_default_params();
  params.n_ctx = 512;
  params.n_batch = params.n_ubatch = 64;
  params.n_seq_max = 2;
  params.n_threads = params.n_threads_batch = 2;
  params.kv_unified = true;
  params.op_offload = params.offload_kqv = false;
  params.flash_attn_type =
      flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
  params.type_k = params.type_v = cache_type;
  std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
      llama_init_from_model(model, params), llama_free);
  if (!ctx) {
    throw std::runtime_error("cannot create CPU KV isolation context");
  }

  own_prompt own;
  foreign_prompt foreign, changed_foreign;
  std::iota(own.begin(), own.end(), 7);
  std::iota(foreign.begin(), foreign.end(), 64);
  std::iota(changed_foreign.begin(), changed_foreign.end(), 160);
  own_prompt changed_own = own;
  changed_own[10] = 63;

  const layout layouts[] = {
      {"offset37", kOffset, 0},
      {"hole29", 0, kHole},
      {"offset37-hole29", kOffset, kHole},
  };
  bool passed = true;
  for (const layout &placement : layouts) {
    const auto reference =
        decode_layout(ctx.get(), vocab_size, own, foreign, placement);
    const auto other =
        decode_layout(ctx.get(), vocab_size, own, changed_foreign, placement);
    const auto control =
        decode_layout(ctx.get(), vocab_size, changed_own, foreign, placement);
    if (std::memcmp(reference.data(), other.data(),
                    reference.size() * sizeof(float)) != 0) {
      std::fprintf(stderr,
                   "FA %s, %s KV, %s: foreign tokens changed logits "
                   "(NMSE %.6g)\n",
                   flash ? "on" : "off", ggml_type_name(cache_type),
                   placement.name, nmse(reference, other));
      passed = false;
    }
    const double control_nmse = nmse(reference, control);
    if (!std::isfinite(control_nmse) || control_nmse <= 1e-3) {
      std::fprintf(stderr,
                   "FA %s, %s KV, %s: expected own-token NMSE > 1e-3, "
                   "got %.6g\n",
                   flash ? "on" : "off", ggml_type_name(cache_type),
                   placement.name, control_nmse);
      passed = false;
    }
  }
  return passed;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s MODEL\n", argv[0]);
    return 2;
  }
  llama_backend_init();
#ifdef LLAMADART_TEST_CPU_BACKEND
  if (ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) == nullptr) {
    std::fprintf(stderr, "cannot load CPU backend\n");
    return 1;
  }
#endif

  ggml_backend_dev_t no_devices[] = {nullptr};
  auto params = llama_model_default_params();
  params.devices = no_devices;
  params.n_gpu_layers = 0;
  std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
      llama_model_load_from_file(argv[1], params), llama_model_free);
  if (!model) {
    return 1;
  }

  const int vocab_size =
      llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
  bool passed = true;
  try {
    for (bool flash : {false, true}) {
      for (ggml_type cache_type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        if (!check_layouts(model.get(), vocab_size, flash, cache_type)) {
          passed = false;
        }
      }
    }
  } catch (const std::runtime_error &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  return passed ? 0 : 1;
}
