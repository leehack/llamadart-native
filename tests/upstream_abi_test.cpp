#include "llama_dart_wrapper.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "mtmd-helper.h"

#include <cassert>
#include <cstddef>
#include <cstdio>
#include <string>

#ifdef NDEBUG
#error "ABI canaries require active assertions"
#endif

#define LLAMADART_ABI_SOURCE "f1abd29bce8675f9c57a8d970e8a520b37f87b2a"

namespace {
// Test/handoff admission harness. The consumer must gate its own first FFI
// struct call. This owner test cannot change an already published consumer.
bool admits(const char *identity) {
  if (!identity) return false;
  const std::string value(identity);
  if (value.rfind("llamadart-native-build/1;", 0) != 0) return false;
  const std::string key = ";llama.cpp=";
  const auto at = value.find(key);
  if (at == std::string::npos || value.find(key, at + 1) != std::string::npos) return false;
  const auto end = value.find(';', at + key.size());
  if (end == std::string::npos) return false;
  const auto source = value.substr(at + key.size(), end - at - key.size());
  return source == LLAMADART_ABI_SOURCE;
}

template<class Defaults>
bool admitted_defaults(const char *identity, Defaults defaults) {
  if (!admits(identity)) return false;
  defaults();
  return true;
}
}

int main() {
  int calls = 0;
  const auto spy = [&] { ++calls; };
  for (const char *identity : {static_cast<const char *>(nullptr), "", "unknown",
      "llamadart-native-build/2;llama.cpp=" LLAMADART_ABI_SOURCE ";",
      "llamadart-native-build/1;llama.cpp=unknown;",
      "llamadart-native-build/1;llama.cpp=" LLAMADART_ABI_SOURCE "+dirty.123;",
      "llamadart-native-build/1;llama.cpp=" LLAMADART_ABI_SOURCE ";llama.cpp=unknown;"}) {
    assert(!admitted_defaults(identity, spy));
  }
  assert(!admitted_defaults("llamadart-native-build/1;llama.cpp=1579b02545274244eb159d204218d8dfab37baf0;", spy));
  assert(!admitted_defaults("llamadart-native-build/1;llama.cpp=171527522610996f5f0acf12334e185156ca8f44;", spy));
  assert(!admitted_defaults("llamadart-native-build/1;llama.cpp=7b923e60af99239b876f33c192b736623ab573cf;", spy));
  assert(calls == 0); // No by-value call made on any refused runtime.
  const auto check_defaults = [&] {
    ++calls;
    const auto model = llama_model_default_params();
    const auto context = llama_context_default_params();
    assert(!model.load_mtp && !model.vocab_only);
    assert(context.moe_cache_size == 0 && context.ctx_other == nullptr);
    assert(!context.abort_callback && !context.abort_callback_data);
    assert(!context.samplers && context.n_samplers == 0);
    assert(context.type_k == GGML_TYPE_F16 && context.type_v == GGML_TYPE_F16);
    assert(context.moe_cache_cpu_share == 0.0f);
    assert(context.type_act == GGML_TYPE_F32);
    assert(context.moe_cache_host_size == 0 && context.kv_offload_dir == nullptr);
  };
  assert(admitted_defaults(llama_dart_build_identity(), check_defaults));
  assert(calls == 1);
  // All currently shipped native ABIs are 64-bit. Do not silently bless an
  // unreviewed 32-bit ABI from host-only size assertions.
  static_assert(sizeof(void *) == 8, "review layout for this ABI");
  static_assert(alignof(llama_context_params) == 8, "context alignment changed");
  static_assert(sizeof(llama_model_params) == 80);
  // llama_dart_decode and llama_dart_encode retain the by-value llama_batch
  // ABI after the live ASR step moved to the extended batch API.
  static_assert(sizeof(llama_batch) == 56 && alignof(llama_batch) == 8);
  static_assert(offsetof(llama_batch, token) == 8 && offsetof(llama_batch, embd) == 16 &&
                offsetof(llama_batch, pos) == 24 && offsetof(llama_batch, n_seq_id) == 32 &&
                offsetof(llama_batch, seq_id) == 40 && offsetof(llama_batch, logits) == 48);
  static_assert(sizeof(mtmd_helper_gen_audio_inp) == 96);
  static_assert(alignof(mtmd_helper_gen_audio_inp) == 8);
  static_assert(offsetof(mtmd_helper_gen_audio_inp, speaker_ref) == 32);
  static_assert(offsetof(mtmd_helper_gen_audio_inp, lang) == 48);
  static_assert(offsetof(mtmd_helper_gen_audio_inp, temp) == 64);
  static_assert(offsetof(mtmd_helper_gen_audio_inp, seed) == 68);
  static_assert(offsetof(mtmd_helper_gen_audio_inp, speed) == 72);
  static_assert(offsetof(mtmd_helper_gen_audio_inp, out_type) == 88);
  static_assert(sizeof(mtmd_gen_audio_info) == 32);
  static_assert(offsetof(mtmd_gen_audio_info, sample_rate) == 4);
  static_assert(offsetof(mtmd_gen_audio_info, n_channels) == 8);
  static_assert(offsetof(mtmd_gen_audio_info, model_variant) == 16);
  static_assert(offsetof(mtmd_gen_audio_info, n_voices) == 24);
  static_assert(sizeof(mtmd_gen_inp) == 112);
  static_assert(sizeof(mtmd_helper_init_opt) == 56 && alignof(mtmd_helper_init_opt) == 8);
  static_assert(offsetof(mtmd_helper_init_opt, audio_resample_sinc) == 48);
  static_assert(sizeof(mtmd_helper_video_init_params) == 48 && alignof(mtmd_helper_video_init_params) == 8);
  static_assert(offsetof(mtmd_helper_video_init_params, decoder) == 32);
  static_assert(offsetof(mtmd_helper_video_init_params, no_pixel_aspect) == 40);
  static_assert(sizeof(mtmd_helper_video_stream_info) == 28 && alignof(mtmd_helper_video_stream_info) == 4);
  static_assert(offsetof(mtmd_helper_video_stream_info, stored_width) == 20);
  static_assert(offsetof(mtmd_helper_video_stream_info, stored_height) == 24);
  static_assert(GGML_TYPE_PTQ1_0 == 143 && GGML_TYPE_COUNT == 144);
  static_assert(LLAMA_FTYPE_MOSTLY_PTQ1_0 == 143 && GGML_FTYPE_MOSTLY_PTQ1_0 == 129);
  static_assert(MTMD_GEN_AUDIO_TYPE_REVERB == 15);
  static_assert(sizeof(mtmd_helper_cap) == 9);
  static_assert(offsetof(mtmd_helper_cap, audio_stream) == 4);
  static_assert(offsetof(mtmd_helper_cap, audio_duplex) == 5);
  static_assert(offsetof(mtmd_helper_cap, text_gen) == 6);
  static_assert(sizeof(llama_model_quantize_params) == 144);
  static_assert(sizeof(ggml_backend_dev_props) == 56);
  static_assert(sizeof(ggml_backend_dev_caps) == 6);
  static_assert(offsetof(ggml_backend_dev_caps, fast_async_host_input) == 5);
  static_assert(GGML_OP_COUNT == 101);
  static_assert(RPC_PROTO_MAJOR_VERSION == 12 && RPC_PROTO_MINOR_VERSION == 0 &&
                RPC_PROTO_PATCH_VERSION == 0);
  assert(mtmd_helper_gen_audio_inp_default().temp == -1.0f);
  assert(mtmd_helper_gen_audio_inp_default().speed == 1.0f);
  const auto helper = mtmd_helper_init_opt_default();
  assert(!helper.video_params.no_pixel_aspect && !helper.audio_resample_sinc);
  int32_t (*volatile swa_layer_query)(const llama_model *) = llama_model_n_layer_swa;
  assert(swa_layer_query != nullptr);
  static_assert(sizeof(llama_context_params) == 200);
  static_assert(offsetof(llama_context_params, type_act) == 112);
  static_assert(offsetof(llama_context_params, moe_cache_size) == 120);
  static_assert(offsetof(llama_context_params, moe_cache_cpu_share) == 128);
  static_assert(offsetof(llama_context_params, moe_cache_host_size) == 136);
  static_assert(offsetof(llama_context_params, kv_offload_dir) == 144);
  static_assert(offsetof(llama_context_params, abort_callback) == 152);
  static_assert(offsetof(llama_context_params, samplers) == 176);
  static_assert(offsetof(llama_context_params, ctx_other) == 192);
  // Taking the address resolves each deprecated export against the library.
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  const void *deprecated_exports[] = {
      reinterpret_cast<const void *>(&llama_batch_get_one),
      reinterpret_cast<const void *>(&llama_batch_init),
      reinterpret_cast<const void *>(&llama_batch_free),
      reinterpret_cast<const void *>(&llama_encode),
      reinterpret_cast<const void *>(&llama_decode)};
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
  for (const void *entry : deprecated_exports) assert(entry != nullptr);
  std::printf("context: sizeof=%zu alignof=%zu moe_cache=%zu abort=%zu samplers=%zu ctx_other=%zu; model=%zu; audio_input=%zu; ggml_ops=%d\n",
      sizeof(llama_context_params), alignof(llama_context_params),
      offsetof(llama_context_params, moe_cache_size), offsetof(llama_context_params, abort_callback),
      offsetof(llama_context_params, samplers), offsetof(llama_context_params, ctx_other),
      sizeof(llama_model_params), sizeof(mtmd_helper_gen_audio_inp), GGML_OP_COUNT);
}
