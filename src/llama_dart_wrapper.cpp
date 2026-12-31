#include "llama_dart_wrapper.h"
#include "llama_dart_asr_stream_internal.h"
#include "llama_dart_barrier_internal.h"
#include "llama_dart_cancel_eval_internal.h"
#include "llama_dart_diffusion_internal.h"
#include "llama_dart_device_memory.h"
#if defined(LLAMADART_TESTING)
#include "llama_dart_asr_test_hooks.h"
#include "llama_dart_control_vector_test_hooks.h"
#include "llama_dart_exit_test_hooks.h"
#include "llama_dart_fit_test_hooks.h"
#include "llama_dart_grammar_top_k_test_hooks.h"
#include "llama_dart_model_fd_test_hooks.h"
#include "llama_dart_reasoning_budget_test_hooks.h"
#include "llama_dart_threadpool_test_hooks.h"
#include "llama_dart_tts_test_hooks.h"
#include "llama_dart_video_test_hooks.h"
#include "llama_dart_vocab_test_hooks.h"
#endif
#include "llama_dart_evaluate_internal.h"
#include "llama_dart_gguf_internal.h"
#include "llama_dart_image_token_limit_internal.h"
#include "llama_dart_mtmd_compat.h"
#include "llama_dart_speculative_compat.h"
#include "llama_dart_speculative_internal.h"
#include "llama_dart_threadpool_internal.h"
#include "llama_dart_token_batch_internal.h"
#include "llama_dart_tts_eval_internal.h"
#include "llama_dart_tts_batch_internal.h"
#include "llama_dart_tts_internal.h"
#include "llama_dart_tts_sampler_internal.h"
#include "llama_dart_tts_stream_internal.h"
#include "llama_dart_tts_seed_internal.h"
#include "llama_dart_tts_types_internal.h"
#include "llama_dart_video_decoder_internal.h"
#include "llama_dart_vocab_internal.h"

#include "chat.h"
#include "common.h"
#include "fit.h"
#include "ggml.h"
#include "llama-ext.h"
#include "log.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "reasoning-budget.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__) && !defined(__ANDROID__)
#define LLAMA_DART_EXIT_ON_LINUX 1
#include <link.h>

// GCC can declare __dso_handle implicitly through a precompiled header.
extern "C" __attribute__((visibility("hidden"))) void *llama_dart_dso_handle
    __asm__("__dso_handle");
#endif

#if defined(__APPLE__) || defined(LLAMA_DART_EXIT_ON_LINUX)
#include <dlfcn.h>
#endif
#if defined(__APPLE__)
#include <TargetConditionals.h>
#ifndef TARGET_OS_VISION
#define TARGET_OS_VISION 0
#endif
#endif

// Global log level (0=none, 1=debug, 2=info, 3=warn, 4=error)
static std::atomic<int> g_dart_log_level{3}; // Default to WARN
// Track last non-CONT severity so continuation lines inherit proper level.
static std::atomic<int> g_last_non_cont_level{GGML_LOG_LEVEL_NONE};
// common_fit_params swaps the global llama log callback while it measures.
// Fits and llama_dart_set_log_level take this lock so that neither restores a
// callback the other has replaced.
static std::mutex g_dart_fit_log_mutex;

static int llama_dart_common_log_verbosity(int level) {
  switch (level) {
  case 0:
    return -1;
  case 1:
    return LOG_LEVEL_DEBUG;
  case 2:
    return LOG_LEVEL_INFO;
  case 3:
    return LOG_LEVEL_WARN;
  case 4:
  default:
    return LOG_LEVEL_ERROR;
  }
}

static bool llama_dart_linux_exit_requested();

static bool llama_dart_tts_cancelled(llama_dart_tts *tts) {
  return llama_dart_linux_exit_requested() ||
         llama_dart_tts_cancel_observed(&tts->cancel_requested,
                                        tts->cancel_flag);
}

struct llama_dart_tts_eval_scope;

static thread_local llama_dart_tts_eval_scope *llama_dart_tts_active_eval =
    nullptr;

struct llama_dart_tts_eval_scope {
  llama_dart_tts *tts;
  llama_dart_tts_eval_chunker chunker;
  llama_dart_tts_eval_scope *previous;
  bool cpu_only;

  explicit llama_dart_tts_eval_scope(llama_dart_tts *task, bool cpu_only = false)
      : tts(task), previous(llama_dart_tts_active_eval), cpu_only(cpu_only) {
    llama_dart_tts_active_eval = this;
  }
  ~llama_dart_tts_eval_scope() { llama_dart_tts_active_eval = previous; }
  llama_dart_tts_eval_scope(const llama_dart_tts_eval_scope &) = delete;
  llama_dart_tts_eval_scope &
  operator=(const llama_dart_tts_eval_scope &) = delete;
};

static llama_dart_tts_status llama_dart_tts_mark_cancelled(
    llama_dart_tts *tts) {
  tts->state = LLAMA_DART_TTS_STATE_CANCELLED;
  tts->error = "TTS task cancelled";
  llama_dart_tts_release_task_resources(tts);
  return LLAMA_DART_TTS_STATUS_CANCELLED;
}

#if defined(LLAMADART_TESTING)
static thread_local const llama_dart_tts_test_projector *tts_test_projector =
    nullptr;

extern "C" mtmd_context *llama_dart_test_tts_set_projector(
    llama_dart_tts_test_projector *projector) {
  tts_test_projector = projector;
  return reinterpret_cast<mtmd_context *>(projector);
}

static bool llama_dart_tts_is_test_projector(const mtmd_context *mtmd) {
  return tts_test_projector != nullptr &&
         static_cast<const void *>(tts_test_projector) == mtmd;
}
#endif

static mtmd_gen_audio_info
llama_dart_tts_audio_info(const mtmd_context *mtmd) {
#if defined(LLAMADART_TESTING)
  if (llama_dart_tts_is_test_projector(mtmd)) {
    mtmd_gen_audio_info info{};
    info.type = tts_test_projector->type;
    info.sample_rate = 24000;
    return info;
  }
#endif
  return mtmd_gen_audio_get_info(mtmd);
}

static llama_dart_tts_model_traits
llama_dart_tts_traits(const mtmd_context *mtmd,
                      llama_dart_tts_model_type type) {
  llama_dart_tts_model_traits traits;
#if defined(LLAMADART_TESTING)
  if (llama_dart_tts_is_test_projector(mtmd)) {
    traits.multilingual = tts_test_projector->multilingual;
    traits.predefined_voices = tts_test_projector->predefined_voices;
    traits.speaker_encoder = tts_test_projector->speaker_encoder;
    return traits;
  }
#endif
  traits.speaker_encoder = mtmd_support_audio(mtmd);
#if LLAMADART_MTMD_HAS_GEN_VOICES
  traits.predefined_voices = mtmd_gen_audio_get_info(mtmd).n_voices > 0;
#endif
#if LLAMADART_MTMD_HAS_CHATTERBOX
  // The bundled helper tells Multilingual from Turbo by this table; a size
  // query reads no tensor data.
  traits.multilingual =
      type == LLAMA_DART_TTS_MODEL_TYPE_CHATTERBOX &&
      mtmd_gen_audio_read_tensor(const_cast<mtmd_context *>(mtmd),
                                 "a.gen.t3.text_pos_emb", nullptr, 0) > 0;
#else
  (void)type;
#endif
  return traits;
}

static uint32_t llama_dart_tts_capabilities(
    const mtmd_context *mtmd, llama_dart_tts_model_type type) {
  return llama_dart_tts_model_capabilities(type,
                                           llama_dart_tts_traits(mtmd, type));
}

static bool llama_dart_tts_has_template(const llama_context *llama) {
  return llama_model_chat_template(llama_get_model(llama), "tts") != nullptr;
}

static uint32_t llama_dart_tts_context_capabilities(
    const llama_context *llama, llama_dart_tts_model_type model_type,
    const llama_dart_tts_model_traits &traits) {
  uint32_t capabilities = llama_dart_tts_model_capabilities(model_type, traits);
  if (model_type == LLAMA_DART_TTS_MODEL_TYPE_KOKORO &&
      !llama_dart_tts_has_template(llama)) {
    capabilities &= ~LLAMA_DART_TTS_CAPABILITY_LANGUAGE;
  }
  return capabilities;
}

static bool llama_dart_tts_supports_context(
    const llama_context *llama, llama_dart_tts_model_type model_type,
    const llama_dart_tts_model_traits &traits) {
  const llama_dart_tts_context_requirements context{
      llama_dart_tts_template_policy(model_type) ==
              llama_dart_tts_template::required &&
          llama_dart_tts_has_template(llama),
      traits.multilingual ? llama_n_seq_max(llama) : 0u,
  };
  return llama_dart_tts_context_supported(model_type, traits, context);
}

static int32_t llama_dart_tts_voice_count(const mtmd_context *mtmd,
                                          llama_dart_tts_model_type type,
                                          uint32_t capabilities) {
  if ((capabilities & LLAMA_DART_TTS_CAPABILITY_VOICE) == 0) {
    return 0;
  }
#if LLAMADART_MTMD_HAS_GEN_VOICES
  (void)type;
  return std::max<int32_t>(0, llama_dart_tts_audio_info(mtmd).n_voices);
#else
  (void)mtmd;
  return type == LLAMA_DART_TTS_MODEL_TYPE_LFM3_AUDIO ? 2 : 0;
#endif
}

static const char *llama_dart_tts_voice_name_at(const mtmd_context *mtmd,
                                                llama_dart_tts_model_type type,
                                                int32_t index) {
#if LLAMADART_MTMD_HAS_GEN_VOICES
  (void)type;
  return mtmd_gen_audio_voice_name(mtmd, index);
#else
  (void)mtmd;
  return type == LLAMA_DART_TTS_MODEL_TYPE_LFM3_AUDIO
             ? llama_dart_tts_lfm3_voice_name(index)
             : nullptr;
#endif
}

// The listed name that voice selects, or nullptr for an unknown voice.
static const char *llama_dart_tts_find_voice(const llama_dart_tts *tts,
                                             const char *voice) {
  const int32_t count = llama_dart_tts_voice_count(
      tts->mtmd, tts->model_type, tts->capabilities);
  for (int32_t i = 0; i < count; ++i) {
    const char *name = llama_dart_tts_voice_name_at(tts->mtmd,
                                                    tts->model_type, i);
    if (llama_dart_tts_voice_name_equal(name, voice)) {
      return name;
    }
  }
  return nullptr;
}

static llama_sampler *
llama_dart_tts_sampler_init(const llama_vocab *vocab,
                            const llama_dart_tts_request &request,
                            uint32_t seed) {
  int32_t n_suppress = 0;
  const llama_token *suppress =
      llama_vocab_get_suppress_tokens(vocab, &n_suppress);
  return llama_dart_tts_sampler_chain_init(
      request, seed, llama_vocab_n_tokens(vocab), suppress, n_suppress);
}

static bool llama_dart_tts_prime_code_predictor(llama_dart_tts *tts,
                                                uint32_t seed) {
#if LLAMADART_MTMD_HAS_GEN_STATE
  // A forced flag on headers without mtmd_gen_state_init must fail to compile
  // instead of silently dropping the code-predictor priming below.
  static_assert(sizeof(decltype(&mtmd_gen_state_init)) != 0,
                "LLAMADART_MTMD_HAS_GEN_STATE requires mtmd_gen_state_init");
  // mtmd_helper_gen_audio_set_input seeds a fresh generation state from
  // input.seed, so no projector RNG survives between syntheses.
  (void)tts;
  (void)seed;
  return true;
#else
  std::vector<float> state(
      static_cast<size_t>(llama_model_n_embd(llama_get_model(tts->llama))));
  mtmd_gen_inp input = mtmd_gen_inp_default(tts->mtmd);
  input.type = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
  input.code0 = 0;
  input.embd = state.data();
  input.seed = llama_dart_tts_priming_seed(seed);
  mtmd_gen_out output{};
  return mtmd_gen_audio_process(tts->mtmd, &input, &output) == 0;
#endif
}

static int32_t llama_dart_tts_step_gen(
    int32_t (*step_gen)(mtmd_helper_gen_audio *, llama_token, const float *,
                        const float **),
    mtmd_helper_gen_audio *generator, llama_token sampled, const float *state,
    const float **next_state, bool *stop) {
  *stop = false;
  return step_gen(generator, sampled, state, next_state);
}

static int32_t llama_dart_tts_step_gen(
    int32_t (*step_gen)(mtmd_helper_gen_audio *, llama_token, const float *,
                        const float **, bool *),
    mtmd_helper_gen_audio *generator, llama_token sampled, const float *state,
    const float **next_state, bool *stop) {
  return step_gen(generator, sampled, state, next_state, stop);
}

// Appends what the generator decoded since the last call to tts->pcm. Upstream
// reuses its buffer on the next step, so the delta is copied here.
static bool llama_dart_tts_collect_stream_pcm(llama_dart_tts *tts,
                                              int32_t *out_sample_rate) {
  int32_t sample_rate = 0;
  const char *data = nullptr;
  size_t data_len = 0;
  int64_t sample_count = 0;
  if (mtmd_helper_gen_audio_get_output(tts->generator, &sample_rate, &data,
                                       &data_len, &sample_count) != 0 ||
      !llama_dart_tts_append_stream_pcm(&tts->pcm, sample_rate, data, data_len,
                                        sample_count)) {
    return false;
  }
  tts->sample_count = static_cast<int64_t>(tts->pcm.size());
  *out_sample_rate = sample_rate;
  return true;
}

#if defined(LLAMADART_TESTING)
namespace {
using llama_dart_tts_flush_override_fn = int32_t (*)(mtmd_helper_gen_audio *,
                                                     void *);
llama_dart_tts_flush_override_fn g_test_tts_flush_override = nullptr;
void *g_test_tts_flush_user_data = nullptr;

std::atomic<int32_t> g_test_tts_read_latch_kind{0};
std::atomic<bool> g_test_tts_read_latch_entered{false};
std::atomic<bool> g_test_tts_read_latch_released{false};

void llama_dart_test_tts_wait_read_latch(int32_t kind) {
  if (g_test_tts_read_latch_kind.load() != kind) {
    return;
  }
  g_test_tts_read_latch_entered.store(true);
  while (!g_test_tts_read_latch_released.load() &&
         g_test_tts_read_latch_kind.load() != 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}
} // namespace
#endif

static llama_dart_tts_status llama_dart_tts_finish_streamed_output(
    llama_dart_tts *tts) {
  const int32_t flush_status =
#if defined(LLAMADART_TESTING)
      g_test_tts_flush_override != nullptr
          ? g_test_tts_flush_override(tts->generator,
                                      g_test_tts_flush_user_data)
          :
#endif
          mtmd_helper_gen_audio_flush(tts->generator);
  if (llama_dart_tts_cancelled(tts)) {
    return llama_dart_tts_mark_cancelled(tts);
  }
  if (flush_status != 0) {
    return llama_dart_tts_fail(tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
                               "audio flush failed");
  }
  int32_t sample_rate = 0;
  if (!llama_dart_tts_collect_stream_pcm(tts, &sample_rate) ||
      tts->pcm.empty()) {
    return llama_dart_tts_fail(tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
                               "audio output metadata is invalid");
  }
  tts->sample_rate = sample_rate;
  tts->state = LLAMA_DART_TTS_STATE_COMPLETED;
  llama_dart_tts_release_task_resources(tts);
  return LLAMA_DART_TTS_STATUS_OK;
}

static bool llama_dart_tts_uses_stream_decoder(const llama_dart_tts *tts) {
  // VoxCPM2's AudioVAE numerics depend on window size. Use its two-frame
  // decoder for both APIs while keeping plain PCM unreadable until completion.
  return tts->stream || tts->model_type == LLAMA_DART_TTS_MODEL_TYPE_VOXCPM2;
}

static llama_dart_tts_status llama_dart_tts_finish_output(
    llama_dart_tts *tts) {
  if (llama_dart_tts_uses_stream_decoder(tts)) {
    return llama_dart_tts_finish_streamed_output(tts);
  }
  int32_t sample_rate = 0;
  const char *data = nullptr;
  size_t data_len = 0;
  int64_t sample_count = 0;
  const int32_t output_status = mtmd_helper_gen_audio_get_output(
      tts->generator, &sample_rate, &data, &data_len, &sample_count);
  if (llama_dart_tts_cancelled(tts)) {
    return llama_dart_tts_mark_cancelled(tts);
  }
  if (output_status != 0) {
    return llama_dart_tts_fail(tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
                               "audio output conversion failed");
  }
  const bool sample_count_overflows =
      sample_count > 0 &&
      static_cast<uint64_t>(sample_count) >
          std::numeric_limits<size_t>::max() / sizeof(float);
  if (sample_rate <= 0 || sample_count <= 0 || sample_count_overflows ||
      data_len != static_cast<size_t>(sample_count) * sizeof(float) ||
      (data_len > 0 && data == nullptr)) {
    return llama_dart_tts_fail(tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
                               "audio output metadata is invalid");
  }
  const float *samples = reinterpret_cast<const float *>(data);
  tts->pcm.clear();
  if (sample_count > 0) {
    tts->pcm.assign(samples, samples + sample_count);
  }
  tts->sample_rate = sample_rate;
  tts->sample_count = sample_count;
  tts->state = LLAMA_DART_TTS_STATE_COMPLETED;
  llama_dart_tts_release_task_resources(tts);
  return LLAMA_DART_TTS_STATUS_OK;
}

static void llama_dart_tts_write_progress(const llama_dart_tts *tts,
                                          llama_dart_tts_progress *out) {
  if (out == nullptr) {
    return;
  }
  out->struct_size = sizeof(*out);
  out->state = tts->state;
  out->prompt_tokens_remaining = tts->prompt_tokens_remaining;
  out->frames_generated = tts->frames_generated;
  out->truncated = tts->truncated;
}

#if defined(__APPLE__) && (TARGET_OS_IOS || TARGET_OS_TV || TARGET_OS_VISION)
__attribute__((constructor)) static void
llama_dart_configure_apple_mobile_environment() {
  // iOS-family devices can fail Metal runtime compilation when residency sets
  // increase memory pressure. Keep Metal enabled but disable that optimization.
  setenv("GGML_METAL_NO_RESIDENCY", "1", 0);
}
#endif

namespace {

// These path diagnostics are synchronous. Scope the filter to the calling
// thread so simultaneous calls never change one another's log output.
class llama_dart_log_path {
public:
  explicit llama_dart_log_path(const char *path, bool model = false)
      : path_(path == nullptr ? "" : path),
        basename_(path_.find_last_of("/\\") + 1), previous_(active_) {
    if (basename_ == 0 && path_.size() >= 2 && path_[1] == ':' &&
        ((path_[0] >= 'A' && path_[0] <= 'Z') ||
         (path_[0] >= 'a' && path_[0] <= 'z'))) {
      basename_ = 2;
    }
    // llama_split_path keeps the rest of the path and changes the shard number.
    constexpr std::string_view first_shard = "-00001-of-00000.gguf";
    if (model && path_.size() > first_shard.size()) {
      const auto suffix = path_.substr(path_.size() - first_shard.size());
      if (suffix.substr(0, 10) == "-00001-of-" &&
          suffix.substr(15) == ".gguf" && digits(suffix.substr(10, 5))) {
        split_index_ = path_.size() - first_shard.size() + 1;
      }
    }
    active_ = this;
  }

  ~llama_dart_log_path() { active_ = previous_; }
  llama_dart_log_path(const llama_dart_log_path &) = delete;
  llama_dart_log_path &operator=(const llama_dart_log_path &) = delete;

  static void write(const char *text) {
    std::string filtered;
    for (auto *scope = active_; scope != nullptr; scope = scope->previous_) {
      scope->filter(text, filtered);
    }
    fputs(filtered.empty() ? text : filtered.c_str(), stderr);
  }

private:
  static bool digits(std::string_view value) {
    return std::all_of(value.begin(), value.end(),
                       [](char ch) { return ch >= '0' && ch <= '9'; });
  }

  void filter(const char *text, std::string &filtered) const {
    if (basename_ == 0) {
      return;
    }
    std::string_view message = filtered.empty() ? text : filtered.c_str();
    const auto prefix = path_.substr(0, split_index_);
    const std::string_view replacement =
        basename_ == path_.size() ? "<path>" : "";
    for (auto pos = message.find(prefix); pos != message.npos;
         pos = message.find(prefix, pos)) {
      if (split_index_ != path_.npos) {
        const auto item = message.substr(pos, path_.size());
        if (item.size() != path_.size() ||
            !digits(item.substr(split_index_, 5)) ||
            item.substr(split_index_ + 5) != path_.substr(split_index_ + 5)) {
          ++pos;
          continue;
        }
      }
      if (filtered.empty()) {
        filtered.assign(message);
      }
      filtered.replace(pos, basename_, replacement);
      message = filtered;
      pos += replacement.size() + path_.size() - basename_;
    }
  }

  std::string_view path_;
  size_t basename_;
  size_t split_index_ = std::string_view::npos;
  const llama_dart_log_path *previous_;
  static inline thread_local const llama_dart_log_path *active_ = nullptr;
};

} // namespace

static void llama_dart_native_log_callback(ggml_log_level level,
                                           const char *text, void *user_data) {
  (void)user_data;
  // llama.cpp catches and only logs a loss while it loads a model or creates a
  // context.
  if (level == GGML_LOG_LEVEL_ERROR) {
    llama_dart_note_gpu_device_lost(text);
  }
  const int configured_level = g_dart_log_level.load(std::memory_order_relaxed);
  // Explicitly suppress all native logs for `none`.
  if (configured_level <= 0) {
    return;
  }

  // ggml levels: NONE=0, DEBUG=1, INFO=2, WARN=3, ERROR=4, CONT=5.
  // CONT lines are continuations of the previous log message; they should
  // follow the previous message severity, not be treated as level 5.
  int effective_level;
  if (level == GGML_LOG_LEVEL_CONT) {
    effective_level = g_last_non_cont_level.load(std::memory_order_relaxed);
  } else {
    effective_level = static_cast<int>(level);
    g_last_non_cont_level.store(effective_level, std::memory_order_relaxed);
  }

  if (effective_level == GGML_LOG_LEVEL_NONE) {
    return;
  }

  if (effective_level >= configured_level) {
    try {
      llama_dart_log_path::write(text);
    } catch (const std::bad_alloc &) {
      fputs("<native log redacted>\n", stderr);
    }
    fflush(stderr);
  }
}

static uint16_t llama_dart_uint16_or_default(int32_t value,
                                             uint16_t default_value) {
  if (value <= 0) {
    return default_value;
  }
  if (value > std::numeric_limits<uint16_t>::max()) {
    return std::numeric_limits<uint16_t>::max();
  }
  return static_cast<uint16_t>(value);
}

static llama_batch llama_dart_cap_batch_outputs(llama_batch batch,
                                                std::vector<int8_t> &mask) {
  mask.clear();

  if (batch.n_tokens <= 0 || batch.logits == nullptr) {
    return batch;
  }

  int32_t output_count = 0;
  int32_t last_output = -1;
  for (int32_t i = 0; i < batch.n_tokens; ++i) {
    if (batch.logits[i] != 0) {
      ++output_count;
      last_output = i;
    }
  }

  if (output_count <= 1) {
    return batch;
  }

  mask.assign(static_cast<size_t>(batch.n_tokens), 0);
  mask[static_cast<size_t>(last_output)] = 1;
  batch.logits = mask.data();
  return batch;
}

static uint32_t llama_dart_type_mask_from_types(
    const std::vector<common_speculative_type> &types) {
  uint32_t result = 0;
  for (const auto type : types) {
    result |= (1u << static_cast<uint32_t>(type));
  }
  return result;
}

static std::vector<std::string>
llama_dart_split_speculative_type_names(const char *type_names) {
  std::vector<std::string> result;
  if (type_names == nullptr) {
    return result;
  }

  std::string value(type_names);
  size_t start = 0;
  while (start <= value.size()) {
    const size_t end = value.find(',', start);
    auto item = value.substr(
        start, end == std::string::npos ? std::string::npos : end - start);
    const auto first = item.find_first_not_of(" \t\r\n");
    if (first != std::string::npos) {
      const auto last = item.find_last_not_of(" \t\r\n");
      result.push_back(item.substr(first, last - first + 1));
    }
    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }
  return result;
}

static std::vector<uint32_t> llama_dart_speculative_target_output_layer_ids(
    const llama_model *target_model, const llama_model *draft_model) {
  std::vector<uint32_t> result;
  if (target_model == nullptr || draft_model == nullptr) {
    return result;
  }

  const int32_t n_layer_tgt = llama_model_n_layer(target_model);
  const int32_t *target_layer_ids =
      llama_model_target_layer_ids(draft_model);
  const uint32_t target_layer_ids_n =
      llama_model_target_layer_ids_n(draft_model);
  result.reserve(target_layer_ids_n);
  for (uint32_t i = 0; i < target_layer_ids_n; ++i) {
    const int32_t layer_id = target_layer_ids[i];
    if (layer_id >= 0 && layer_id < n_layer_tgt) {
      result.push_back(static_cast<uint32_t>(layer_id));
    }
  }
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

static void llama_dart_reset_speculative_target_outputs(
    llama_context *target_context,
    const std::vector<uint32_t> &target_output_layer_ids) {
  if (target_context == nullptr) {
    return;
  }
  if (!target_output_layer_ids.empty()) {
    // Otherwise each layer below reallocates the device rows of the others,
    // which a lost device cannot do.
    llama_set_embeddings_layer_inp_dev(target_context, false);
  }
  for (const uint32_t layer_id : target_output_layer_ids) {
    llama_set_embeddings_layer_inp(target_context, layer_id, false);
  }
  llama_set_embeddings(target_context, false);
  llama_set_embeddings_nextn(target_context, false, false);
}

static std::vector<common_speculative_type>
llama_dart_speculative_types_from_mask(uint32_t type_mask) {
  std::vector<common_speculative_type> result;
  if (type_mask == 0 ||
      llama_dart_type_mask_has(type_mask, COMMON_SPECULATIVE_TYPE_NONE)) {
    result.push_back(COMMON_SPECULATIVE_TYPE_NONE);
    return result;
  }

  for (int i = 1; i < static_cast<int>(COMMON_SPECULATIVE_TYPE_COUNT); ++i) {
    auto type = static_cast<common_speculative_type>(i);
    if (llama_dart_type_mask_has(type_mask, type)) {
      result.push_back(type);
    }
  }
  return result.empty()
      ? std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_NONE}
      : result;
}

static std::vector<common_speculative_type>
llama_dart_speculative_types_from_params(
    const llama_dart_speculative_params &params) {
  const auto names = llama_dart_split_speculative_type_names(params.type_names);
  if (!names.empty()) {
    return common_speculative_types_from_names(names);
  }
  return llama_dart_speculative_types_from_mask(params.type_mask);
}

static void llama_dart_apply_ngram_map_params(
    common_params_speculative_ngram_map &dst,
    const llama_dart_speculative_params &src) {
  dst.size_n = llama_dart_uint16_or_default(src.ngram_size_n, dst.size_n);
  dst.size_m = llama_dart_uint16_or_default(src.ngram_size_m, dst.size_m);
  dst.min_hits = llama_dart_uint16_or_default(src.ngram_min_hits, dst.min_hits);
}

static common_params_speculative llama_dart_build_speculative_params(
    const llama_dart_speculative_params &src, llama_context *ctx_tgt,
    llama_context *ctx_dft) {
  common_params_speculative params;
  params.types = llama_dart_speculative_types_from_params(src);

  if (src.draft_token_max > 0) {
    params.draft.n_max = src.draft_token_max;
  }
  if (src.draft_token_min >= 0) {
    params.draft.n_min = src.draft_token_min;
  }
  if (src.draft_min_probability >= 0.0f) {
    params.draft.p_min = std::min(src.draft_min_probability, 1.0f);
  }
  if (src.draft_split_probability >= 0.0f) {
    params.draft.p_split = std::min(src.draft_split_probability, 1.0f);
  }
  params.draft.backend_sampling = src.backend_sampling;
  params.draft.ctx_tgt = ctx_tgt;
  params.draft.ctx_dft = ctx_dft;

  llama_dart_apply_ngram_map_params(params.ngram_simple, src);
  llama_dart_apply_ngram_map_params(params.ngram_map_k, src);
  llama_dart_apply_ngram_map_params(params.ngram_map_k4v, src);

  if (src.ngram_match > 0) {
    params.ngram_mod.n_match = src.ngram_match;
  }
  if (src.ngram_token_min >= 0) {
    params.ngram_mod.n_min = src.ngram_token_min;
  }
  if (src.ngram_token_max > 0) {
    params.ngram_mod.n_max = src.ngram_token_max;
  }
  if (src.ngram_cache_static_path != nullptr) {
    params.ngram_cache.lookup_cache_static = src.ngram_cache_static_path;
  }
  if (src.ngram_cache_dynamic_path != nullptr) {
    params.ngram_cache.lookup_cache_dynamic = src.ngram_cache_dynamic_path;
  }

  return params;
}

using llama_dart_budget_sampler_ptr =
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

#if LLAMADART_HAS_REASONING_BUDGET_MULTI
struct llama_dart_reasoning_budget_config {
  const llama_vocab *vocab;
  std::vector<llama_tokens> starts;
  std::vector<llama_tokens> ends;
  llama_tokens forced;
  int32_t budget_tokens;
  int32_t replay_end_index;

  llama_sampler *make_natural(common_reasoning_budget_state initial_state) const {
    return common_reasoning_budget_init(vocab, starts, ends, forced,
                                        budget_tokens, initial_state);
  }
};
#endif

struct llama_dart_reasoning_budget {
  llama_dart_budget_sampler_ptr budget;
  llama_sampler *grammar = nullptr;
  bool pause_grammar_while_reasoning = false;
#if LLAMADART_HAS_REASONING_BUDGET_MULTI
  std::shared_ptr<const llama_dart_reasoning_budget_config> multi = nullptr;
  bool forcing_only = false;
#endif
};

#if LLAMADART_HAS_REASONING_BUDGET_MULTI
static void llama_dart_reasoning_budget_replace_child(
    llama_dart_reasoning_budget &context, llama_sampler *child, bool forcing_only) {
  if (child == nullptr) {
    throw std::runtime_error("failed to initialize reasoning-budget sampler");
  }
  context.budget.reset(child);
  context.forcing_only = forcing_only;
}

static void llama_dart_reasoning_budget_sync_forcing(
    llama_dart_reasoning_budget &context) {
  const auto state = common_reasoning_budget_get_state(context.budget.get());
  if (!context.forcing_only && state == REASONING_BUDGET_FORCING) {
    const auto &config = *context.multi;
    // Upstream checks end matches in FORCING. With no delimiters, the forced
    // cursor runs to the end even if the payload contains a complete marker.
    llama_dart_reasoning_budget_replace_child(
        context, common_reasoning_budget_init(config.vocab, {}, {}, config.forced,
                                              0, REASONING_BUDGET_FORCING),
        true);
  } else if (context.forcing_only && state == REASONING_BUDGET_DONE) {
    llama_dart_reasoning_budget_replace_child(
        context, context.multi->make_natural(REASONING_BUDGET_DONE), false);
  }
}
#endif

static bool llama_dart_reasoning_budget_should_apply_grammar(
    const llama_dart_reasoning_budget *sampler) {
  if (sampler == nullptr || sampler->grammar == nullptr) {
    return false;
  }
  if (!sampler->pause_grammar_while_reasoning) {
    return true;
  }

  const auto state = common_reasoning_budget_get_state(sampler->budget.get());
  return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
}

static bool llama_dart_reasoning_budget_matches(
    const llama_token *tokens, int32_t token_count, int32_t start,
    const std::vector<llama_token> &sequence) {
  if (tokens == nullptr || sequence.empty() || start < 0 ||
      start > token_count ||
      sequence.size() > static_cast<size_t>(token_count - start)) {
    return false;
  }

  for (size_t index = 0; index < sequence.size(); ++index) {
    if (tokens[start + static_cast<int32_t>(index)] != sequence[index]) {
      return false;
    }
  }
  return true;
}

static common_reasoning_budget_state
llama_dart_reasoning_budget_initial_state(
    const std::vector<llama_token> &start_tokens,
    const std::vector<llama_tokens> &end_sequences,
    const llama_token *prompt_tokens, int32_t prompt_token_count) {
  auto state = REASONING_BUDGET_IDLE;
  for (int32_t index = 0; index < prompt_token_count;) {
    if (llama_dart_reasoning_budget_matches(
            prompt_tokens, prompt_token_count, index, start_tokens)) {
      state = REASONING_BUDGET_COUNTING;
      index += static_cast<int32_t>(start_tokens.size());
      continue;
    }
    const auto end = std::find_if(
        end_sequences.begin(), end_sequences.end(), [&](const auto &sequence) {
          return llama_dart_reasoning_budget_matches(
              prompt_tokens, prompt_token_count, index, sequence);
        });
    if (end != end_sequences.end()) {
      state = REASONING_BUDGET_IDLE;
      index += static_cast<int32_t>(end->size());
      continue;
    }
    ++index;
  }
  return state;
}

template <typename ReasoningBudgetInit>
static llama_sampler *llama_dart_reasoning_budget_init_compat(
    ReasoningBudgetInit init, const llama_vocab *vocab,
    const llama_tokens &start_tokens, const llama_tokens &end_tokens,
    const llama_tokens &forced_tokens, int32_t budget_tokens,
    common_reasoning_budget_state initial_state) {
  using llama_token_sequences = std::vector<llama_tokens>;
  if constexpr (std::is_invocable_r_v<
                    llama_sampler *, ReasoningBudgetInit, const llama_vocab *,
                    const llama_token_sequences &,
                    const llama_token_sequences &, const llama_tokens &,
                    int32_t, common_reasoning_budget_state>) {
    return init(vocab, llama_token_sequences{start_tokens},
                llama_token_sequences{end_tokens}, forced_tokens, budget_tokens,
                initial_state);
  } else {
    return init(vocab, start_tokens, end_tokens, forced_tokens, budget_tokens,
                initial_state);
  }
}

static const char *
llama_dart_reasoning_budget_name(const struct llama_sampler * /*sampler*/) {
  return "llamadart-reasoning-budget";
}

static void llama_dart_reasoning_budget_accept(struct llama_sampler *sampler,
                                               llama_token token) {
  auto *context = static_cast<llama_dart_reasoning_budget *>(sampler->ctx);
  const bool accept_grammar =
      llama_dart_reasoning_budget_should_apply_grammar(context);

#if LLAMADART_HAS_REASONING_BUDGET_MULTI
  const auto previous_state = common_reasoning_budget_get_state(context->budget.get());
#endif
  llama_sampler_accept(context->budget.get(), token);
#if LLAMADART_HAS_REASONING_BUDGET_MULTI
  if (context->multi != nullptr) {
    llama_dart_reasoning_budget_sync_forcing(*context);
    const int32_t replay = context->multi->replay_end_index;
    if (replay >= 0 && !accept_grammar && context->grammar != nullptr &&
        (previous_state == REASONING_BUDGET_COUNTING ||
         previous_state == REASONING_BUDGET_WAITING_UTF8) &&
        common_reasoning_budget_get_state(context->budget.get()) ==
            REASONING_BUDGET_DONE) {
      const auto *matched = common_reasoning_budget_get_end_match(context->budget.get());
      if (matched != nullptr && *matched == context->multi->ends[replay]) {
        for (llama_token opener_token : *matched) {
          llama_sampler_accept(context->grammar, opener_token);
        }
      }
    }
  }
#endif
  if (accept_grammar) {
    llama_sampler_accept(context->grammar, token);
  }
}

static void llama_dart_reasoning_budget_apply(
    struct llama_sampler *sampler, llama_token_data_array *candidates) {
  auto *context = static_cast<llama_dart_reasoning_budget *>(sampler->ctx);
  llama_sampler_apply(context->budget.get(), candidates);
  if (llama_dart_reasoning_budget_should_apply_grammar(context)) {
    llama_sampler_apply(context->grammar, candidates);
  }
}

static void llama_dart_reasoning_budget_reset(struct llama_sampler *sampler) {
  auto *context = static_cast<llama_dart_reasoning_budget *>(sampler->ctx);
#if LLAMADART_HAS_REASONING_BUDGET_MULTI
  if (context->multi != nullptr) {
    llama_dart_reasoning_budget_replace_child(
        *context, context->multi->make_natural(REASONING_BUDGET_IDLE), false);
  } else
#endif
  {
    llama_sampler_reset(context->budget.get());
  }
  if (context->grammar != nullptr) {
    llama_sampler_reset(context->grammar);
  }
}

static struct llama_sampler *
llama_dart_reasoning_budget_clone(const struct llama_sampler *sampler);

static void llama_dart_reasoning_budget_free(struct llama_sampler *sampler) {
  auto *context = static_cast<llama_dart_reasoning_budget *>(sampler->ctx);
  if (context == nullptr) {
    return;
  }

  context->budget.reset();
  llama_sampler_free(context->grammar);
  delete context;
}

static struct llama_sampler_i llama_dart_reasoning_budget_interface = {
    /* .name              = */ llama_dart_reasoning_budget_name,
    /* .accept            = */ llama_dart_reasoning_budget_accept,
    /* .apply             = */ llama_dart_reasoning_budget_apply,
    /* .reset             = */ llama_dart_reasoning_budget_reset,
    /* .clone             = */ llama_dart_reasoning_budget_clone,
    /* .free              = */ llama_dart_reasoning_budget_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

#if defined(LLAMADART_TESTING)
static void (*g_test_reasoning_budget_init_hook)() = nullptr;

extern "C" void llama_dart_test_set_reasoning_budget_init_hook(void (*hook)()) {
  g_test_reasoning_budget_init_hook = hook;
}
#endif

static llama_sampler *llama_dart_reasoning_budget_wrap(
    std::unique_ptr<llama_dart_reasoning_budget> context) {
  auto *result =
      llama_sampler_init(&llama_dart_reasoning_budget_interface, context.get());
  if (result != nullptr) {
    context.release();
#if defined(LLAMADART_TESTING)
    // The wait test must reach this checkpoint after all vocabulary reads.
    if (g_test_reasoning_budget_init_hook != nullptr) {
      g_test_reasoning_budget_init_hook();
    }
#endif
  }
  return result;
}

static struct llama_sampler *
llama_dart_reasoning_budget_clone(const struct llama_sampler *sampler) {
  const auto *context =
      static_cast<const llama_dart_reasoning_budget *>(sampler->ctx);
  if (context == nullptr || context->budget == nullptr) {
    return nullptr;
  }

  llama_dart_budget_sampler_ptr budget(
      llama_sampler_clone(context->budget.get()), llama_sampler_free);
  llama_dart_budget_sampler_ptr grammar(
      llama_sampler_clone(context->grammar), llama_sampler_free);
  if (budget == nullptr || (context->grammar != nullptr && grammar == nullptr)) {
    return nullptr;
  }

  auto clone = std::unique_ptr<llama_dart_reasoning_budget>(
      new llama_dart_reasoning_budget{
          std::move(budget), grammar.get(), context->pause_grammar_while_reasoning});
#if LLAMADART_HAS_REASONING_BUDGET_MULTI
  clone->multi = context->multi;
  clone->forcing_only = context->forcing_only;
#endif
  auto *result = llama_dart_reasoning_budget_wrap(std::move(clone));
  if (result != nullptr) {
    grammar.release();
  }
  return result;
}

// Tokens are never-reused integer identities, not addresses of owner storage.
// Late duplicate finalizers therefore cannot touch a recycled control record.
struct llama_dart_owner_state {
  uintptr_t token = 0;
  bool active = false;
  std::atomic<bool> closing{false};
  bool draining = false;
  bool closed = false;
  int32_t creating = 0;
  int32_t freeing = 0;
};

static thread_local std::shared_ptr<llama_dart_owner_state>
    llama_dart_creating_owner;

// Callbacks can enter another owner and then request an ancestor's closure.
// Keep the whole same-thread ancestry without allocating during cleanup.
struct llama_dart_owner_scope {
  uintptr_t token;
  llama_dart_owner_scope *previous;
  bool active = true;
  static thread_local llama_dart_owner_scope *current;

  llama_dart_owner_scope(uintptr_t token = 0) noexcept
      : token(token), previous(current) {
    current = this;
  }
  ~llama_dart_owner_scope() { reset(); }
  void reset() noexcept {
    if (!active) return;
    current = previous;
    active = false;
  }
  static bool contains(uintptr_t token = 0) noexcept {
    for (auto *scope = current; scope; scope = scope->previous) {
      if (scope->token != 0 && (token == 0 || scope->token == token)) return true;
    }
    return false;
  }
  llama_dart_owner_scope(const llama_dart_owner_scope &) = delete;
  llama_dart_owner_scope &operator=(const llama_dart_owner_scope &) = delete;
};
thread_local llama_dart_owner_scope *llama_dart_owner_scope::current = nullptr;
static void llama_dart_owner_release_impl(void *token, bool pending_only);

struct llama_dart_exit_entry {
  void (*free_fn)(void *) = nullptr;
  int32_t stage = 0;
  uint64_t order = 0;
  uintptr_t owner = 0;
  // Objects the entry uses without owning them. Teardown frees the entry only
  // while they are tracked: a caller that creates them with upstream functions
  // may be using them in calls teardown cannot see.
  void *uses[2] = {nullptr, nullptr};
#if defined(LLAMA_DART_EXIT_ON_LINUX)
  bool cpu_only = false;
  // One budget per llama_dart_exit_device_use.
  std::array<uint8_t, 3> first_uses_left{16, 16, 16};
#endif
};

// A thread that just left a call in flight usually still makes short calls on
// the same objects, such as sampling after a decode, before its next call in
// flight blocks it. Teardown gives it this long to get there.
static const std::chrono::milliseconds llama_dart_exit_settle_time{250};

struct llama_dart_session_state {
  uint64_t identity;
  llama_dart_internal::session_kind kind;
  bool callback_claimed = false;
  bool destroy_started = false;
};

struct llama_dart_exit_registry {
  std::mutex mutex;
  std::condition_variable idle;
  std::unordered_map<void *, llama_dart_exit_entry> objects;
  std::unordered_map<uintptr_t, std::shared_ptr<llama_dart_owner_state>> owners;
  std::unordered_map<void *, llama_dart_session_state> sessions;
  std::unordered_map<void *, std::shared_ptr<llama_dart_threadpool_set>>
      threadpools;
  uint64_t next_session = 1;
  uintptr_t next_owner = 1;
  std::chrono::steady_clock::time_point last_call_end{};
  uint64_t next_order = 0;
  int32_t calls = 0;
  int32_t creating_calls = 0;
  // Frees in flight. The object of one is no longer in objects, and exit must
  // not go on to destroy the statics that the free still uses.
  int32_t freeing_calls = 0;
  int32_t wait_ms = 5000;
  std::atomic<bool> armed{false};
  std::atomic<bool> torn_down{false};
#if defined(LLAMA_DART_EXIT_ON_LINUX)
  std::atomic<pid_t> exit_pid{0};
  std::atomic<bool> exiting{false};
  int32_t waited_calls = 0;
  std::chrono::steady_clock::time_point last_gpu_call_end{};
  uint64_t loaded_at_registration = 0;
  std::chrono::steady_clock::time_point registered_at{};
  std::chrono::milliseconds register_interval{10000};
#if defined(LLAMADART_TESTING)
  int32_t exit_registrations = 0;
#endif
#endif
};

static llama_dart_exit_registry &llama_dart_exit_state() {
  // Never destroyed: other threads still reach it after static destructors.
  static auto *registry = new llama_dart_exit_registry();
  return *registry;
}

namespace llama_dart_internal {
uint64_t session_born(void *object, session_kind kind) {
  auto &registry = llama_dart_exit_state();
  std::lock_guard<std::mutex> lock(registry.mutex);
  if (registry.next_session == std::numeric_limits<uint64_t>::max())
    throw std::overflow_error("native session identities exhausted");
  const auto identity = registry.next_session++;
  if (!registry.sessions
           .emplace(object, llama_dart_session_state{identity, kind})
           .second)
    throw std::logic_error("native session address already live");
  return identity;
}

void session_died(void *object, uint64_t identity) noexcept {
  auto &registry = llama_dart_exit_state();
  std::lock_guard<std::mutex> lock(registry.mutex);
  const auto found = registry.sessions.find(object);
  if (found != registry.sessions.end() && found->second.identity == identity)
    registry.sessions.erase(found);
}

size_t live_session_count() {
  auto &registry = llama_dart_exit_state();
  std::lock_guard<std::mutex> lock(registry.mutex);
  return registry.sessions.size();
}
} // namespace llama_dart_internal

// Callback authority is thread-local and generation-bound: a custom registered
// callback may delegate to the specialized free, but a concurrent caller may
// not.
struct llama_dart_session_callback {
  void *object;
  uint64_t identity;
  llama_dart_session_callback *previous;
  static thread_local llama_dart_session_callback *current;
  llama_dart_session_callback(void *object, uint64_t identity)
      : object(object), identity(identity), previous(current) {
    current = this;
  }
  ~llama_dart_session_callback() { current = previous; }
};
thread_local llama_dart_session_callback *llama_dart_session_callback::current =
    nullptr;

// Called under the registry lock before removing the tracked cleanup identity.
static uint64_t llama_dart_session_claim(llama_dart_exit_registry &registry,
                                         void *object) {
  const auto found = registry.sessions.find(object);
  if (found == registry.sessions.end())
    return 0;
  found->second.callback_claimed = true;
  return found->second.identity;
}

static bool llama_dart_session_callback_matches(void *object,
                                                uint64_t identity) {
  for (auto *callback = llama_dart_session_callback::current;
       callback != nullptr; callback = callback->previous) {
    if (callback->object == object && callback->identity == identity)
      return true;
  }
  return false;
}

static bool llama_dart_session_destroy(void *object,
                                       llama_dart_internal::session_kind kind) {
  auto &registry = llama_dart_exit_state();
  std::lock_guard<std::mutex> lock(registry.mutex);
  const auto found = registry.sessions.find(object);
  if (found == registry.sessions.end() || found->second.kind != kind ||
      found->second.destroy_started)
    return false;
  auto &session = found->second;
  if (session.callback_claimed) {
    if (!llama_dart_session_callback_matches(object, session.identity))
      return false;
  }
  session.callback_claimed = session.destroy_started = true;
  return true;
}

static thread_local bool llama_dart_exit_teardown_thread = false;

#if defined(LLAMADART_TESTING)
static thread_local void (*llama_dart_test_exit_park_hook)(void *) = nullptr;
static thread_local void *llama_dart_test_exit_park_data = nullptr;
#endif

// Calls in flight on this thread. The registry counts the outermost one.
static thread_local int32_t llama_dart_exit_call_depth = 0;
enum class llama_dart_exit_kind { plain, work, cpu_only };
// What a tracked object runs on the device. A session can run its later
// graphs for the first time after many evaluations of its earlier ones.
enum class llama_dart_exit_device_use { input, generation, output };

#if defined(LLAMA_DART_EXIT_ON_LINUX)
static thread_local int32_t llama_dart_exit_waited_depth = 0;
static thread_local bool llama_dart_exit_gpu_evaluation = false;
static thread_local uint64_t llama_dart_exit_loaded_at_begin = 0;

static void llama_dart_exit_stop_gpu_work(void *registered_pid) {
  if (static_cast<pid_t>(reinterpret_cast<intptr_t>(registered_pid)) != getpid())
    return;
  auto &registry = llama_dart_exit_state();
  std::unique_lock<std::mutex> lock(registry.mutex);
  if (registry.torn_down || registry.exiting.exchange(true)) return;

  const int32_t own_call = llama_dart_exit_waited_depth > 0 ? 1 : 0;
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(registry.wait_ms) +
                        llama_dart_exit_settle_time;
  for (;;) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return;
    if (registry.waited_calls != own_call) {
      registry.idle.wait_until(lock, deadline);
      continue;
    }
    const auto settle_until = registry.last_gpu_call_end + llama_dart_exit_settle_time;
    if (now >= settle_until) return;
    registry.idle.wait_until(lock, std::min(deadline, settle_until));
  }
}

static bool llama_dart_exit_has_gpu() {
  for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
    const auto type = ggml_backend_dev_type(ggml_backend_dev_get(i));
    if (type == GGML_BACKEND_DEVICE_TYPE_GPU ||
        type == GGML_BACKEND_DEVICE_TYPE_IGPU ||
        type == GGML_BACKEND_DEVICE_TYPE_META) return true;
  }
  return false;
}

static uint64_t llama_dart_exit_loaded_count() {
  uint64_t loaded = 0;
  dl_iterate_phdr([](dl_phdr_info *info, size_t size, void *out) {
    if (size >= offsetof(dl_phdr_info, dlpi_adds) + sizeof(info->dlpi_adds))
      *static_cast<uint64_t *>(out) = info->dlpi_adds;
    return 1;
  }, &loaded);
  return loaded;
}

enum class llama_dart_exit_registration { arm, create, work };

static void llama_dart_exit_register_linux(llama_dart_exit_registration when,
                                          bool force = false) noexcept {
  try {
    auto &registry = llama_dart_exit_state();
    const auto pid = getpid();
    const bool arm = when == llama_dart_exit_registration::arm;
    if (registry.exiting || registry.torn_down || (registry.exit_pid == pid) == arm)
      return;
    if (arm && !force && !llama_dart_exit_has_gpu()) return;

    // The loader can run constructors that enter the wrapper.
    using Register = int (*)(void (*)(void *), void *, void *);
    static const auto system_register =
        reinterpret_cast<Register>(dlsym(RTLD_NEXT, "__cxa_atexit"));
    if (!system_register) return;
    const uint64_t loaded = llama_dart_exit_loaded_count();
    // The loader counts a library before running its constructors. Another
    // thread can register in between, so this thread checks its own load too.
    const bool loaded_here =
        when == llama_dart_exit_registration::work &&
        std::exchange(llama_dart_exit_loaded_at_begin, loaded) != loaded;

    std::lock_guard<std::mutex> lock(registry.mutex);
    if (registry.exiting || registry.torn_down || (registry.exit_pid == pid) == arm)
      return;
    const auto now = std::chrono::steady_clock::now();
    if (when == llama_dart_exit_registration::work && !force && !loaded_here &&
        loaded == registry.loaded_at_registration &&
        now - registry.registered_at < registry.register_interval) return;

    if (system_register(llama_dart_exit_stop_gpu_work,
                        reinterpret_cast<void *>(static_cast<intptr_t>(pid)),
                        &llama_dart_dso_handle) == 0) {
      registry.exit_pid = pid;
      registry.loaded_at_registration = loaded;
      registry.registered_at = now;
#if defined(LLAMADART_TESTING)
      ++registry.exit_registrations;
#endif
    }
  } catch (...) {
  }
}

static void llama_dart_exit_begin_waited(llama_dart_exit_registry &registry) {
  if (llama_dart_exit_waited_depth++ == 0) ++registry.waited_calls;
}

// Called with the registry locked.
static bool llama_dart_exit_take_first_use(llama_dart_exit_registry &registry,
                                           void *object,
                                           llama_dart_exit_device_use use) {
  const auto entry = registry.objects.find(object);
  if (entry == registry.objects.end()) return false;
  auto &left = entry->second.first_uses_left[static_cast<size_t>(use)];
  if (left == 0) return false;
  --left;
  return true;
}
#endif

static bool llama_dart_linux_exit_requested() {
#if defined(LLAMA_DART_EXIT_ON_LINUX)
  return llama_dart_exit_state().exiting.load(std::memory_order_relaxed);
#else
  return false;
#endif
}

static bool llama_dart_exit_requested() {
  return llama_dart_exit_state().torn_down.load(std::memory_order_relaxed) ||
         llama_dart_linux_exit_requested();
}


// Called with the registry locked. Returns whether the calling thread may go
// on to use tracked objects. Once teardown has begun, teardown waits for a
// thread that is in a call in flight, and the teardown thread gets false. Any
// other thread may hold objects that teardown frees, so it never returns to
// its caller.
static bool llama_dart_exit_admit(llama_dart_exit_registry &registry,
                                  std::unique_lock<std::mutex> &lock) {
  if (!registry.torn_down) {
    return true;
  }
  if (llama_dart_exit_teardown_thread) {
    return false;
  }
  if (llama_dart_exit_call_depth > 0) {
    return true;
  }
  lock.unlock();
#if defined(LLAMADART_TESTING)
  if (llama_dart_test_exit_park_hook != nullptr) {
    llama_dart_test_exit_park_hook(llama_dart_test_exit_park_data);
  }
#endif
  for (;;) {
    std::this_thread::sleep_for(std::chrono::hours(1));
  }
}


#if defined(__APPLE__)
struct llama_dart_exit_static_destructor {
  void (*destroy)(void *);
  void *object;
};

static void llama_dart_exit_destroy_static(void *argument) {
  const auto destructor =
      *static_cast<llama_dart_exit_static_destructor *>(argument);
  free(argument);
  llama_dart_exit_teardown();
  destructor.destroy(destructor.object);
}

using llama_dart_exit_register_destructor = int (*)(void (*)(void *), void *,
                                                    void *);

static std::atomic<llama_dart_exit_register_destructor>
    llama_dart_exit_system_cxa_atexit{nullptr};

extern "C" {
// The C++ runtime registers the destructor of every static in this image
// through __cxa_atexit, and the linker binds those calls to this definition.
// Tracked objects use such statics, some of which llama.cpp creates on first
// use at any time, so teardown has to run before the first of them is
// destroyed: each destructor is registered behind a call to teardown. A plain
// atexit handler cannot do that, as it only precedes the statics that exist
// when it is registered, and registering it again on every use grows the
// handler list without bound.
__attribute__((visibility("hidden"))) int
__cxa_atexit(void (*destroy)(void *), void *object, void *dso_handle) {
  auto system_cxa_atexit = llama_dart_exit_system_cxa_atexit.load();
  if (system_cxa_atexit == nullptr) {
    system_cxa_atexit = reinterpret_cast<llama_dart_exit_register_destructor>(
        dlsym(RTLD_NEXT, "__cxa_atexit"));
    if (system_cxa_atexit == nullptr) {
      return -1;
    }
    llama_dart_exit_system_cxa_atexit.store(system_cxa_atexit);
  }
  auto *destructor = static_cast<llama_dart_exit_static_destructor *>(
      malloc(sizeof(llama_dart_exit_static_destructor)));
  if (destructor == nullptr) {
    return -1;
  }
  *destructor = {destroy, object};
  const int status = system_cxa_atexit(llama_dart_exit_destroy_static,
                                       destructor, dso_handle);
  if (status != 0) {
    free(destructor);
  }
  return status;
}
}
#endif


// Registers teardown to run at exit once something is tracked, so that it
// does not wait for the first static of this image to be destroyed. atexit
// handlers run in reverse order of registration, so this one runs after the
// destructors of statics created later; __cxa_atexit above covers those.
static void llama_dart_exit_arm([[maybe_unused]] int32_t stage) {
#if defined(__APPLE__)
  if (!llama_dart_exit_state().armed.exchange(true)) {
    atexit(llama_dart_exit_teardown);
  }
#elif defined(LLAMA_DART_EXIT_ON_LINUX)
  llama_dart_exit_register_linux(llama_dart_exit_registration::arm);
  if (stage > LLAMA_DART_EXIT_STAGE_SESSION)
    llama_dart_exit_register_linux(llama_dart_exit_registration::create);
#endif
}



// Takes the pools of a context that leaves the registry; the caller frees
// them after unlocking. An untracked context is freed by its owner, so it
// stops using them first; a replaced entry's context is already gone.
static std::shared_ptr<llama_dart_threadpool_set>
llama_dart_take_threadpools(llama_dart_exit_registry &registry, void *object,
                            bool detach) {
  const auto found = registry.threadpools.find(object);
  if (found == registry.threadpools.end()) return nullptr;
  auto threadpools = std::move(found->second);
  registry.threadpools.erase(found);
  if (detach) llama_detach_threadpool(static_cast<llama_context *>(object));
  return threadpools;
}

static bool llama_dart_exit_insert(void *object, void (*free_fn)(void *),
                                   int32_t stage, void *uses_first = nullptr,
                                   void *uses_second = nullptr,
                                   [[maybe_unused]] bool cpu_only = false) {
  if (object == nullptr || free_fn == nullptr ||
      stage < LLAMA_DART_EXIT_STAGE_SESSION ||
      stage > LLAMA_DART_EXIT_STAGE_MODEL) {
    return false;
  }
  auto &registry = llama_dart_exit_state();
  std::shared_ptr<llama_dart_threadpool_set> stale;
  {
    std::unique_lock<std::mutex> lock(registry.mutex);
    if (!llama_dart_exit_admit(registry, lock)) {
      return false;
    }
    const auto existing = registry.objects.find(object);
    if (existing != registry.objects.end() && existing->second.owner != 0) {
      return false;
    }
    stale = llama_dart_take_threadpools(registry, object, false);
    registry.objects[object] = {
        free_fn, stage, registry.next_order++,
        llama_dart_creating_owner ? llama_dart_creating_owner->token : 0,
        {uses_first, uses_second}};
#if defined(LLAMA_DART_EXIT_ON_LINUX)
    registry.objects.at(object).cpu_only = cpu_only;
#endif
  }
  llama_dart_exit_arm(stage);
  return true;
}

// Called with the registry locked.
static bool llama_dart_exit_can_free(const llama_dart_exit_registry &registry,
                                     const llama_dart_exit_entry &entry) {
  for (void *used : entry.uses) {
    if (used != nullptr && registry.objects.count(used) == 0) {
      return false;
    }
  }
  return true;
}

static void llama_dart_exit_end_call([[maybe_unused]] llama_dart_exit_kind kind,
                                      [[maybe_unused]] bool first_use = false) {
  if (llama_dart_exit_call_depth == 0) return;
#if defined(LLAMA_DART_EXIT_ON_LINUX)
  const bool waited = kind != llama_dart_exit_kind::cpu_only;
  const bool outer_waited = waited && llama_dart_exit_waited_depth == 1;
  if (kind == llama_dart_exit_kind::work || outer_waited)
    llama_dart_exit_register_linux(llama_dart_exit_registration::work, first_use);
  if (waited) --llama_dart_exit_waited_depth;
#else
  constexpr bool outer_waited = false;
#endif
  const bool outer = --llama_dart_exit_call_depth == 0;
  if (!outer && !outer_waited) return;
  auto &registry = llama_dart_exit_state();
  std::unique_lock<std::mutex> lock(registry.mutex);
#if defined(LLAMA_DART_EXIT_ON_LINUX)
  if (outer_waited) {
    --registry.waited_calls;
    registry.last_gpu_call_end = std::chrono::steady_clock::now();
  }
#endif
  if (outer) --registry.calls;
  registry.idle.notify_all();
  if (outer && llama_dart_exit_admit(registry, lock)) {
    registry.last_call_end = std::chrono::steady_clock::now();
  }
}

// Frees object once: with the function it was tracked with, or with
// untracked_free when it is not tracked.
static void llama_dart_exit_release(void *object,
                                    void (*untracked_free)(void *)) {
  if (object == nullptr) {
    return;
  }
  auto &registry = llama_dart_exit_state();
  void (*free_fn)(void *) = untracked_free;
  uint64_t session_identity = 0;
  std::shared_ptr<llama_dart_owner_state> owner;
  {
    std::unique_lock<std::mutex> lock(registry.mutex);
    const auto session = registry.sessions.find(object);
    // Process teardown may call a custom callback that delegates its own
    // specialized destruction. This grants no access to other torn-down
    // objects.
    const bool delegated_teardown =
        llama_dart_exit_teardown_thread && untracked_free != nullptr &&
        session != registry.sessions.end() &&
        llama_dart_session_callback_matches(object, session->second.identity);
    if (!delegated_teardown && !llama_dart_exit_admit(registry, lock)) {
      return;
    }
    const auto found = registry.objects.find(object);
    if (found != registry.objects.end()) {
      free_fn = found->second.free_fn;
      const auto owned = registry.owners.find(found->second.owner);
      if (owned != registry.owners.end()) {
        owner = owned->second;
        if (owner->closing) {
          // The closer owns stage ordering once it starts. A later ordinary
          // free cannot take a model while its context callback is in flight.
          // A callback must not wait on an ancestor or another callback that
          // can itself be waiting for this owner. Its closer retains the entry
          // and the original stage order; external frees still wait below.
          if (llama_dart_owner_scope::contains()) return;
          registry.idle.wait(lock, [&] { return owner->closed; });
          llama_dart_exit_admit(registry, lock);
          return;
        }
        ++owner->freeing;
      }
      session_identity = llama_dart_session_claim(registry, object);
      registry.objects.erase(found);
    }
    if (free_fn == nullptr) {
      return;
    }
    if (llama_dart_exit_call_depth++ == 0) {
      ++registry.calls;
    }
#if defined(LLAMA_DART_EXIT_ON_LINUX)
    llama_dart_exit_begin_waited(registry);
#endif
    // Counted under the lock that untracked the object, so that teardown sees
    // either the object or its free.
    ++registry.freeing_calls;
  }
  // Ends the free also when free_fn throws.
  struct freeing_call {
    llama_dart_exit_registry &registry;
    std::shared_ptr<llama_dart_owner_state> owner;
    llama_dart_owner_scope scope;
    ~freeing_call() {
      {
        std::lock_guard<std::mutex> lock(registry.mutex);
        --registry.freeing_calls;
        if (owner) --owner->freeing;
        registry.idle.notify_all();
      }
      scope.reset();
      llama_dart_exit_end_call(llama_dart_exit_kind::work);
      if (owner && owner->closing)
        llama_dart_owner_release_impl(reinterpret_cast<void *>(owner->token), false);
    }
  } freeing{registry, owner, {owner ? owner->token : 0}};
  llama_dart_session_callback callback(object, session_identity);
  free_fn(object);
}

// Begins a call in flight on this thread. A creating call is counted as one
// under the same lock, so that teardown cannot run in between and return
// before the creation starts.
static void llama_dart_exit_begin_call(
    bool creating, [[maybe_unused]] llama_dart_exit_kind kind = llama_dart_exit_kind::plain,
    [[maybe_unused]] bool explicit_device = false) {
#if defined(LLAMA_DART_EXIT_ON_LINUX)
  if (creating)
    llama_dart_exit_register_linux(llama_dart_exit_registration::arm, explicit_device);
  const bool waited = kind != llama_dart_exit_kind::cpu_only;
  if (waited && llama_dart_exit_waited_depth == 0 &&
      llama_dart_exit_state().exit_pid == getpid() && !llama_dart_linux_exit_requested())
    llama_dart_exit_loaded_at_begin = llama_dart_exit_loaded_count();
  if (!creating && llama_dart_exit_call_depth > 0 &&
      (!waited || llama_dart_exit_waited_depth > 0)) {
    ++llama_dart_exit_call_depth;
    if (waited) ++llama_dart_exit_waited_depth;
    return;
  }
#else
  if (!creating && llama_dart_exit_call_depth > 0) {
    ++llama_dart_exit_call_depth;
    return;
  }
#endif
  auto &registry = llama_dart_exit_state();
  std::unique_lock<std::mutex> lock(registry.mutex);
#if defined(LLAMA_DART_EXIT_ON_LINUX)
  if (kind == llama_dart_exit_kind::work && llama_dart_exit_waited_depth == 0 &&
      registry.exiting)
    throw std::runtime_error("the process is exiting");
#endif
  if (llama_dart_exit_call_depth > 0) {
    ++llama_dart_exit_call_depth;
  } else if (llama_dart_exit_admit(registry, lock)) {
    ++registry.calls;
    llama_dart_exit_call_depth = 1;
  }
#if defined(LLAMA_DART_EXIT_ON_LINUX)
  if (waited && llama_dart_exit_call_depth > 0)
    llama_dart_exit_begin_waited(registry);
#endif
  if (creating) {
    ++registry.creating_calls;
  }
}

struct llama_dart_exit_call {
  llama_dart_exit_call() {
    llama_dart_exit_call_begin();
  }
  ~llama_dart_exit_call() { llama_dart_exit_call_end(); }
  llama_dart_exit_call(const llama_dart_exit_call &) = delete;
  llama_dart_exit_call &operator=(const llama_dart_exit_call &) = delete;
};

struct llama_dart_exit_work_call {
  llama_dart_exit_work_call() {
    llama_dart_exit_begin_call(false, kind);
  }

  llama_dart_exit_work_call([[maybe_unused]] void *context,
                           [[maybe_unused]] void *projector,
                           [[maybe_unused]] bool text) {
#if defined(LLAMA_DART_EXIT_ON_LINUX)
    auto &registry = llama_dart_exit_state();
    if (registry.exit_pid == getpid()) {
      std::lock_guard<std::mutex> lock(registry.mutex);
      const auto entry = registry.objects.find(context);
      if (text && entry != registry.objects.end() && entry->second.cpu_only) {
        kind = llama_dart_exit_kind::cpu_only;
      } else {
        for (void *object : {context, projector})
          first_use |= llama_dart_exit_take_first_use(
              registry, object, llama_dart_exit_device_use::input);
      }
    }
#endif
    llama_dart_exit_begin_call(false, kind);
#if defined(LLAMA_DART_EXIT_ON_LINUX)
    evaluation = true;
    previous_evaluation = std::exchange(llama_dart_exit_gpu_evaluation,
                                        kind == llama_dart_exit_kind::work);
#endif
  }

  ~llama_dart_exit_work_call() {
#if defined(LLAMA_DART_EXIT_ON_LINUX)
    if (evaluation) llama_dart_exit_gpu_evaluation = previous_evaluation;
#endif
    llama_dart_exit_end_call(kind, first_use);
  }

  // Marks device work of a session or scheduler that this call runs itself.
  void uses_device([[maybe_unused]] void *object,
                   [[maybe_unused]] llama_dart_exit_device_use use =
                       llama_dart_exit_device_use::input) {
#if defined(LLAMA_DART_EXIT_ON_LINUX)
    auto &registry = llama_dart_exit_state();
    if (registry.exit_pid != getpid()) return;
    std::lock_guard<std::mutex> lock(registry.mutex);
    first_use |= llama_dart_exit_take_first_use(registry, object, use);
#endif
  }

  llama_dart_exit_work_call(const llama_dart_exit_work_call &) = delete;
  llama_dart_exit_work_call &operator=(const llama_dart_exit_work_call &) = delete;

private:
  llama_dart_exit_kind kind = llama_dart_exit_kind::work;
  bool first_use = false;
#if defined(LLAMA_DART_EXIT_ON_LINUX)
  bool evaluation = false;
  bool previous_evaluation = false;
#endif
};

// A call in flight that tracks what it creates. Teardown waits for it even
// when nothing is tracked yet.
struct llama_dart_exit_creating_call {
  std::shared_ptr<llama_dart_owner_state> owner;
  std::shared_ptr<llama_dart_owner_state> previous;
  llama_dart_owner_scope scope;
  // Set for a session that creates device objects the registry does not track.
  bool device_session = false;

  explicit llama_dart_exit_creating_call(void *token = nullptr,
                                        void *dependency = nullptr,
                                        void *second_dependency = nullptr,
                                        void *third_dependency = nullptr,
                                        bool explicit_device = false) {
    llama_dart_exit_begin_call(true, llama_dart_exit_kind::work, explicit_device);
    try {
      auto &registry = llama_dart_exit_state();
      std::lock_guard<std::mutex> lock(registry.mutex);
      if (registry.torn_down && llama_dart_exit_teardown_thread)
        throw std::logic_error("native creation during process teardown");
      previous = llama_dart_creating_owner;
      owner = previous;
      if (token != nullptr) {
        const auto found = registry.owners.find(reinterpret_cast<uintptr_t>(token));
        if (found == registry.owners.end()) {
          throw std::invalid_argument("unknown native owner");
        }
        owner = found->second;
      }
      const auto dependencies = {dependency, second_dependency, third_dependency};
      if (!owner) {
        for (void *used : dependencies) {
          const auto found = registry.objects.find(used);
          if (found != registry.objects.end() && found->second.owner != 0) {
            owner = registry.owners.at(found->second.owner);
            break;
          }
        }
      }
      // A later dependency can establish ownership for the entire creator.
      // Validate earlier inputs too before any native initializer sees them.
      if (owner) {
        for (void *used : dependencies) {
          if (used == nullptr) continue;
          const auto found = registry.objects.find(used);
          if (found == registry.objects.end() || found->second.owner != owner->token) {
            throw std::invalid_argument("native creator dependency belongs to another owner");
          }
        }
      }
      if (owner) {
        if (!owner->active || (owner->closing && previous != owner)) {
          throw std::invalid_argument("native owner is not active");
        }
        ++owner->creating;
      }
      llama_dart_creating_owner = owner;
      scope.token = owner ? owner->token : 0;
    } catch (...) {
      {
        auto &registry = llama_dart_exit_state();
        std::lock_guard<std::mutex> lock(registry.mutex);
        --registry.creating_calls;
      }
      llama_dart_exit_end_call(llama_dart_exit_kind::work);
      throw;
    }
  }
  ~llama_dart_exit_creating_call() {
    {
      auto &registry = llama_dart_exit_state();
      std::lock_guard<std::mutex> lock(registry.mutex);
      if (owner) --owner->creating;
      llama_dart_creating_owner = previous;
      --registry.creating_calls;
      registry.idle.notify_all();
    }
    scope.reset();
    llama_dart_exit_end_call(llama_dart_exit_kind::work, device_session);
    if (owner && owner->closing) {
      llama_dart_owner_release_impl(reinterpret_cast<void *>(owner->token), false);
    }
  }
  llama_dart_exit_creating_call(const llama_dart_exit_creating_call &) = delete;
  llama_dart_exit_creating_call &operator=(const llama_dart_exit_creating_call &) = delete;
};

// Use the same guard/barrier/wait contract for legacy and extended batches.
template <typename Call>
static int32_t llama_dart_exit_evaluate(llama_context *ctx, Call &&call,
                                        mtmd_context *projector = nullptr) {
  return llama_dart_evaluate<llama_dart_exit_work_call>(
      ctx, call, llama_synchronize, ctx, projector, projector == nullptr);
}

// Tracks an object that a creating call just made and returns it. An object
// that cannot be tracked because tracking throws is freed.
template <typename Object>
static Object *llama_dart_exit_track_created(Object *object,
                                             void (*free_fn)(void *),
                                             int32_t stage,
                                             void *uses_first = nullptr,
                                             void *uses_second = nullptr,
                                             bool cpu_only = false) {
  object = llama_dart_track_or_free(object, free_fn, [=] {
    llama_dart_exit_insert(object, free_fn, stage, uses_first, uses_second, cpu_only);
  });
  if (llama_dart_creating_owner && llama_dart_creating_owner->closing) {
    llama_dart_exit_release(object, nullptr);
    return nullptr;
  }
  return object;
}

struct llama_dart_exit_load_progress {
  llama_progress_callback callback;
  void *user_data;
};

static bool llama_dart_exit_load_progress_callback(float progress,
                                                   void *user_data) {
  if (llama_dart_exit_requested()) {
    return false;
  }
  const auto *caller =
      static_cast<const llama_dart_exit_load_progress *>(user_data);
  return caller->callback == nullptr ||
         caller->callback(progress, caller->user_data);
}

static void llama_dart_exit_free_model(void *object) {
  llama_model_free(static_cast<llama_model *>(object));
}

#if defined(LLAMADART_TESTING)
static std::atomic<void (*)(int32_t)> g_test_threadpool_observer{nullptr};

static void llama_dart_test_threadpool_event(int32_t event) {
  if (auto *observer = g_test_threadpool_observer.load()) observer(event);
}
#else
static void llama_dart_test_threadpool_event(int32_t) {}
#endif

llama_dart_threadpool_set::~llama_dart_threadpool_set() {
  if (free_fn == nullptr) return;
  llama_dart_test_threadpool_event(2);
  free_fn(pool);
  free_fn(pool_batch);
}

// The pools outlive llama_free: the context's graph computes use them until
// it is gone.
static void llama_dart_exit_free_context(void *object) {
  std::shared_ptr<llama_dart_threadpool_set> threadpools;
  {
    auto &registry = llama_dart_exit_state();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.threadpools.find(object);
    if (found != registry.threadpools.end()) {
      threadpools = std::move(found->second);
      registry.threadpools.erase(found);
    }
  }
  llama_free(static_cast<llama_context *>(object));
  llama_dart_test_threadpool_event(1);
}

static void llama_dart_exit_free_mtmd(void *object) {
  mtmd_free(static_cast<mtmd_context *>(object));
}

// The CPU backend exports the pool functions through its registration, as it
// must with a dynamically loaded backend. Returns null when it has none;
// throws when a pool cannot be created.
static std::shared_ptr<llama_dart_threadpool_set>
llama_dart_threadpool_create(llama_context *ctx, uint32_t poll) {
  const auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
  if (cpu == nullptr) return nullptr;
  const auto reg = ggml_backend_dev_backend_reg(cpu);
  const auto new_fn = reinterpret_cast<decltype(ggml_threadpool_new) *>(
      ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new"));
  const auto free_fn = reinterpret_cast<decltype(ggml_threadpool_free) *>(
      ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free"));
  if (new_fn == nullptr || free_fn == nullptr) return nullptr;

  const int32_t n_threads = llama_n_threads(ctx);
  const int32_t n_threads_batch = llama_n_threads_batch(ctx);
  if (n_threads < 1 || n_threads_batch < 1)
    throw std::invalid_argument("context thread counts must be positive");

  auto threadpools = std::make_shared<llama_dart_threadpool_set>();
  threadpools->n_threads = n_threads;
  threadpools->n_threads_batch = n_threads_batch;
  threadpools->poll = poll;
  threadpools->free_fn = free_fn;

  auto params = ggml_threadpool_params_default(n_threads);
  auto params_batch = ggml_threadpool_params_default(n_threads_batch);
  params.poll = params_batch.poll = poll;
  // Each pool must match its thread count exactly, so a context that decodes
  // with a different count in each phase needs two. The generation pool then
  // starts paused, as upstream does.
  if (!ggml_threadpool_params_match(&params, &params_batch)) {
    threadpools->pool_batch = new_fn(&params_batch);
    if (threadpools->pool_batch == nullptr)
      throw std::runtime_error("ggml_threadpool_new failed for batch decoding");
    params.paused = true;
  }
  threadpools->pool = new_fn(&params);
  if (threadpools->pool == nullptr)
    throw std::runtime_error("ggml_threadpool_new failed");
  return threadpools;
}

// A draft context of a target with pools gets pools too, sharing the target's
// only when both thread counts are the same: a pool must match its thread
// count exactly. The two contexts decode one after the other.
static void llama_dart_speculative_attach_draft_threadpool(
    llama_dart_speculative *speculative, llama_context *target) {
  std::shared_ptr<llama_dart_threadpool_set> shared;
  {
    auto &registry = llama_dart_exit_state();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.threadpools.find(target);
    if (found == registry.threadpools.end()) return;
    shared = found->second;
  }
  llama_context *draft = speculative->ctx_dft;
  if (llama_n_threads(draft) == shared->n_threads &&
      llama_n_threads_batch(draft) == shared->n_threads_batch) {
    speculative->threadpools = std::move(shared);
  } else {
    speculative->threadpools = llama_dart_threadpool_create(draft, shared->poll);
    if (speculative->threadpools == nullptr) return;
  }
  llama_attach_threadpool(draft, speculative->threadpools->pool,
                          speculative->threadpools->pool_batch);
}

static void llama_dart_owner_release_impl(void *token, bool pending_only) {
  llama_dart_exit_call call;
  auto &registry = llama_dart_exit_state();
  std::shared_ptr<llama_dart_owner_state> owner;
  {
    std::unique_lock<std::mutex> lock(registry.mutex);
    if (registry.torn_down && llama_dart_exit_teardown_thread) return;
    const auto found = registry.owners.find(reinterpret_cast<uintptr_t>(token));
    if (found == registry.owners.end()) return;
    owner = found->second;
    if (pending_only && owner->active) return;
    owner->closing = true;
    // A progress callback may request closure from its own admitted creator.
    // The outermost creator finishes the drain after leaving its scope.
    if (llama_dart_owner_scope::contains(owner->token)) return;
    // Reentrant requests never wait for another live owner scope: two threads
    // can callback-close each other's owners. A current drainer completes the
    // request, or the last admitted creator/free starts the pending drain.
    // A top-level release has no owner scope and retains synchronous waiting.
    if (llama_dart_owner_scope::contains() &&
        (owner->draining || owner->creating != 0 || owner->freeing != 0)) return;
    if (owner->draining) {
      registry.idle.wait(lock, [&] { return owner->closed; });
      return;
    }
    owner->draining = true;
    registry.idle.wait(lock, [&] {
      return owner->creating == 0 && owner->freeing == 0;
    });
  }
  llama_dart_owner_scope scope(owner->token);
  for (;;) {
    void *object = nullptr;
    llama_dart_exit_entry entry;
    uint64_t session_identity = 0;
    {
      std::lock_guard<std::mutex> lock(registry.mutex);
      auto selected = registry.objects.end();
      for (auto it = registry.objects.begin(); it != registry.objects.end(); ++it) {
        if (it->second.owner != owner->token) continue;
        if (selected == registry.objects.end() ||
            it->second.stage < selected->second.stage ||
            (it->second.stage == selected->second.stage &&
             it->second.order > selected->second.order)) selected = it;
      }
      if (selected == registry.objects.end()) {
        owner->closed = true;
        registry.owners.erase(owner->token);
        registry.idle.notify_all();
        break;
      }
      object = selected->first;
      entry = selected->second;
      session_identity = llama_dart_session_claim(registry, object);
      registry.objects.erase(selected);
      ++registry.freeing_calls;
    }
    try {
      llama_dart_session_callback callback(object, session_identity);
      entry.free_fn(object);
    } catch (...) {
      // Finalizer and process-exit cleanup cannot propagate native exceptions.
    }
    {
      std::lock_guard<std::mutex> lock(registry.mutex);
      --registry.freeing_calls;
      registry.idle.notify_all();
    }
  }
}

#if LLAMADART_VIDEO_SUBPROCESS
static bool llama_dart_video_webp(const unsigned char *data, size_t len) {
  return len >= 12 && std::memcmp(data, "RIFF", 4) == 0 &&
         std::memcmp(data + 8, "WEBP", 4) == 0;
}

struct llama_dart_webp_decoder {
  // Destroy the decoder and its input before releasing the creating slot.
  std::optional<llama_dart_exit_creating_call> call;
  llama_dart_video_internal::decoder_state decoder;
};

#if defined(LLAMADART_TESTING)
static thread_local void (*llama_dart_webp_ready_hook)(const mtmd_bitmap *,
                                                       void *) = nullptr;
static thread_local void *llama_dart_webp_ready_data = nullptr;
#endif

static void *llama_dart_webp_open(
    void *opaque, const char *, const unsigned char *buf, size_t len,
    mtmd_helper_video_stream_info *info) noexcept {
  if (!llama_dart_video_webp(buf, len))
    return nullptr;
  using namespace llama_dart_video_internal;
  auto &webp = *static_cast<llama_dart_webp_decoder *>(opaque);
  auto &state = webp.decoder;
  state.still_image = true;
  state.stop.deadline = clock::now() + 10s;
  try {
    state.ffmpeg_bin = resolve_tool("ffmpeg");
    state.ffprobe_bin = resolve_tool("ffprobe");
    if (state.ffmpeg_bin.empty() || state.ffprobe_bin.empty())
      return nullptr;
    webp.call.emplace();
    llama_dart_exit_arm(LLAMA_DART_EXIT_STAGE_SESSION);
    // Use the bytes the helper inspected and hashed for both entry points.
    if (!decoder_open(&state, nullptr, buf, len, info))
      return nullptr;
    constexpr uint32_t max_webp_dimension = 16384;
    if (std::max({info->stored_width, info->stored_height, info->width,
                  info->height}) > max_webp_dimension)
      return nullptr;
    return &state;
  } catch (...) {
    return nullptr;
  }
}
#endif

template <typename Load>
static mtmd_bitmap *llama_dart_load_bitmap(Load load) {
  llama_dart_exit_call call;
#if LLAMADART_VIDEO_SUBPROCESS
  using namespace llama_dart_video_internal;
  llama_dart_webp_decoder webp;
  auto &state = webp.decoder;
  state.stop.tearing_down = llama_dart_exit_requested;
  auto decoder = make_decoder(&state);
  decoder.open = llama_dart_webp_open;
  decoder.user_data = &webp;
  auto options = mtmd_helper_init_opt_default();
  options.video_params.decoder = &decoder;
  std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(
      load(&options), mtmd_bitmap_free);
  if (webp.call) {
#if defined(LLAMADART_TESTING)
    if (llama_dart_webp_ready_hook)
      llama_dart_webp_ready_hook(bitmap.get(), llama_dart_webp_ready_data);
#endif
    if (!bitmap)
      return nullptr;
    state.close();
    if (state.stop.check() != io_status::ok)
      return nullptr;
  }
  return bitmap.release();
#else
  return load(nullptr);
#endif
}

extern "C" {
LLAMADART_API uint32_t llama_dart_owner_api_version(void) { return 1; }

LLAMADART_API void *llama_dart_owner_create(void) {
  return llama_dart_barrier<void *>(nullptr, [] {
    llama_dart_exit_call call;
    auto &registry = llama_dart_exit_state();
    auto owner = std::make_shared<llama_dart_owner_state>();
    std::lock_guard<std::mutex> lock(registry.mutex);
    if (registry.torn_down && llama_dart_exit_teardown_thread) return static_cast<void *>(nullptr);
    if (registry.next_owner == static_cast<uintptr_t>(std::numeric_limits<intptr_t>::max()))
      throw std::overflow_error("native owner identities exhausted");
    owner->token = registry.next_owner++;
    registry.owners.emplace(owner->token, owner);
    return reinterpret_cast<void *>(owner->token);
  });
}

LLAMADART_API bool llama_dart_owner_activate(void *token) {
  return llama_dart_barrier(false, [=] {
    llama_dart_exit_call call;
    auto &registry = llama_dart_exit_state();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.owners.find(reinterpret_cast<uintptr_t>(token));
    if (registry.torn_down || found == registry.owners.end() || found->second->closing ||
        found->second->active) return false;
    found->second->active = true;
    return true;
  });
}

LLAMADART_API void llama_dart_owner_abandon(void *token) {
  llama_dart_free_barrier([=] { llama_dart_owner_release_impl(token, true); });
}

LLAMADART_API void llama_dart_owner_release(void *token) {
  llama_dart_free_barrier([=] { llama_dart_owner_release_impl(token, false); });
}

LLAMADART_API int32_t llama_dart_owner_count(void) {
  auto &registry = llama_dart_exit_state();
  std::lock_guard<std::mutex> lock(registry.mutex);
  return static_cast<int32_t>(registry.owners.size());
}

LLAMADART_API int32_t llama_dart_owner_track(
    void *token, void *object, void (*free_fn)(void *), int32_t stage) {
  return llama_dart_barrier<int32_t>(0, [=] {
    if (object == nullptr || free_fn == nullptr ||
        stage < LLAMA_DART_EXIT_STAGE_SESSION || stage > LLAMA_DART_EXIT_STAGE_MODEL)
      return 0;
    llama_dart_exit_call call;
    auto &registry = llama_dart_exit_state();
    {
      std::lock_guard<std::mutex> lock(registry.mutex);
      const auto owner = registry.owners.find(reinterpret_cast<uintptr_t>(token));
      if (registry.torn_down || owner == registry.owners.end() || !owner->second->active ||
          owner->second->closing) return 0;
      const auto found = registry.objects.find(object);
      if (found != registry.objects.end()) {
        if (found->second.owner != 0 && found->second.owner != owner->first)
          return 0;
        for (void *used : found->second.uses) {
          if (used == nullptr) continue;
          const auto dependency = registry.objects.find(used);
          if (dependency == registry.objects.end() || dependency->second.owner != owner->first)
            return 0;
        }
        found->second.owner = owner->first;
        return 2;
      }
      registry.objects.emplace(object, llama_dart_exit_entry{
          free_fn, stage, registry.next_order++, owner->first, {nullptr, nullptr}});
    }
    llama_dart_exit_arm(stage);
    return 1;
  });
}

LLAMADART_API bool llama_dart_owner_untrack(void *token, void *object) {
  return llama_dart_barrier(false, [=] {
    llama_dart_exit_call call;
    auto &registry = llama_dart_exit_state();
    std::shared_ptr<llama_dart_threadpool_set> threadpools;
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.objects.find(object);
    if (registry.torn_down || found == registry.objects.end() ||
        found->second.owner != reinterpret_cast<uintptr_t>(token)) return false;
    registry.objects.erase(found);
    threadpools = llama_dart_take_threadpools(registry, object, true);
    return true;
  });
}

LLAMADART_API llama_model *llama_dart_owner_model_load_from_file(
    void *owner, const char *path, llama_model_params params) {
  return llama_dart_barrier<llama_model *>(nullptr, [&] {
    llama_dart_exit_creating_call call(owner, nullptr, nullptr, nullptr,
                                      params.devices && params.devices[0]);
    return llama_dart_model_load_from_file(path, params);
  });
}

LLAMADART_API llama_context *llama_dart_owner_init_from_model(
    void *owner, llama_model *model, llama_context_params params) {
  return llama_dart_barrier<llama_context *>(nullptr, [&] {
    llama_dart_exit_creating_call call(owner, model);
    return llama_dart_init_from_model(model, params);
  });
}

LLAMADART_API mtmd_context *llama_dart_owner_mtmd_init_from_file(
    void *owner, const char *path, const llama_model *model,
    const mtmd_context_params *params) {
  return llama_dart_barrier<mtmd_context *>(nullptr, [&] {
    llama_dart_exit_creating_call call(owner, const_cast<llama_model *>(model));
    return llama_dart_mtmd_init_from_file(path, model, params);
  });
}
}

extern "C" {

static void llama_dart_tts_free_object(void *object);
static void llama_dart_asr_stream_free_object(void *object);
static void llama_dart_speculative_free_object(void *object);

LLAMADART_API void llama_dart_set_log_level(int level) {
  std::lock_guard<std::mutex> fit_lock(g_dart_fit_log_mutex);
  if (level < 0) {
    level = 0;
  } else if (level > 4) {
    level = 4;
  }

  g_dart_log_level.store(level, std::memory_order_relaxed);
  g_last_non_cont_level.store(GGML_LOG_LEVEL_NONE, std::memory_order_relaxed);
  common_log_set_verbosity_thold(llama_dart_common_log_verbosity(level));
  // Set callbacks every time to ensure they are active
  llama_log_set(llama_dart_native_log_callback, nullptr);
  ggml_log_set(llama_dart_native_log_callback, nullptr);
  mtmd_helper_log_set(llama_dart_native_log_callback, nullptr);
}

LLAMADART_API const char *llama_dart_last_error(void) {
  return llama_dart_error.set ? llama_dart_error.message : nullptr;
}

LLAMADART_API void llama_dart_clear_last_error(void) {
  llama_dart_error.set = false;
}

LLAMADART_API bool llama_dart_gpu_device_lost(void) {
  return llama_dart_gpu_device_lost_flag.load(std::memory_order_relaxed);
}

LLAMADART_API bool llama_dart_exit_track(void *object, void (*free_fn)(void *),
                                        int32_t stage) {
  return llama_dart_barrier(false, [object, free_fn, stage] {
    return llama_dart_exit_insert(object, free_fn, stage);
  });
}

LLAMADART_API bool llama_dart_exit_untrack(void *object) {
  auto &registry = llama_dart_exit_state();
  std::shared_ptr<llama_dart_threadpool_set> threadpools;
  std::unique_lock<std::mutex> lock(registry.mutex);
  if (!llama_dart_exit_admit(registry, lock)) {
    return false;
  }
  const auto found = registry.objects.find(object);
  if (found == registry.objects.end() || found->second.owner != 0) return false;
  registry.objects.erase(found);
  threadpools = llama_dart_take_threadpools(registry, object, true);
  return true;
}

LLAMADART_API void llama_dart_exit_free(void *object) {
  llama_dart_free_barrier(
      [object] { llama_dart_exit_release(object, nullptr); });
}

LLAMADART_API int32_t llama_dart_exit_tracked_count(void) {
  auto &registry = llama_dart_exit_state();
  std::lock_guard<std::mutex> lock(registry.mutex);
  return static_cast<int32_t>(registry.objects.size());
}

LLAMADART_API void llama_dart_exit_call_begin(void) {
  llama_dart_exit_begin_call(false);
}

LLAMADART_API void llama_dart_exit_call_end(void) {
  llama_dart_exit_end_call(llama_dart_exit_kind::plain);
}

LLAMADART_API void llama_dart_exit_set_wait_ms(int32_t wait_ms) {
  auto &registry = llama_dart_exit_state();
  std::lock_guard<std::mutex> lock(registry.mutex);
  registry.wait_ms = std::max(wait_ms, 0);
}

#if defined(LLAMADART_TESTING)
LLAMADART_API bool llama_dart_test_exit_teardown_started() {
  return llama_dart_exit_state().torn_down.load();
}

LLAMADART_API int32_t llama_dart_test_exit_in_flight_calls() {
  auto &registry = llama_dart_exit_state();
  std::lock_guard<std::mutex> lock(registry.mutex);
  return registry.calls;
}

LLAMADART_API void
llama_dart_test_set_exit_park_hook(void (*hook)(void *), void *data) {
  llama_dart_test_exit_park_hook = hook;
  llama_dart_test_exit_park_data = data;
}
#if defined(LLAMA_DART_EXIT_ON_LINUX)
LLAMADART_API bool llama_dart_test_linux_exit_requested() {
  return llama_dart_linux_exit_requested();
}

LLAMADART_API int32_t llama_dart_test_exit_registrations() {
  auto &registry = llama_dart_exit_state();
  std::lock_guard<std::mutex> lock(registry.mutex);
  return registry.exit_registrations;
}

LLAMADART_API void llama_dart_test_set_exit_register_interval_ms(int32_t ms) {
  auto &registry = llama_dart_exit_state();
  std::lock_guard<std::mutex> lock(registry.mutex);
  registry.register_interval = std::chrono::milliseconds(ms);
}
#endif
#endif

LLAMADART_API void llama_dart_exit_teardown(void) {
  auto &registry = llama_dart_exit_state();
  std::vector<std::pair<void *, llama_dart_exit_entry>> objects;
  {
    std::unique_lock<std::mutex> lock(registry.mutex);
    if (registry.torn_down.exchange(true)) {
      return;
    }
    llama_dart_exit_teardown_thread = true;
    const auto can_free = [&registry](const auto &tracked) {
      return llama_dart_exit_can_free(registry, tracked.second);
    };
    // With nothing to free and nothing being created or freed, a call in
    // flight is no reason to hold up the exit.
    if (registry.creating_calls == 0 && registry.freeing_calls == 0 &&
        std::none_of(registry.objects.begin(), registry.objects.end(),
                     can_free)) {
      return;
    }
    // A call in flight on this thread cannot end while teardown runs.
    const int32_t own_calls = llama_dart_exit_call_depth > 0 ? 1 : 0;
    const bool idle = registry.idle.wait_for(
        lock, std::chrono::milliseconds(registry.wait_ms),
        [&registry, own_calls] { return registry.calls == own_calls; });
    if (!idle) {
      return;
    }
    registry.idle.wait_until(
        lock, registry.last_call_end + llama_dart_exit_settle_time,
        [] { return false; });
    std::copy_if(registry.objects.begin(), registry.objects.end(),
                 std::back_inserter(objects), can_free);
  }
  std::sort(objects.begin(), objects.end(), [](const auto &a, const auto &b) {
    return a.second.stage != b.second.stage
               ? a.second.stage < b.second.stage
               : a.second.order > b.second.order;
  });
  for (const auto &[object, entry] : objects) {
    uint64_t session_identity = 0;
    {
      std::lock_guard<std::mutex> lock(registry.mutex);
      session_identity = llama_dart_session_claim(registry, object);
      registry.objects.erase(object);
    }
    // An exception here would end the process in std::terminate, the abort
    // at exit that teardown exists to prevent.
    try {
      llama_dart_session_callback callback(object, session_identity);
      entry.free_fn(object);
    } catch (...) {
    }
  }
}

LLAMADART_API struct llama_model *
llama_dart_model_load_from_file(const char *path_model,
                                struct llama_model_params params) {
  return llama_dart_barrier<llama_model *>(nullptr, [path_model, &params] {
    llama_dart_exit_creating_call call(nullptr, nullptr, nullptr, nullptr,
                                      params.devices && params.devices[0]);
    llama_dart_exit_load_progress progress{params.progress_callback,
                                           params.progress_callback_user_data};
    params.progress_callback = llama_dart_exit_load_progress_callback;
    params.progress_callback_user_data = &progress;
    const llama_dart_log_path log_path(path_model, true);
    return llama_dart_exit_track_created(
        llama_model_load_from_file(path_model, params),
        llama_dart_exit_free_model, LLAMA_DART_EXIT_STAGE_MODEL, nullptr, nullptr,
        params.devices && !params.devices[0] && !params.tensor_buft_overrides);
  });
}

LLAMADART_API uint32_t llama_dart_model_fd_api_version(void) {
#if defined(_WIN32)
  return 0;
#else
  return 1;
#endif
}

static int32_t llama_dart_model_fd_refuse(int32_t status,
                                          const std::string &message) {
  llama_dart_error_record(message.c_str());
  return status;
}

#if !defined(_WIN32)
#if defined(LLAMADART_TESTING)
static thread_local int (*g_test_model_fd_setup_error)(
    llama_dart_model_fd_setup_step) = nullptr;
static thread_local void (*g_test_model_fd_diagnostic)() = nullptr;

LLAMADART_API void llama_dart_test_set_model_fd_setup_hooks(
    int (*setup_error)(llama_dart_model_fd_setup_step), void (*diagnostic)()) {
  g_test_model_fd_setup_error = setup_error;
  g_test_model_fd_diagnostic = diagnostic;
}
#endif

static off_t llama_dart_model_fd_rewind(int fd) {
#if defined(LLAMADART_TESTING)
  if (g_test_model_fd_setup_error != nullptr) {
    const int error = g_test_model_fd_setup_error(
        llama_dart_model_fd_setup_step::seek);
    if (error != 0) {
      errno = error;
      return -1;
    }
  }
#endif
  return lseek(fd, 0, SEEK_SET);
}

static FILE *llama_dart_model_fd_open_stream(int fd) {
#if defined(LLAMADART_TESTING)
  if (g_test_model_fd_setup_error != nullptr) {
    const int error = g_test_model_fd_setup_error(
        llama_dart_model_fd_setup_step::open_stream);
    if (error != 0) {
      errno = error;
      return nullptr;
    }
  }
#endif
  return fdopen(fd, "rb");
}

// Reads the model through a duplicate of the caller's descriptor. The
// duplicate shares the caller's file offset, so the destructor restores it
// after fclose, which may itself move it.
struct llama_dart_model_fd_stream {
  int source;
  off_t offset;
  FILE *file = nullptr;

  llama_dart_model_fd_stream(int source_fd, off_t source_offset)
      : source(source_fd), offset(source_offset) {}
  ~llama_dart_model_fd_stream() {
    if (file != nullptr) {
      fclose(file);
    }
    lseek(source, offset, SEEK_SET);
  }
  llama_dart_model_fd_stream(const llama_dart_model_fd_stream &) = delete;
  llama_dart_model_fd_stream &operator=(const llama_dart_model_fd_stream &) =
      delete;
};
#endif

LLAMADART_API int32_t llama_dart_model_load_from_fd(
    int32_t fd, int64_t size, struct llama_model_params params,
    struct llama_model **out_model) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_MODEL_FD_STATUS_ERROR, [&] {
    if (out_model == nullptr) {
      return llama_dart_model_fd_refuse(
          LLAMA_DART_MODEL_FD_STATUS_INVALID_ARGUMENT, "out_model is NULL");
    }
    *out_model = nullptr;
#if defined(_WIN32)
    return llama_dart_model_fd_refuse(
        LLAMA_DART_MODEL_FD_STATUS_UNSUPPORTED,
        "loading a model from a file descriptor is not supported on Windows");
#else
    if (fd < 0) {
      return llama_dart_model_fd_refuse(
          LLAMA_DART_MODEL_FD_STATUS_INVALID_DESCRIPTOR,
          "model file descriptor is negative");
    }
    struct stat info;
    if (fstat(fd, &info) != 0) {
      return llama_dart_model_fd_refuse(
          LLAMA_DART_MODEL_FD_STATUS_INVALID_DESCRIPTOR,
          "model file descriptor is not open");
    }
    if (!S_ISREG(info.st_mode)) {
      return llama_dart_model_fd_refuse(
          LLAMA_DART_MODEL_FD_STATUS_INVALID_DESCRIPTOR,
          "model file descriptor is not a regular file");
    }
    const int flags = fcntl(fd, F_GETFL);
    if (flags == -1 || (flags & O_ACCMODE) == O_WRONLY) {
      return llama_dart_model_fd_refuse(
          LLAMA_DART_MODEL_FD_STATUS_INVALID_DESCRIPTOR,
          "model file descriptor is not readable");
    }
    const off_t offset = lseek(fd, 0, SEEK_CUR);
    if (offset == -1) {
      return llama_dart_model_fd_refuse(
          LLAMA_DART_MODEL_FD_STATUS_INVALID_DESCRIPTOR,
          "model file descriptor is not seekable");
    }
    if (size >= 0 && static_cast<int64_t>(info.st_size) != size) {
      return llama_dart_model_fd_refuse(
          LLAMA_DART_MODEL_FD_STATUS_SIZE_MISMATCH,
          "expected model size " + std::to_string(size) +
              " bytes but the descriptor's file size is " +
              std::to_string(static_cast<int64_t>(info.st_size)));
    }

    llama_dart_exit_creating_call call(nullptr, nullptr, nullptr, nullptr,
                                      params.devices && params.devices[0]);
    llama_dart_model_fd_stream stream(fd, offset);
    const int duplicate = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (duplicate == -1) {
      return llama_dart_model_fd_refuse(
          LLAMA_DART_MODEL_FD_STATUS_ERROR,
          std::string("cannot duplicate the model file descriptor: ") +
              strerror(errno));
    }
    if (llama_dart_model_fd_rewind(duplicate) == -1 ||
        (stream.file = llama_dart_model_fd_open_stream(duplicate)) == nullptr) {
      const int setup_error = errno;
      close(duplicate);
#if defined(LLAMADART_TESTING)
      if (g_test_model_fd_diagnostic != nullptr) g_test_model_fd_diagnostic();
#endif
      return llama_dart_model_fd_refuse(
          LLAMA_DART_MODEL_FD_STATUS_ERROR,
          std::string("cannot read the model file descriptor: ") +
              strerror(setup_error));
    }

    llama_dart_exit_load_progress progress{params.progress_callback,
                                           params.progress_callback_user_data};
    params.progress_callback = llama_dart_exit_load_progress_callback;
    params.progress_callback_user_data = &progress;
    llama_model *model =
        llama_model_load_from_file_ptr(stream.file, params);
    if (model == nullptr) {
      return llama_dart_model_fd_refuse(
          LLAMA_DART_MODEL_FD_STATUS_LOAD_FAILED,
          "llama.cpp could not load a GGUF model from the file descriptor "
          "(not a GGUF, truncated, unsupported, not mappable, or cancelled); "
          "see the llama.cpp log");
    }
    model = llama_dart_exit_track_created(model, llama_dart_exit_free_model,
                                          LLAMA_DART_EXIT_STAGE_MODEL, nullptr, nullptr,
                                          params.devices && !params.devices[0] &&
                                          !params.tensor_buft_overrides);
    if (model == nullptr) {
      return llama_dart_model_fd_refuse(
          LLAMA_DART_MODEL_FD_STATUS_LOAD_FAILED,
          "the owner closed while the model was loading");
    }
    *out_model = model;
    return static_cast<int32_t>(LLAMA_DART_MODEL_FD_STATUS_SUCCESS);
#endif
  });
}

LLAMADART_API int32_t llama_dart_owner_model_load_from_fd(
    void *owner, int32_t fd, int64_t size, struct llama_model_params params,
    struct llama_model **out_model) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_MODEL_FD_STATUS_ERROR, [&] {
    if (out_model == nullptr) {
      return llama_dart_model_fd_refuse(
          LLAMA_DART_MODEL_FD_STATUS_INVALID_ARGUMENT, "out_model is NULL");
    }
    *out_model = nullptr;
    llama_dart_exit_creating_call call(owner, nullptr, nullptr, nullptr,
                                      params.devices && params.devices[0]);
    return llama_dart_model_load_from_fd(fd, size, params, out_model);
  });
}

LLAMADART_API struct llama_context *
llama_dart_init_from_model(struct llama_model *model,
                           struct llama_context_params params) {
  return llama_dart_barrier<llama_context *>(nullptr, [model, &params] {
    llama_dart_exit_creating_call call(nullptr, model);
    bool cpu_only = false;
#if defined(LLAMA_DART_EXIT_ON_LINUX)
    if (!params.ctx_other) {
      auto &registry = llama_dart_exit_state();
      std::lock_guard<std::mutex> lock(registry.mutex);
      const auto entry = registry.objects.find(model);
      cpu_only = entry != registry.objects.end() && entry->second.cpu_only;
    }
#endif
    return llama_dart_exit_track_created(
        llama_init_from_model(model, params), llama_dart_exit_free_context,
        LLAMA_DART_EXIT_STAGE_CONTEXT, nullptr, nullptr, cpu_only);
  });
}

LLAMADART_API uint32_t llama_dart_threadpool_api_version(void) { return 1; }

LLAMADART_API int32_t llama_dart_context_attach_threadpool(
    struct llama_context *ctx, uint32_t poll) {
  return llama_dart_barrier<int32_t>(-1, [ctx, poll] {
    llama_dart_exit_call call;
    if (ctx == nullptr) {
      throw std::invalid_argument("context is NULL");
    }
    if (poll > 100) {
      throw std::invalid_argument("poll must be in [0, 100]");
    }
    auto &registry = llama_dart_exit_state();
    // Declared before the lock so that a failure while registering frees the
    // pools after the lock is released.
    std::shared_ptr<llama_dart_threadpool_set> created;
    const auto tracked = [&registry, ctx] {
      const auto found = registry.objects.find(ctx);
      return found != registry.objects.end() &&
             found->second.free_fn == llama_dart_exit_free_context;
    };
    {
      std::lock_guard<std::mutex> lock(registry.mutex);
      if (registry.torn_down) {
        throw std::logic_error("native teardown has started");
      }
      if (!tracked()) {
        throw std::invalid_argument("context is not tracked");
      }
      if (registry.threadpools.count(ctx) != 0) {
        return 1;
      }
    }
    created = llama_dart_threadpool_create(ctx, poll);
    if (created == nullptr) {
      return 0;
    }
    std::lock_guard<std::mutex> lock(registry.mutex);
    if (registry.torn_down || !tracked()) {
      throw std::invalid_argument("context was freed during attach");
    }
    if (registry.threadpools.count(ctx) != 0) {
      return 1;
    }
    registry.threadpools.emplace(ctx, created);
    llama_attach_threadpool(ctx, created->pool, created->pool_batch);
    return 1;
  });
}

#if defined(LLAMADART_TESTING)
LLAMADART_API void llama_dart_test_set_threadpool_observer(
    void (*observer)(int32_t event)) {
  g_test_threadpool_observer.store(observer);
}
#endif

LLAMADART_API int32_t llama_dart_mtmd_supports_image_token_limit(
    const char *mmproj_fname, int32_t max_tokens) {
  return llama_dart_barrier<int32_t>(-1, [mmproj_fname, max_tokens] {
    if (mmproj_fname == nullptr || max_tokens <= 0) {
      throw std::invalid_argument("image token limit needs a projector and a positive limit");
    }
    llama_dart_exit_creating_call call;
    return llama_dart_image_token_limit_supported(mmproj_fname, max_tokens);
  });
}

LLAMADART_API uint32_t llama_dart_image_token_budget_api_version(void) {
  return LLAMA_DART_IMAGE_TOKEN_BUDGET_API_VERSION;
}

LLAMADART_API int32_t llama_dart_mtmd_supports_image_token_budget(
    const char *mmproj_fname, int32_t min_tokens, int32_t max_tokens) {
  return llama_dart_barrier<int32_t>(
      LLAMA_DART_IMAGE_TOKEN_BUDGET_ERROR, [=]() -> int32_t {
        llama_dart_exit_creating_call call;
        if (mmproj_fname == nullptr || (min_tokens <= 0 && max_tokens <= 0)) {
          throw std::invalid_argument("image token budget needs a projector "
                                      "and a positive minimum or maximum");
        }
        return llama_dart_image_token_budget_status(mmproj_fname, min_tokens,
                                                    max_tokens);
      });
}

LLAMADART_API uint32_t llama_dart_fit_api_version(void) { return 1; }

#if LLAMADART_FIT_HAS_PATH_LIST
static std::vector<std::string> llama_dart_fit_model_path(const char *path) {
  return {path};
}
#else
static const char *llama_dart_fit_model_path(const char *path) { return path; }
#endif

#if defined(LLAMADART_TESTING)
static const llama_dart_test_fit_row *g_test_fit_rows = nullptr;
static size_t g_test_fit_row_count = 0;

extern "C" void llama_dart_test_set_fit_rows(
    const llama_dart_test_fit_row *rows, size_t count) {
  g_test_fit_rows = rows;
  g_test_fit_row_count = count;
}
#endif

static void llama_dart_fit_copy_memory(const common_device_memory_data &from,
                                       const char *name, size_t free_bytes,
                                       llama_dart_fit_device &to) {
  std::strncpy(to.name, name, sizeof(to.name) - 1);
  to.total_bytes = from.total;
  to.free_bytes = free_bytes;
  to.model_bytes = from.model;
  to.context_bytes = from.context;
  to.compute_bytes = from.compute;
}

static void llama_dart_fit_copy_device(ggml_backend_dev_t device,
                                       const common_device_memory_data &data,
                                       llama_dart_fit_report &report) {
  if (device == nullptr) {
    throw std::runtime_error("missing backend device for memory measurement");
  }
  if (report.n_devices == LLAMA_DART_FIT_MAX_DEVICES) {
    return;
  }
  const char *name = ggml_backend_dev_name(device);
  llama_dart_fit_copy_memory(
      data, name == nullptr ? "" : name,
      llama_dart_device_free_bytes(device, data.free, true),
      report.devices[report.n_devices++]);
}

static llama_dart_fit_report
llama_dart_fit_measure_placement(const char *path_model,
                                 const llama_model_params &mparams,
                                 const llama_context_params &cparams) {
  llama_dart_fit_report staged = {};
#if defined(LLAMADART_TESTING)
  if (g_test_fit_rows != nullptr) {
    for (size_t i = 0; i < g_test_fit_row_count; ++i) {
      const auto &row = g_test_fit_rows[i];
      common_device_memory_data data = {};
      data.total = row.total_bytes;
      data.free = row.free_bytes;
      data.model = row.model_bytes;
      data.context = row.context_bytes;
      data.compute = row.compute_bytes;
      if (row.is_host) {
        llama_dart_fit_copy_memory(data, "Host", data.free, staged.host);
      } else {
        llama_dart_fit_copy_device(row.device, data, staged);
      }
    }
    return staged;
  }
#endif
  std::vector<ggml_backend_dev_t> devices;
  uint32_t n_expert = 0;
#if LLAMADART_FIT_HAS_NGL_SKIP
  const auto memory = common_get_device_memory_data(
      llama_dart_fit_model_path(path_model), &mparams, &cparams, devices,
      staged.n_layers, staged.n_layers_skipped, staged.n_ctx_train, n_expert,
      GGML_LOG_LEVEL_ERROR);
#else
  const auto memory = common_get_device_memory_data(
      llama_dart_fit_model_path(path_model), &mparams, &cparams, devices,
      staged.n_layers, staged.n_ctx_train, n_expert, GGML_LOG_LEVEL_ERROR);
#endif
  if (memory.size() != devices.size() + 1) {
    throw std::runtime_error("unexpected device memory breakdown");
  }
  for (size_t i = 0; i < devices.size(); ++i) {
    llama_dart_fit_copy_device(devices[i], memory[i], staged);
  }
  llama_dart_fit_copy_memory(memory.back(), "Host", memory.back().free, staged.host);
  return staged;
}

LLAMADART_API int32_t llama_dart_fit_params(
    const char *path_model, struct llama_model_params *mparams,
    struct llama_context_params *cparams, float *tensor_split,
    struct llama_model_tensor_buft_override *tensor_buft_overrides,
    const size_t *margins, uint32_t n_ctx_min,
    struct llama_dart_fit_report *report) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_STATUS_EXCEPTION, [=] {
    if (path_model == nullptr || mparams == nullptr || cparams == nullptr ||
        tensor_split == nullptr || tensor_buft_overrides == nullptr ||
        margins == nullptr) {
      throw std::invalid_argument("fit needs a model path, parameters and buffers");
    }
    llama_dart_exit_creating_call call;
    std::lock_guard<std::mutex> lock(g_dart_fit_log_mutex);
    const llama_dart_log_path log_path(path_model, true);
    std::vector<size_t> fit_margins(margins, margins + llama_max_devices());
    llama_model_params fitted_model = *mparams;
    llama_context_params fitted_context = *cparams;
    llama_dart_fit_apply_system_margins(
        path_model, fitted_model, fit_margins.data(), fit_margins.size());
    const common_params_fit_status status = common_fit_params(
        llama_dart_fit_model_path(path_model), &fitted_model, &fitted_context,
        tensor_split, tensor_buft_overrides, fit_margins.data(), n_ctx_min,
        nullptr, GGML_LOG_LEVEL_ERROR);
    if (status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
      return static_cast<int32_t>(status == COMMON_PARAMS_FIT_STATUS_FAILURE
                                      ? LLAMA_DART_FIT_STATUS_FAILURE
                                      : LLAMA_DART_FIT_STATUS_ERROR);
    }
    if (report != nullptr) {
      *report = llama_dart_fit_measure_placement(path_model, fitted_model,
                                                  fitted_context);
    }
    *mparams = fitted_model;
    *cparams = fitted_context;
    return static_cast<int32_t>(LLAMA_DART_FIT_STATUS_SUCCESS);
  });
}

LLAMADART_API struct mtmd_context *llama_dart_mtmd_init_from_file(
    const char *mmproj_fname, const struct llama_model *text_model,
    const struct mtmd_context_params *ctx_params) {
  return llama_dart_barrier<mtmd_context *>(
      nullptr, [mmproj_fname, text_model, ctx_params]() -> mtmd_context * {
        if (ctx_params == nullptr) {
          return nullptr;
        }
        llama_dart_exit_creating_call call(nullptr, const_cast<llama_model *>(text_model));
        const llama_dart_log_path log_path(mmproj_fname);
        return llama_dart_exit_track_created(
            mtmd_init_from_file(mmproj_fname, text_model, *ctx_params),
            llama_dart_exit_free_mtmd, LLAMA_DART_EXIT_STAGE_MODEL_USER);
      });
}

static int32_t llama_dart_evaluate_token_batch(llama_context *ctx,
                                               const llama_batch &batch,
                                               llama_process_type type) {
  llama_dart_token_batch_rejection rejection;
  const int32_t status =
      llama_dart_process_token_batch(ctx, batch, type, rejection);
  if (rejection.field != nullptr) {
    LOG_ERR("%s: rejected token batch entry %d: invalid %s\n", __func__,
            rejection.entry, rejection.field);
  }
  return status;
}

LLAMADART_API int32_t llama_dart_decode(struct llama_context *ctx,
                                        struct llama_batch batch) {
  return llama_dart_exit_evaluate(ctx, [ctx, &batch] {
    return llama_dart_is_token_batch(batch)
               ? llama_dart_evaluate_token_batch(ctx, batch,
                                                 LLAMA_PROCESS_TYPE_DECODE)
               : llama_decode(ctx, batch);
  });
}

LLAMADART_API struct llama_batch_ext *
llama_dart_batch_ext_init(struct llama_context *ctx) {
  return llama_dart_barrier<llama_batch_ext *>(nullptr, [ctx] {
    llama_dart_exit_call call;
    return llama_batch_ext_init(ctx);
  });
}

static_assert(static_cast<int>(LLAMA_DART_POOL_SPAN_TYPE_DEFAULT) ==
              static_cast<int>(LLAMA_POOL_SPAN_TYPE_DEFAULT));
static_assert(static_cast<int>(LLAMA_DART_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL) ==
              static_cast<int>(LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL));
static_assert(static_cast<int>(LLAMA_DART_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE) ==
              static_cast<int>(LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE));
static_assert(static_cast<int>(LLAMA_DART_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE) ==
              static_cast<int>(LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE));
static_assert(static_cast<int>(LLAMA_DART_POOL_SPAN_TYPE_DECISION_OPTION) ==
              static_cast<int>(LLAMA_POOL_SPAN_TYPE_DECISION_OPTION));

LLAMADART_API bool llama_dart_batch_ext_set_pool_span(
    struct llama_batch_ext *batch, int32_t idx, int32_t span) {
  return llama_dart_barrier(false, [=] {
    return batch != nullptr && llama_batch_ext_set_pool_span(batch, idx, span);
  });
}

#if defined(LLAMADART_TESTING)
static void (*g_test_pool_span_type_hook)() = nullptr;

extern "C" LLAMADART_API void llama_dart_test_set_pool_span_type_hook(
    void (*hook)()) {
  g_test_pool_span_type_hook = hook;
}
#endif

LLAMADART_API bool llama_dart_batch_ext_set_pool_span_type(
    struct llama_batch_ext *batch, int32_t span, int32_t type) {
  return llama_dart_barrier(false, [=] {
    if (batch == nullptr || type < LLAMA_DART_POOL_SPAN_TYPE_DEFAULT ||
        type > LLAMA_DART_POOL_SPAN_TYPE_DECISION_OPTION) {
      return false;
    }
#if defined(LLAMADART_TESTING)
    if (g_test_pool_span_type_hook != nullptr) {
      g_test_pool_span_type_hook();
    }
#endif
    return llama_batch_ext_set_pool_span_type(
        batch, span, static_cast<llama_pool_span_type>(type));
  });
}

LLAMADART_API uint32_t llama_dart_context_n_spans_max(
    const struct llama_context *ctx) {
  return llama_dart_barrier<uint32_t>(0, [ctx] {
    llama_dart_exit_call call;
    return ctx == nullptr ? uint32_t{0} : llama_n_spans_max(ctx);
  });
}

LLAMADART_API int32_t llama_dart_get_pool_span_score(
    struct llama_context *ctx, int32_t span, float *out_score) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_STATUS_EXCEPTION, [=] {
    llama_dart_exit_work_call call;
    if (ctx == nullptr || out_score == nullptr || span < 0) {
      return LLAMA_DART_POOL_SPAN_SCORE_STATUS_INVALID_ARGUMENT;
    }
    // At this llama.cpp pin, NONE pooling leaves only scalar decision-head
    // span rows. Model width alone need not describe the stored row.
    if (llama_model_n_embd_out(llama_get_model(ctx)) != 1 ||
        llama_pooling_type(ctx) != LLAMA_POOLING_TYPE_NONE) {
      return LLAMA_DART_POOL_SPAN_SCORE_STATUS_UNSUPPORTED;
    }
    const float *score =
        span == 0 ? nullptr : llama_get_embeddings_pool_span(ctx, span);
    if (score == nullptr) {
      return LLAMA_DART_POOL_SPAN_SCORE_STATUS_MISSING;
    }
    *out_score = *score;
    return LLAMA_DART_POOL_SPAN_SCORE_STATUS_OK;
  });
}

LLAMADART_API int32_t llama_dart_process(struct llama_context *ctx,
                                         int32_t type,
                                         struct llama_batch_ext *batch) {
  if (type != LLAMA_DART_PROCESS_TYPE_DECODE) {
    return llama_dart_barrier<int32_t>(LLAMA_DART_STATUS_EXCEPTION, [] {
      llama_dart_exit_call call;
      return LLAMA_DART_PROCESS_STATUS_UNSUPPORTED_TYPE;
    });
  }
  static_assert(static_cast<int>(LLAMA_PROCESS_TYPE_DECODE) ==
                static_cast<int>(LLAMA_DART_PROCESS_TYPE_DECODE));
  return llama_dart_exit_evaluate(ctx, [ctx, batch] {
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
  });
}

LLAMADART_API int32_t llama_dart_encode(struct llama_context *ctx,
                                        struct llama_batch batch) {
  return llama_dart_exit_evaluate(ctx, [ctx, &batch] {
    return llama_dart_is_token_batch(batch)
               ? llama_dart_evaluate_token_batch(ctx, batch,
                                                 LLAMA_PROCESS_TYPE_ENCODE)
               : llama_encode(ctx, batch);
  });
}

LLAMADART_API void llama_dart_synchronize(struct llama_context *ctx) {
  llama_dart_void_barrier([ctx] {
    llama_dart_exit_work_call call;
    llama_synchronize(ctx);
  });
}

// llama_sampler_sample as of llama.cpp b1b770d9, except that it checks the
// selection before accepting it. A chain that leaves every candidate at -inf
// can still select one, and a grammar sampler that accepts an end-of-generation
// token it has not finished with ends the process in GGML_ABORT, which no
// exception barrier catches. Throws, so the barrier records the failure.
static llama_token llama_dart_sample_candidates_checked(
    struct llama_sampler *smpl, llama_token_data_array &array) {
  llama_sampler_apply(smpl, &array);

  if (array.selected < 0 ||
      array.selected >= static_cast<int64_t>(array.size)) {
    throw std::runtime_error("The sampler selected no candidate");
  }
  const llama_token_data &selected = array.data[array.selected];
  if (!std::isfinite(selected.logit)) {
    throw std::runtime_error(
        "The sampler selected a candidate with a non-finite logit");
  }
  llama_sampler_accept(smpl, selected.id);
  return selected.id;
}

static llama_token llama_dart_sample_checked(struct llama_sampler *smpl,
                                             struct llama_context *ctx,
                                             int32_t idx) {
  const llama_token backend_token = llama_get_sampled_token_ith(ctx, idx);
  if (backend_token != LLAMA_TOKEN_NULL) {
    llama_sampler_accept(smpl, backend_token);
    return backend_token;
  }

  const float *sampled_probs = llama_get_sampled_probs_ith(ctx, idx);
  const float *sampled_logits = llama_get_sampled_logits_ith(ctx, idx);
  const llama_token *sampled_ids = llama_get_sampled_candidates_ith(ctx, idx);

  std::vector<llama_token_data> candidates;
  if (sampled_probs != nullptr) {
    const uint32_t count = llama_get_sampled_probs_count_ith(ctx, idx);
    candidates.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
      candidates[i] =
          llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
    }
  } else if (sampled_logits != nullptr) {
    const uint32_t count = llama_get_sampled_logits_count_ith(ctx, idx);
    candidates.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
      candidates[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
    }
  } else {
    const float *logits = llama_get_logits_ith(ctx, idx);
    if (logits == nullptr) {
      throw std::runtime_error("No logits are available to sample from");
    }
    const llama_vocab *vocab = llama_model_get_vocab(llama_get_model(ctx));
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    candidates.resize(static_cast<size_t>(n_vocab));
    for (llama_token id = 0; id < n_vocab; ++id) {
      candidates[id] = llama_token_data{id, logits[id], 0.0f};
    }
  }

  llama_token_data_array array = {
      /* .data       = */ candidates.data(),
      /* .size       = */ candidates.size(),
      /* .selected   = */ -1,
      /* .sorted     = */ false,
  };
  return llama_dart_sample_candidates_checked(smpl, array);
}

#if defined(LLAMADART_TESTING)
extern "C" llama_token llama_dart_test_sample_candidates(
    struct llama_sampler *sampler, struct llama_token_data_array *candidates) {
  return llama_dart_barrier<llama_token>(LLAMA_TOKEN_NULL, [=] {
    llama_dart_exit_call call;
    return llama_dart_sample_candidates_checked(sampler, *candidates);
  });
}
#endif

LLAMADART_API llama_token llama_dart_sampler_sample(struct llama_sampler *smpl,
                                                    struct llama_context *ctx,
                                                    int32_t idx) {
  return llama_dart_barrier<llama_token>(LLAMA_TOKEN_NULL, [smpl, ctx, idx] {
    llama_dart_exit_work_call call;
    return llama_dart_sample_checked(smpl, ctx, idx);
  });
}

LLAMADART_API bool llama_dart_sampler_accept(struct llama_sampler *smpl,
                                             llama_token token) {
  return llama_dart_barrier(false, [smpl, token] {
    llama_dart_exit_call call;
    llama_sampler_accept(smpl, token);
    return true;
  });
}

LLAMADART_API struct llama_sampler *
llama_dart_sampler_init_grammar_lazy_patterns(
    const struct llama_vocab *vocab, const char *grammar_str,
    const char *grammar_root, const char **trigger_patterns,
    size_t num_trigger_patterns, const llama_token *trigger_tokens,
    size_t num_trigger_tokens) {
  return llama_dart_barrier<llama_sampler *>(nullptr, [=] {
    llama_dart_exit_call call;
    return llama_sampler_init_grammar_lazy_patterns(
        vocab, grammar_str, grammar_root, trigger_patterns,
        num_trigger_patterns, trigger_tokens, num_trigger_tokens);
  });
}

static constexpr int32_t llama_dart_grammar_top_k_max = 64;

struct llama_dart_grammar_top_k {
  llama_sampler *grammar;
  size_t k;
};

static bool llama_dart_grammar_top_k_survives(
    const llama_dart_grammar_top_k &context,
    const llama_token_data_array &candidates) {
  const size_t k = context.k;
  if (candidates.size <= k) {
    return false;
  }

  // Keep one extra candidate to detect ties at the cutoff without touching
  // the array the real top-k or the full grammar fallback will receive.
  std::array<llama_token_data, llama_dart_grammar_top_k_max + 1> shortlist;
  const auto higher_logit = [](const llama_token_data &a,
                              const llama_token_data &b) {
    return a.logit > b.logit;
  };
  const float infinity = std::numeric_limits<float>::infinity();
  auto *const begin = shortlist.data();
  auto *const end = begin + k + 1;
  for (size_t i = 0; i <= k; ++i) {
    if (!(candidates.data[i].logit < infinity)) {
      return false;
    }
    shortlist[i] = candidates.data[i];
  }
  std::make_heap(begin, end, higher_logit);
  for (size_t i = k + 1; i < candidates.size; ++i) {
    const auto &candidate = candidates.data[i];
    if (!(candidate.logit < infinity)) {
      return false;
    }
    if (higher_logit(candidate, shortlist.front())) {
      std::pop_heap(begin, end, higher_logit);
      shortlist[k] = candidate;
      std::push_heap(begin, end, higher_logit);
    }
  }
  std::sort_heap(begin, end, higher_logit);

  for (size_t i = 0; i < k; ++i) {
    if (!higher_logit(shortlist[i], shortlist[i + 1])) {
      return false;
    }
    // Upstream top-k retains the prefix verbatim if sorted is already set.
    if (candidates.sorted &&
        shortlist[i].logit != candidates.data[i].logit) {
      return false;
    }
  }

  llama_token_data_array probe{begin, k, -1, true};
  llama_sampler_apply(context.grammar, &probe);
  return std::all_of(begin, begin + k, [](const llama_token_data &candidate) {
    return std::isfinite(candidate.logit);
  });
}

static llama_sampler *llama_dart_grammar_top_k_wrap(llama_sampler *grammar,
                                                  size_t k);

static llama_sampler_i llama_dart_grammar_top_k_interface = [] {
  llama_sampler_i callbacks{};
  callbacks.name = [](const llama_sampler *) { return "llamadart-grammar-top-k"; };
  callbacks.accept = [](llama_sampler *sampler, llama_token token) {
    auto *context = static_cast<llama_dart_grammar_top_k *>(sampler->ctx);
    llama_sampler_accept(context->grammar, token);
  };
  callbacks.apply = [](llama_sampler *sampler,
                       llama_token_data_array *candidates) {
    const auto &context = *static_cast<llama_dart_grammar_top_k *>(sampler->ctx);
    if (!llama_dart_grammar_top_k_survives(context, *candidates)) {
      llama_sampler_apply(context.grammar, candidates);
    }
  };
  callbacks.reset = [](llama_sampler *sampler) {
    auto *context = static_cast<llama_dart_grammar_top_k *>(sampler->ctx);
    llama_sampler_reset(context->grammar);
  };
  callbacks.clone = [](const llama_sampler *sampler) -> llama_sampler * {
    const auto &context =
        *static_cast<const llama_dart_grammar_top_k *>(sampler->ctx);
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> grammar(
        llama_sampler_clone(context.grammar), llama_sampler_free);
    if (!grammar) {
      return nullptr;
    }
    auto *result = llama_dart_grammar_top_k_wrap(grammar.get(), context.k);
    if (result != nullptr) {
      grammar.release();
    }
    return result;
  };
  callbacks.free = [](llama_sampler *sampler) {
    auto *context = static_cast<llama_dart_grammar_top_k *>(sampler->ctx);
    llama_sampler_free(context->grammar);
    delete context;
  };
  return callbacks;
}();

#if defined(LLAMADART_TESTING)
static void (*g_test_grammar_top_k_init_hook)() = nullptr;

extern "C" void llama_dart_test_set_grammar_top_k_init_hook(void (*hook)()) {
  g_test_grammar_top_k_init_hook = hook;
}
#endif

static llama_sampler *llama_dart_grammar_top_k_wrap(llama_sampler *grammar,
                                                  size_t k) {
  auto context = std::make_unique<llama_dart_grammar_top_k>(
      llama_dart_grammar_top_k{grammar, k});
#if defined(LLAMADART_TESTING)
  if (g_test_grammar_top_k_init_hook != nullptr) {
    g_test_grammar_top_k_init_hook();
  }
#endif
  auto *result =
      llama_sampler_init(&llama_dart_grammar_top_k_interface, context.get());
  if (result != nullptr) {
    context.release();
  }
  return result;
}

LLAMADART_API struct llama_sampler *llama_dart_sampler_init_grammar_top_k(
    struct llama_sampler *grammar, int32_t top_k) {
  return llama_dart_barrier<llama_sampler *>(nullptr, [=] {
    llama_dart_exit_call call;
    if (grammar == nullptr || top_k < 1 || top_k > llama_dart_grammar_top_k_max) {
      throw std::invalid_argument("Strict grammar and top-k in [1, 64] required");
    }
    return llama_dart_grammar_top_k_wrap(grammar, static_cast<size_t>(top_k));
  });
}

static constexpr size_t grammar_probe_first = 256;
static constexpr size_t grammar_probe_second = 1024;
static constexpr size_t grammar_latch_probe = 64;

struct llama_dart_grammar_top_k_p {
  llama_sampler *grammar;
  size_t k;
  float top_p;
  float min_p;
  size_t min_keep;
  // Set for a lazy grammar until a probe sees it reject a token. It only
  // chooses the cheaper of two exact paths.
  bool awaiting_trigger;
  bool lazy;
  std::array<const llama_token_data *, grammar_probe_second + 1> ranked;
  std::array<llama_token_data, grammar_probe_second> probed;
  std::array<llama_token_data, grammar_probe_second> valid;
  std::array<const llama_token_data *, grammar_probe_second> valid_source;
};

static bool grammar_higher_rank(const llama_token_data *a,
                                const llama_token_data *b) {
  // Both stages must choose identical tokens within a tied first prefix.
  return a->logit == b->logit ? a < b : a->logit > b->logit;
}

static void grammar_rank_prefix(llama_dart_grammar_top_k_p &context,
                                const llama_token_data_array &candidates,
                                size_t count) {
  auto *const begin = context.ranked.data();
  auto *const end = begin + count;
  for (size_t i = 0; i < count; ++i) {
    begin[i] = candidates.data + i;
  }
  if (candidates.sorted) {
    return;
  }
  std::make_heap(begin, end, grammar_higher_rank);
  for (size_t i = count; i < candidates.size; ++i) {
    const auto *candidate = candidates.data + i;
    if (candidate->logit > begin[0]->logit) {
      std::pop_heap(begin, end, grammar_higher_rank);
      end[-1] = candidate;
      std::push_heap(begin, end, grammar_higher_rank);
    }
  }
  std::sort_heap(begin, end, grammar_higher_rank);
}

static bool grammar_unique_prefix(const llama_token_data *valid, size_t count,
                                  size_t kept) {
  for (size_t i = 1; i < kept; ++i) {
    if (valid[i - 1].logit <= valid[i].logit) {
      return false;
    }
  }
  return kept == count || valid[kept - 1].logit > valid[kept].logit;
}

static void grammar_use_prefix(llama_token_data_array &candidates,
                               const llama_token_data *data, size_t count) {
  std::copy_n(data, count, candidates.data);
  candidates.size = count;
  candidates.sorted = true;
}

static bool grammar_certify_top_k(const llama_dart_grammar_top_k_p &context,
                                  const llama_token_data_array &candidates,
                                  size_t count, float cutoff) {
  const size_t k = context.k;
  if (k == 0 || count < k || context.valid[k - 1].logit <= cutoff ||
      !grammar_unique_prefix(context.valid.data(), count, k)) {
    return false;
  }
  // A preceding sampler can mark the array sorted. Grammar leaves that flag
  // set, even when it masks a token above the cutoff.
  return !candidates.sorted ||
         std::equal(context.valid.begin(), context.valid.begin() + k,
                    candidates.data, [](const auto &a, const auto &b) {
                      return a.id == b.id && a.logit == b.logit;
                    });
}

static bool grammar_certify_top_p(const llama_dart_grammar_top_k_p &context,
                                  size_t count, size_t tail, float cutoff) {
  const auto *valid = context.valid.data();
  const float max_logit = valid[0].logit;
  std::array<float, grammar_probe_second> weights;
  double head_sum = 0.0;
  for (size_t i = 0; i < count; ++i) {
    weights[i] = expf(valid[i].logit - max_logit);
    head_sum += weights[i];
  }

  // Bound the sum for both candidate orders, including the unsorted K=0
  // path. Each float addition has relative error <= epsilon/2. For the
  // admitted lengths, n*epsilon bounds the total error in either direction,
  // with room for the double sum and conversion of the endpoints to float.
  static_assert(std::numeric_limits<float>::is_iec559);
  constexpr double epsilon = std::numeric_limits<float>::epsilon();
  const double addition_error = (count + tail + 2) * epsilon;
  if (addition_error >= 0.125 || std::fegetround() != FE_TONEAREST) {
    return false;
  }
  // The rounded logit subtraction is monotone. Allow a factor of two and a
  // subnormal unit for libm expf rounding, including at underflow.
  const float tail_delta = cutoff - max_logit;
  const double tail_weight =
      std::isinf(tail_delta)
          ? 0.0
          : std::min(1.0, 2.0 * expf(tail_delta) +
                              std::numeric_limits<float>::denorm_min());
  const float lower = static_cast<float>(head_sum * (1.0 - addition_error));
  const float upper = static_cast<float>((head_sum + tail * tail_weight) *
                                         (1.0 + addition_error));

  float cumulative_lower = 0.0f;
  float cumulative_upper = 0.0f;
  for (size_t i = 0; i < count; ++i) {
    const float preceding_upper = cumulative_upper;
    cumulative_lower += weights[i] / upper;
    cumulative_upper += weights[i] / lower;
    const size_t kept = i + 1;
    if (kept >= context.min_keep && cumulative_lower >= context.top_p) {
      return (kept == context.min_keep || preceding_upper < context.top_p) &&
             grammar_unique_prefix(valid, count, kept);
    }
  }
  return false;
}

static bool grammar_certify_min_p(const llama_dart_grammar_top_k_p &context,
                                  size_t count, float cutoff) {
  // Without top-k, unsorted min-p preserves the original token order.
  if (context.k == 0 || context.min_p == 0.0f) {
    return false;
  }
  const float threshold = context.valid[0].logit + logf(context.min_p);
  if (cutoff >= threshold) {
    return false;
  }
  size_t kept = 0;
  while (kept < count && context.valid[kept].logit >= threshold) {
    ++kept;
  }
  return kept >= context.min_keep &&
         grammar_unique_prefix(context.valid.data(), count, kept);
}

// Upstream's min-p keeps the survivors of an unsorted array in its order, and
// which tokens survive does not depend on ties.
static bool
grammar_certify_min_p_unsorted(llama_dart_grammar_top_k_p &context,
                               llama_token_data_array &candidates,
                               size_t count, float cutoff) {
  if (count == 0) {
    return false;
  }
  const float threshold = context.valid[0].logit + logf(context.min_p);
  if (!(cutoff < threshold)) {
    return false;
  }
  size_t kept = 0;
  while (kept < count && context.valid[kept].logit >= threshold) {
    ++kept;
  }
  if (kept < context.min_keep) {
    return false;
  }
  auto *const source = context.valid_source.data();
  std::sort(source, source + kept);
  // Forward in place: the i-th source is at or after data + i.
  for (size_t i = 0; i < kept; ++i) {
    candidates.data[i] = *source[i];
  }
  candidates.size = kept;
  return true;
}

static bool grammar_probe_prefix(llama_dart_grammar_top_k_p &context,
                                 llama_token_data_array &candidates,
                                 size_t start, size_t end) {
  grammar_rank_prefix(context, candidates, end + 1);
  for (size_t i = start; i < end; ++i) {
    context.probed[i] = *context.ranked[i];
  }
  llama_token_data_array probe{context.probed.data() + start, end - start, -1,
                               true};
  llama_sampler_apply(context.grammar, &probe);

  size_t count = 0;
  for (size_t i = 0; i < end; ++i) {
    if (std::isfinite(context.probed[i].logit)) {
      context.valid_source[count] = context.ranked[i];
      context.valid[count++] = context.probed[i];
    }
  }
  const float cutoff = context.ranked[end]->logit;
  if (grammar_certify_top_k(context, candidates, count, cutoff)) {
    grammar_use_prefix(candidates, context.valid.data(), context.k);
    return true;
  }

  if (candidates.sorted || (context.k != 0 && count >= context.k)) {
    return false;
  }
  if (context.k == 0 && context.top_p >= 1.0f) {
    return grammar_certify_min_p_unsorted(context, candidates, count, cutoff);
  }
  size_t tail = candidates.size - end;
  // Tied probed tokens cannot be placed ahead of their unseen peers. Count
  // their weight in the unknown tail even though grammar already ran on them.
  while (count != 0 && context.valid[count - 1].logit <= cutoff) {
    --count;
    ++tail;
  }
  if (count < context.min_keep) {
    return false;
  }
  if (context.k != 0) {
    tail = std::min(tail, context.k - count);
  }
  const bool certified =
      context.top_p < 1.0f ? grammar_certify_top_p(context, count, tail, cutoff)
                           : grammar_certify_min_p(context, count, cutoff);
  if (certified) {
    grammar_use_prefix(candidates, context.valid.data(), count);
  }
  return certified;
}

static bool grammar_progressive_probe(llama_dart_grammar_top_k_p &context,
                                      llama_token_data_array &candidates) {
  // Without a filter the output is every legal token, and min-p alone takes
  // another path for a sorted array.
  if (candidates.size <= 1 ||
      candidates.size >
          static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      candidates.selected != -1 || context.k >= grammar_probe_second ||
      (context.k == 0 && context.top_p >= 1.0f &&
       (context.min_p == 0.0f || candidates.sorted))) {
    return false;
  }
  const auto infinity = std::numeric_limits<float>::infinity();
  // Top-p without top-k, and top-k above 128, can bucket logits using
  // int(6.4*x + 64). Their result matches the certified prefix because every
  // certificate needs strictly ordered logits.
  constexpr float max_bucket_logit =
      static_cast<float>(std::numeric_limits<int32_t>::max()) / 8.0f;
  const bool single = context.k == 1 && context.top_p >= 1.0f &&
                      context.min_p == 0.0f && context.min_keep == 1;
  const llama_token_data *best = candidates.data;
  float second = -infinity;
  for (size_t i = 0; i < candidates.size; ++i) {
    const auto *candidate = candidates.data + i;
    if (!(candidate->logit < infinity) ||
        ((context.k == 0 || context.k > 128) &&
         candidate->logit > max_bucket_logit) ||
        (candidates.sorted && i != 0 &&
         candidate[-1].logit < candidate->logit)) {
      return false;
    }
    if (single && i != 0) {
      if (candidate->logit > best->logit) {
        second = best->logit;
        best = candidate;
      } else {
        second = std::max(second, candidate->logit);
      }
    }
  }
  if (single && best->logit > second) {
    llama_token_data token = *best;
    llama_token_data_array probe{&token, 1, -1, true};
    llama_sampler_apply(context.grammar, &probe);
    if (std::isfinite(token.logit)) {
      grammar_use_prefix(candidates, &token, 1);
      return true;
    }
  }
  if (candidates.size <= grammar_probe_first) {
    return false;
  }
  return grammar_probe_prefix(context, candidates, 0, grammar_probe_first) ||
         (candidates.size > grammar_probe_second &&
          grammar_probe_prefix(context, candidates, grammar_probe_first,
                               grammar_probe_second));
}

// A lazy grammar masks nothing before its trigger, where every certificate
// would cost a probe on top of a full apply that returns at once.
static bool grammar_still_awaiting(const llama_dart_grammar_top_k_p &context,
                                   const llama_token_data_array &candidates) {
  std::array<llama_token_data, grammar_latch_probe> head;
  size_t count = 0;
  const size_t end = std::min(candidates.size, grammar_probe_first);
  for (size_t i = 0; i < end && count < head.size(); ++i) {
    if (std::isfinite(candidates.data[i].logit)) {
      head[count++] = candidates.data[i];
    }
  }
  llama_token_data_array probe{head.data(), count, -1, false};
  llama_sampler_apply(context.grammar, &probe);
  return std::all_of(head.begin(), head.begin() + count,
                     [](const llama_token_data &token) {
                       return std::isfinite(token.logit);
                     });
}

static llama_sampler *llama_dart_grammar_top_k_p_wrap(llama_sampler *grammar,
                                                      size_t k, float top_p,
                                                      float min_p,
                                                      size_t min_keep,
                                                      bool lazy,
                                                      bool awaiting_trigger);

static llama_sampler_i llama_dart_grammar_top_k_p_interface = [] {
  llama_sampler_i callbacks{};
  callbacks.name = [](const llama_sampler *sampler) {
    return static_cast<const llama_dart_grammar_top_k_p *>(sampler->ctx)->lazy
               ? "llamadart-grammar-lazy-top-k-p"
               : "llamadart-grammar-top-k-p";
  };
  callbacks.accept = [](llama_sampler *sampler, llama_token token) {
    auto *context = static_cast<llama_dart_grammar_top_k_p *>(sampler->ctx);
    llama_sampler_accept(context->grammar, token);
  };
  callbacks.apply = [](llama_sampler *sampler, llama_token_data_array *data) {
    auto &context = *static_cast<llama_dart_grammar_top_k_p *>(sampler->ctx);
    if (context.awaiting_trigger) {
      context.awaiting_trigger = grammar_still_awaiting(context, *data);
    }
    if (context.awaiting_trigger ||
        !grammar_progressive_probe(context, *data)) {
      llama_sampler_apply(context.grammar, data);
    }
  };
  callbacks.reset = [](llama_sampler *sampler) {
    auto *context = static_cast<llama_dart_grammar_top_k_p *>(sampler->ctx);
    llama_sampler_reset(context->grammar);
    context->awaiting_trigger = context->lazy;
  };
  callbacks.clone = [](const llama_sampler *sampler) -> llama_sampler * {
    const auto &context =
        *static_cast<const llama_dart_grammar_top_k_p *>(sampler->ctx);
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> grammar(
        llama_sampler_clone(context.grammar), llama_sampler_free);
    if (!grammar) {
      return nullptr;
    }
    auto *result = llama_dart_grammar_top_k_p_wrap(
        grammar.get(), context.k, context.top_p, context.min_p,
        context.min_keep, context.lazy, context.awaiting_trigger);
    if (result != nullptr) {
      grammar.release();
    }
    return result;
  };
  callbacks.free = [](llama_sampler *sampler) {
    auto *context = static_cast<llama_dart_grammar_top_k_p *>(sampler->ctx);
    llama_sampler_free(context->grammar);
    delete context;
  };
  return callbacks;
}();

#if defined(LLAMADART_TESTING)
static void (*g_test_grammar_top_k_p_init_hook)() = nullptr;

extern "C" void llama_dart_test_set_grammar_top_k_p_init_hook(void (*hook)()) {
  g_test_grammar_top_k_p_init_hook = hook;
}
#endif

static llama_sampler *llama_dart_grammar_top_k_p_wrap(llama_sampler *grammar,
                                                      size_t k, float top_p,
                                                      float min_p,
                                                      size_t min_keep,
                                                      bool lazy,
                                                      bool awaiting_trigger) {
  auto context =
      std::make_unique<llama_dart_grammar_top_k_p>(llama_dart_grammar_top_k_p{
          grammar, k, top_p, min_p, min_keep, awaiting_trigger, lazy, {}, {},
          {}, {}});
#if defined(LLAMADART_TESTING)
  if (g_test_grammar_top_k_p_init_hook != nullptr) {
    g_test_grammar_top_k_p_init_hook();
  }
#endif
  auto *result =
      llama_sampler_init(&llama_dart_grammar_top_k_p_interface, context.get());
  if (result != nullptr) {
    context.release();
  }
  return result;
}

static llama_sampler *
llama_dart_grammar_top_k_p_init(llama_sampler *grammar, int32_t top_k,
                                float top_p, float min_p, size_t min_keep,
                                bool lazy) {
  return llama_dart_barrier<llama_sampler *>(nullptr, [=] {
    llama_dart_exit_call call;
    if (grammar == nullptr || top_k < 0 || !(top_p > 0.0f && top_p <= 1.0f) ||
        !(min_p >= 0.0f && min_p <= 1.0f) || min_keep == 0) {
      throw std::invalid_argument(
          "Grammar and valid top-k, top-p, min-p and min-keep required");
    }
    return llama_dart_grammar_top_k_p_wrap(grammar, static_cast<size_t>(top_k),
                                           top_p, min_p, min_keep, lazy, lazy);
  });
}

LLAMADART_API struct llama_sampler *
llama_dart_sampler_init_grammar_top_k_p(struct llama_sampler *grammar,
                                        int32_t top_k, float top_p, float min_p,
                                        size_t min_keep) {
  return llama_dart_grammar_top_k_p_init(grammar, top_k, top_p, min_p,
                                         min_keep, false);
}

LLAMADART_API struct llama_sampler *
llama_dart_sampler_init_grammar_lazy_top_k_p(struct llama_sampler *grammar,
                                             int32_t top_k, float top_p,
                                             float min_p, size_t min_keep) {
  return llama_dart_grammar_top_k_p_init(grammar, top_k, top_p, min_p,
                                         min_keep, true);
}

LLAMADART_API struct llama_sampler *llama_dart_sampler_init_dry(
    const struct llama_vocab *vocab, float dry_multiplier, float dry_base,
    int32_t dry_allowed_length, int32_t dry_penalty_last_n,
    const char **seq_breakers, size_t num_breakers) {
  return llama_dart_barrier<llama_sampler *>(nullptr, [=] {
    llama_dart_exit_call call;
    return llama_sampler_init_dry(vocab, dry_multiplier, dry_base,
                                  dry_allowed_length, dry_penalty_last_n,
                                  seq_breakers, num_breakers);
  });
}

#if defined(LLAMADART_TESTING)
static void (*g_test_model_eog_tokens_hook)() = nullptr;

extern "C" void llama_dart_test_set_model_eog_tokens_hook(void (*hook)()) {
  g_test_model_eog_tokens_hook = hook;
}
#endif

LLAMADART_API int32_t llama_dart_model_get_eog_tokens(
    const struct llama_model *model, int32_t *out_vocab_size,
    llama_token *out_tokens, int32_t out_capacity) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_STATUS_EXCEPTION, [=] {
    llama_dart_exit_call call;
    if (model == nullptr) {
      return int32_t{-1};
    }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    if (vocab == nullptr) {
      return int32_t{-1};
    }
    return llama_dart_collect_eog_tokens(
        llama_vocab_n_tokens(vocab),
        [vocab](llama_token token) {
#if defined(LLAMADART_TESTING)
          if (token == 0 && g_test_model_eog_tokens_hook != nullptr) {
            g_test_model_eog_tokens_hook();
          }
#endif
          return llama_vocab_is_eog(vocab, token);
        },
        out_vocab_size, out_tokens, out_capacity);
  });
}

LLAMADART_API int32_t llama_dart_model_decision_label_count(
    const struct llama_model *model) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_STATUS_EXCEPTION, [model] {
    llama_dart_exit_call call;
    if (model == nullptr) {
      return int32_t{-1};
    }
    int32_t count = 0;
    while (llama_model_decision_label(model, static_cast<uint32_t>(count)) !=
           nullptr) {
      if (count == std::numeric_limits<int32_t>::max()) {
        return int32_t{-1};
      }
      ++count;
    }
    return count;
  });
}

LLAMADART_API int32_t llama_dart_model_decision_label(
    const struct llama_model *model, uint32_t index, char *out_buf,
    int32_t out_capacity) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_STATUS_EXCEPTION, [=] {
    llama_dart_exit_call call;
    if (model == nullptr || out_capacity < 0 ||
        (out_buf == nullptr && out_capacity > 0)) {
      return int32_t{-1};
    }
    const char *label = llama_model_decision_label(model, index);
    if (label == nullptr) {
      return int32_t{-1};
    }
    const size_t length = std::strlen(label);
    if (length > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      return int32_t{-1};
    }
    if (out_capacity > 0) {
      const size_t copied =
          std::min(length, static_cast<size_t>(out_capacity - 1));
      std::memcpy(out_buf, label, copied);
      out_buf[copied] = '\0';
    }
    return static_cast<int32_t>(length);
  });
}

LLAMADART_API int32_t llama_dart_tokenize(const struct llama_vocab *vocab,
                                          const char *text, int32_t text_len,
                                          llama_token *tokens,
                                          int32_t n_tokens_max,
                                          bool add_special,
                                          bool parse_special) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_STATUS_EXCEPTION, [=] {
    llama_dart_exit_call call;
    return llama_tokenize(vocab, text, text_len, tokens, n_tokens_max,
                          add_special, parse_special);
  });
}

LLAMADART_API int32_t llama_dart_token_to_piece(const struct llama_vocab *vocab,
                                                llama_token token, char *buf,
                                                int32_t length, int32_t lstrip,
                                                bool special) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_STATUS_EXCEPTION, [=] {
    llama_dart_exit_call call;
    return llama_token_to_piece(vocab, token, buf, length, lstrip, special);
  });
}

LLAMADART_API bool llama_dart_memory_clear(llama_memory_t mem, bool data) {
  return llama_dart_barrier(false, [mem, data] {
    llama_dart_exit_work_call call;
    llama_memory_clear(mem, data);
    return true;
  });
}

LLAMADART_API bool llama_dart_state_save_file(struct llama_context *ctx,
                                              const char *path_session,
                                              const llama_token *tokens,
                                              size_t n_token_count) {
  return llama_dart_barrier(false, [=] {
    llama_dart_exit_work_call call;
    const llama_dart_log_path log_path(path_session);
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
  });
}

LLAMADART_API bool llama_dart_state_load_file(struct llama_context *ctx,
                                              const char *path_session,
                                              llama_token *tokens_out,
                                              size_t n_token_capacity,
                                              size_t *n_token_count_out) {
  return llama_dart_barrier(false, [=] {
    llama_dart_exit_work_call call;
    const llama_dart_log_path log_path(path_session);
    return llama_state_load_file(ctx, path_session, tokens_out,
                                 n_token_capacity, n_token_count_out);
  });
}

LLAMADART_API size_t llama_dart_state_seq_get_size_ext(
    struct llama_context *ctx, llama_seq_id seq_id, uint32_t flags) {
  return llama_dart_barrier<size_t>(0, [=] {
    llama_dart_exit_work_call call;
    return llama_state_seq_get_size_ext(ctx, seq_id, flags);
  });
}

LLAMADART_API size_t llama_dart_state_seq_get_data_ext(
    struct llama_context *ctx, uint8_t *dst, size_t size, llama_seq_id seq_id,
    uint32_t flags) {
  return llama_dart_barrier<size_t>(0, [=] {
    llama_dart_exit_work_call call;
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, flags);
  });
}

LLAMADART_API size_t llama_dart_state_seq_set_data_ext(
    struct llama_context *ctx, const uint8_t *src, size_t size,
    llama_seq_id dest_seq_id, uint32_t flags) {
  return llama_dart_barrier<size_t>(0, [=] {
    llama_dart_exit_work_call call;
    return llama_state_seq_set_data_ext(ctx, src, size, dest_seq_id, flags);
  });
}

LLAMADART_API struct llama_adapter_lora *
llama_dart_adapter_lora_init(struct llama_model *model,
                             const char *path_lora) {
  return llama_dart_barrier<llama_adapter_lora *>(nullptr, [=] {
    llama_dart_exit_work_call call;
    const llama_dart_log_path log_path(path_lora);
    return llama_adapter_lora_init(model, path_lora);
  });
}

#if defined(LLAMADART_TESTING)
static std::atomic<bool> g_test_fail_control_vector_apply{false};
LLAMADART_API void llama_dart_test_fail_next_control_vector_apply(void) {
  g_test_fail_control_vector_apply.store(true);
}

using control_vector_observer = void (*)(const float *, size_t, int32_t,
                                         int32_t, int32_t, void *);
static thread_local control_vector_observer g_test_control_vector_observer =
    nullptr;
static thread_local void *g_test_control_vector_observer_data = nullptr;

LLAMADART_API void
llama_dart_test_set_control_vector_observer(control_vector_observer observer,
                                            void *user_data) {
  g_test_control_vector_observer = observer;
  g_test_control_vector_observer_data = user_data;
}
#endif

LLAMADART_API uint32_t llama_dart_control_vector_api_version(void) {
  return LLAMA_DART_CONTROL_VECTOR_API_VERSION;
}

static int32_t llama_dart_parse_control_vector_layer(const char *name,
                                                     int32_t n_layer) {
  if (name == nullptr || std::strncmp(name, "direction.", 10) != 0) {
    return -1;
  }
  int64_t layer = 0;
  for (const char *p = name + 10; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') {
      return -1;
    }
    layer = layer * 10 + (*p - '0');
    if (layer > n_layer) {
      return -1;
    }
  }
  return layer > 0 ? static_cast<int32_t>(layer) : -1;
}

static std::vector<float>
llama_dart_load_control_vector_file(const char *path, float strength,
                                    int32_t n_layer, int32_t n_embd,
                                    const std::string &name) {
  const auto unreadable = [&] {
    return std::runtime_error(
        name + " could not be read: not a readable, well-formed GGUF file");
  };
  const auto unloadable = [&] {
    return std::runtime_error(
        name +
        " could not be loaded: the file is unreadable, or a direction "
        "tensor is missing, not 1-D F32, or not for a layer in [1, " +
        std::to_string(n_layer) + "]");
  };

  const auto opened = llama_dart_open_gguf_metadata(path);
  if (!opened.gguf) {
    throw unreadable();
  }
  const auto *gguf = opened.gguf.get();
  const int64_t n_tensors = gguf_get_n_tensors(gguf);
  const uint64_t data_start = gguf_get_data_offset(gguf);
  const uint64_t length = static_cast<uint64_t>(opened.size);
  for (int64_t i = 0; i < n_tensors; ++i) {
    const uint64_t size = gguf_get_tensor_size(gguf, i);
    if (std::strncmp(gguf_get_tensor_name(gguf, i), "direction.", 10) != 0 ||
        gguf_get_tensor_type(gguf, i) != GGML_TYPE_F32 ||
        size > static_cast<uint64_t>(n_embd) * sizeof(float)) {
      throw std::runtime_error(
          name + " has a tensor that is not an F32 direction of at most " +
          std::to_string(n_embd) + " elements");
    }
    const uint64_t offset = gguf_get_tensor_offset(gguf, i);
    if (data_start > length || offset > length - data_start ||
        size > length - data_start - offset) {
      throw std::runtime_error(name +
                               " has tensor data past the end of the file");
    }
  }

  if (n_tensors <= 0) {
    throw unloadable();
  }
  // The pinned loader reads the last tensor's padding with the tensor data.
  const uint64_t alignment = gguf_get_alignment(gguf);
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    throw unloadable();
  }
  const int64_t last = n_tensors - 1;
  const uint64_t last_offset = gguf_get_tensor_offset(gguf, last);
  const uint64_t last_size = gguf_get_tensor_size(gguf, last);
  const uint64_t remainder = last_size % alignment;
  const uint64_t padding = remainder == 0 ? 0 : alignment - remainder;
  if (data_start > length || last_offset > length - data_start ||
      last_size > length - data_start - last_offset ||
      padding > length - data_start - last_offset - last_size) {
    throw unloadable();
  }

  struct tensor_read {
    int32_t layer;
    uint64_t offset;
  };
  std::vector<tensor_read> tensors;
  int32_t max_layer = 0;
  int64_t file_n_embd = -1;
  for (int64_t i = 0; i < n_tensors; ++i) {
    const int32_t layer = llama_dart_parse_control_vector_layer(
        gguf_get_tensor_name(gguf, i), n_layer);
    if (layer < 0) {
      throw unloadable();
    }
    const int64_t *ne = gguf_get_tensor_ne(gguf, i);
    int64_t elements = ne[0];
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
      if (ne[d] > 1) {
        throw unloadable();
      }
      elements *= ne[d];
    }
    if (file_n_embd == -1) {
      file_n_embd = elements;
    } else if (file_n_embd != elements) {
      throw unloadable();
    }
    max_layer = std::max(max_layer, layer);
    tensors.push_back({layer, data_start + gguf_get_tensor_offset(gguf, i)});
  }
  if (file_n_embd != n_embd) {
    throw std::runtime_error(name + " has n_embd " +
                             std::to_string(file_n_embd) + ", the model has " +
                             std::to_string(n_embd));
  }

  // Sum same-layer directions within each file before adding across files.
  std::vector<float> file_data(static_cast<size_t>(n_embd) * max_layer, 0.0f);
  std::vector<float> buffer(static_cast<size_t>(n_embd));
  for (const auto &tensor : tensors) {
    FILE *file = opened.file.get();
    if (!llama_dart_seek_file(file, tensor.offset) ||
        std::fread(buffer.data(), sizeof(float), buffer.size(), file) !=
            buffer.size()) {
      throw unreadable();
    }
    float *dst =
        file_data.data() + static_cast<size_t>(n_embd) * (tensor.layer - 1);
    for (int32_t j = 0; j < n_embd; ++j) {
      dst[j] += buffer[j] * strength;
    }
  }
  return file_data;
}

LLAMADART_API int32_t llama_dart_set_control_vectors(
    struct llama_context *ctx, const struct llama_dart_control_vector *vectors,
    size_t n_vectors, int32_t layer_start, int32_t layer_end) {
  bool applying = false;
  const int32_t status = llama_dart_barrier<int32_t>(
      LLAMA_DART_CONTROL_VECTOR_STATUS_REJECTED, [&]() -> int32_t {
        llama_dart_exit_work_call call;
        if (ctx == nullptr)
          throw std::invalid_argument("context is NULL");
        const auto apply = [&](const float *data, size_t len, int32_t n_embd,
                               int32_t start, int32_t end) {
          applying = true;
#if defined(LLAMADART_TESTING)
          if (g_test_fail_control_vector_apply.exchange(false)) {
            throw std::runtime_error("injected control vector apply failure");
          }
          if (g_test_control_vector_observer) {
            g_test_control_vector_observer(data, len, n_embd, start, end,
                                           g_test_control_vector_observer_data);
          }
#endif
          if (llama_set_adapter_cvec(ctx, data, len, n_embd, start, end) != 0) {
            throw std::runtime_error("llama_set_adapter_cvec failed");
          }
          applying = false;
        };
        if (n_vectors == 0) {
          apply(nullptr, 0, 0, 0, 0);
          return LLAMA_DART_CONTROL_VECTOR_STATUS_OK;
        }
        if (vectors == nullptr)
          throw std::invalid_argument("control vectors are NULL");
        const llama_model *model = llama_get_model(ctx);
        const int32_t n_layer = llama_model_n_layer(model);
        const int32_t n_embd = llama_model_n_embd(model);
        if (n_layer < 2 || n_embd <= 0) {
          throw std::invalid_argument(
              "the model has no layer a control vector can steer");
        }
        const int32_t start = layer_start <= 0 ? 1 : layer_start;
        const int32_t end = layer_end <= 0 ? n_layer : layer_end;
        if (start > end || end > n_layer || start > n_layer - 1) {
          throw std::invalid_argument(
              "control vector layer range [" + std::to_string(start) + ", " +
              std::to_string(end) + "] must lie in [1, " +
              std::to_string(n_layer) + "] and include a layer below " +
              std::to_string(n_layer));
        }
        // Full range: llama.cpp keeps the layers that a shorter buffer omits.
        std::vector<float> data(static_cast<size_t>(n_embd) * n_layer, 0.0f);
        for (size_t i = 0; i < n_vectors; ++i) {
          const std::string name = "control vector " + std::to_string(i + 1);
          if (vectors[i].path == nullptr || vectors[i].path[0] == '\0') {
            throw std::invalid_argument(name + " has no path");
          }
          if (!std::isfinite(vectors[i].strength)) {
            throw std::invalid_argument(name +
                                        " has a strength that is not finite");
          }
          const auto one = llama_dart_load_control_vector_file(
              vectors[i].path, vectors[i].strength, n_layer, n_embd, name);
          for (size_t j = 0; j < one.size(); ++j) {
            data[j] += one[j];
            if (!std::isfinite(data[j])) {
              throw std::runtime_error(name + " makes the sum non-finite");
            }
          }
        }
        apply(data.data(), data.size(), n_embd, start, end);
        return LLAMA_DART_CONTROL_VECTOR_STATUS_OK;
      });
  return applying ? LLAMA_DART_CONTROL_VECTOR_STATUS_CONTEXT_UNUSABLE : status;
}

LLAMADART_API struct mtmd_bitmap *
llama_dart_mtmd_bitmap_init_from_audio(size_t n_samples, const float *data) {
  return llama_dart_barrier<mtmd_bitmap *>(nullptr, [n_samples, data] {
    llama_dart_exit_call call;
    return mtmd_bitmap_init_from_audio(n_samples, data);
  });
}

LLAMADART_API struct mtmd_bitmap *
llama_dart_mtmd_bitmap_init_from_buf(struct mtmd_context *ctx,
                                     const unsigned char *buf, size_t len) {
  return llama_dart_barrier<mtmd_bitmap *>(nullptr, [ctx, buf, len] {
    return llama_dart_load_bitmap([&](llama_dart_bitmap_options options) {
      return llama_dart_bitmap_from_buffer(ctx, buf, len, options);
    });
  });
}

LLAMADART_API struct mtmd_bitmap *
llama_dart_mtmd_bitmap_init_from_file(struct mtmd_context *ctx,
                                      const char *fname) {
  return llama_dart_barrier<mtmd_bitmap *>(nullptr, [ctx, fname] {
    return llama_dart_load_bitmap([&](llama_dart_bitmap_options options) {
      const llama_dart_log_path log_path(fname);
      return llama_dart_bitmap_from_file(ctx, fname, options);
    });
  });
}

LLAMADART_API int32_t llama_dart_mtmd_tokenize(
    const struct mtmd_context *ctx, struct mtmd_input_chunks *output,
    const struct mtmd_input_text *text,
    const struct mtmd_bitmap *const *bitmaps, size_t n_bitmaps) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_STATUS_EXCEPTION, [=] {
    llama_dart_exit_call call;
    return mtmd_tokenize(ctx, output, text, bitmaps, n_bitmaps);
  });
}

LLAMADART_API int32_t
llama_dart_mtmd_encode_chunk(struct mtmd_context *ctx,
                             const struct mtmd_input_chunk *chunk) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_STATUS_EXCEPTION, [=] {
    llama_dart_exit_work_call call(nullptr, ctx, false);
    return mtmd_encode_chunk(ctx, chunk);
  });
}

LLAMADART_API int32_t llama_dart_mtmd_helper_eval_chunks(
    struct mtmd_context *ctx, struct llama_context *lctx,
    const struct mtmd_input_chunks *chunks, llama_pos n_past,
    llama_seq_id seq_id, int32_t n_batch, bool logits_last,
    llama_pos *new_n_past) {
  return llama_dart_exit_evaluate(lctx, [=] {
    return mtmd_helper_eval_chunks(ctx, lctx, chunks, n_past, seq_id, n_batch,
                                   logits_last, new_n_past);
  }, ctx);
}

LLAMADART_API int32_t llama_dart_mtmd_helper_eval_chunk_single(
    struct mtmd_context *ctx, struct llama_context *lctx,
    const struct mtmd_input_chunk *chunk, llama_pos n_past,
    llama_seq_id seq_id, int32_t n_batch, bool logits_last,
    llama_pos *new_n_past) {
  return llama_dart_exit_evaluate(lctx, [=] {
    return mtmd_helper_eval_chunk_single(ctx, lctx, chunk, n_past, seq_id,
                                         n_batch, logits_last, new_n_past);
  }, ctx);
}

LLAMADART_API int32_t llama_dart_mtmd_helper_decode_image_chunk(
    struct mtmd_context *ctx, struct llama_context *lctx,
    const struct mtmd_input_chunk *chunk, float *encoded_embd,
    llama_pos n_past, llama_seq_id seq_id, int32_t n_batch,
    llama_pos *new_n_past,
    int32_t (*callback)(struct llama_batch batch, void *user_data),
    void *user_data) {
  return llama_dart_exit_evaluate(lctx, [=] {
    return llama_dart_decode_image_chunk_compat(
        ctx, lctx, chunk, encoded_embd, n_past, seq_id, n_batch, new_n_past,
        callback, user_data);
  }, ctx);
}

static thread_local llama_dart_cancel_eval_state
    *llama_dart_active_cancel_eval = nullptr;

struct llama_dart_cancel_eval_scope {
  llama_dart_cancel_eval_state *previous;

  explicit llama_dart_cancel_eval_scope(llama_dart_cancel_eval_state *state)
      : previous(llama_dart_active_cancel_eval) {
    llama_dart_active_cancel_eval = state;
  }
  ~llama_dart_cancel_eval_scope() { llama_dart_active_cancel_eval = previous; }
  llama_dart_cancel_eval_scope(const llama_dart_cancel_eval_scope &) = delete;
  llama_dart_cancel_eval_scope &
  operator=(const llama_dart_cancel_eval_scope &) = delete;
};

LLAMADART_API bool llama_dart_cancel_flag_abort_callback(void *data) {
#if defined(LLAMA_DART_EXIT_ON_LINUX)
  if (llama_dart_exit_gpu_evaluation && llama_dart_linux_exit_requested()) return true;
#endif
  return llama_dart_cancel_flag_set(static_cast<const int8_t *>(data));
}

LLAMADART_API bool llama_dart_mtmd_eval_callback(struct ggml_tensor *tensor,
                                                 bool ask, void *user_data) {
  if (llama_dart_tts_active_eval != nullptr) {
    return llama_dart_tts_eval_callback(tensor, ask, user_data);
  }
  llama_dart_cancel_eval_state *state = llama_dart_active_cancel_eval;
  if (state == nullptr) {
    return !ask;
  }
  if (llama_dart_linux_exit_requested()) state->observed.store(true);
  return llama_dart_cancel_eval_answer(state, tensor, ask);
}

LLAMADART_API int32_t llama_dart_mtmd_encode_chunk_cancellable(
    struct mtmd_context *ctx, const struct mtmd_input_chunk *chunk,
    const int8_t *cancel_flag) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_STATUS_EXCEPTION, [=] {
    llama_dart_exit_work_call call(nullptr, ctx, false);
    if (llama_dart_linux_exit_requested() || llama_dart_cancel_flag_set(cancel_flag)) {
      return static_cast<int32_t>(LLAMA_DART_MTMD_ENCODE_CANCELLED);
    }
    llama_dart_cancel_eval_state state(cancel_flag);
    llama_dart_cancel_eval_scope scope(&state);
    const int32_t status = mtmd_encode_chunk(ctx, chunk);
    if (status == 0 && state.observed.load(std::memory_order_acquire)) {
      return static_cast<int32_t>(LLAMA_DART_MTMD_ENCODE_CANCELLED);
    }
    return status;
  });
}

LLAMADART_API enum ggml_status
llama_dart_ggml_backend_sched_graph_compute(ggml_backend_sched_t sched,
                                            struct ggml_cgraph *graph) {
  return llama_dart_barrier(GGML_STATUS_FAILED, [sched, graph] {
    llama_dart_exit_work_call call;
    call.uses_device(sched);
    return ggml_backend_sched_graph_compute(sched, graph);
  });
}

LLAMADART_API ggml_backend_t
llama_dart_ggml_backend_dev_init(ggml_backend_dev_t device,
                                 const char *params) {
  return llama_dart_barrier<ggml_backend_t>(nullptr, [device, params] {
    llama_dart_exit_work_call call;
    return ggml_backend_dev_init(device, params);
  });
}

LLAMADART_API bool
llama_dart_ggml_backend_dev_memory(ggml_backend_dev_t device, size_t *free,
                                   size_t *total) {
  const bool read = llama_dart_barrier(false, [device, free, total] {
    llama_dart_exit_work_call call;
    ggml_backend_dev_memory(device, free, total);
    *free = llama_dart_device_free_bytes(device, *free, false);
    return true;
  });
  if (!read) {
    *free = 0;
    *total = 0;
  }
  return read;
}

LLAMADART_API bool
llama_dart_ggml_backend_dev_get_props(ggml_backend_dev_t device,
                                      struct ggml_backend_dev_props *props) {
  const bool read = llama_dart_barrier(false, [device, props] {
    llama_dart_exit_work_call call;
    ggml_backend_dev_get_props(device, props);
    props->memory_free =
        llama_dart_device_free_bytes(device, props->memory_free, false);
    return true;
  });
  if (!read) {
    memset(props, 0, sizeof(*props));
  }
  return read;
}

static void llama_dart_copy_gpu_text(char *out, size_t capacity, const char *text) {
  if (text == nullptr) return;
  const auto *source = reinterpret_cast<const unsigned char *>(text);
  size_t used = 0;
  while (used < capacity - 1) {
    const size_t length = llama_dart_utf8_sequence_length(source + used);
    if (length == 0 || length > capacity - 1 - used) break;
    std::memcpy(out + used, source + used, length);
    used += length;
  }
  out[used] = '\0';
}

static int32_t llama_dart_query_gpu_devices(
    int32_t index, llama_dart_gpu_device_info *out) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_GPU_EXCEPTION, [=]() -> int32_t {
    if (llama_dart_exit_requested()) return LLAMA_DART_GPU_EXITING;
    // Apple teardown must wait even when no native objects are tracked.
    // On Linux creator admission arms the wait if a GPU is registered.
    std::optional<llama_dart_exit_creating_call> call;
    try {
      call.emplace();
    } catch (...) {
      if (!llama_dart_exit_requested()) throw;
      return LLAMA_DART_GPU_EXITING;
    }
    llama_dart_exit_arm(LLAMA_DART_EXIT_STAGE_SESSION);

    int32_t count = 0;
    const size_t devices = ggml_backend_dev_count();
    for (size_t i = 0; i < devices; ++i) {
      const auto device = ggml_backend_dev_get(i);
      const auto type = ggml_backend_dev_type(device);
      if (type != GGML_BACKEND_DEVICE_TYPE_GPU &&
          type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;

      if (out != nullptr && count == index) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        ggml_backend_dev_memory(device, &free_bytes, &total_bytes);
        llama_dart_gpu_device_info info{};
        info.struct_size = out->struct_size;
        info.type = type == GGML_BACKEND_DEVICE_TYPE_IGPU
                        ? LLAMA_DART_GPU_DEVICE_INTEGRATED
                        : LLAMA_DART_GPU_DEVICE_DISCRETE;
        info.free_bytes = llama_dart_device_free_bytes(device, free_bytes, false);
        info.total_bytes = total_bytes;
        llama_dart_copy_gpu_text(info.name, sizeof(info.name),
                                 ggml_backend_dev_name(device));
        llama_dart_copy_gpu_text(info.description, sizeof(info.description),
                                 ggml_backend_dev_description(device));
        *out = info;
        return LLAMA_DART_GPU_OK;
      }
      if (count == std::numeric_limits<int32_t>::max())
        throw std::overflow_error("GPU device count exceeds int32_t");
      ++count;
    }
    if (count != 0)
      return out == nullptr ? count : LLAMA_DART_GPU_INVALID_ARGUMENT;

    const size_t registrations = ggml_backend_reg_count();
    for (size_t i = 0; i < registrations; ++i) {
      const auto reg = ggml_backend_reg_get(i);
      const std::string_view name = ggml_backend_reg_name(reg);
      // RPC needs endpoints; zDNN can register without an NNPA accelerator.
      if (name != "RPC" && name != "zDNN" && ggml_backend_reg_dev_count(reg) == 0)
        return LLAMA_DART_GPU_NO_DEVICE;
    }
    return LLAMA_DART_GPU_NO_BACKEND;
  });
}

LLAMADART_API int32_t llama_dart_gpu_device_count(void) {
  return llama_dart_query_gpu_devices(-1, nullptr);
}

LLAMADART_API int32_t
llama_dart_gpu_device_get_info(int32_t index, llama_dart_gpu_device_info *out) {
  if (index < 0 || out == nullptr || out->struct_size < sizeof(*out)) {
    llama_dart_clear_last_error();
    return LLAMA_DART_GPU_INVALID_ARGUMENT;
  }
  return llama_dart_query_gpu_devices(index, out);
}

LLAMADART_API ggml_backend_buffer_t
llama_dart_ggml_backend_alloc_ctx_tensors(struct ggml_context *ctx,
                                          ggml_backend_t backend) {
  return llama_dart_barrier<ggml_backend_buffer_t>(nullptr, [ctx, backend] {
    llama_dart_exit_work_call call;
    return ggml_backend_alloc_ctx_tensors(ctx, backend);
  });
}

LLAMADART_API bool
llama_dart_ggml_backend_tensor_set(struct ggml_tensor *tensor, const void *data,
                                   size_t offset, size_t size) {
  return llama_dart_barrier(false, [=] {
    llama_dart_exit_work_call call;
    ggml_backend_tensor_set(tensor, data, offset, size);
    return true;
  });
}

LLAMADART_API bool
llama_dart_ggml_backend_tensor_get(const struct ggml_tensor *tensor, void *data,
                                   size_t offset, size_t size) {
  return llama_dart_barrier(false, [=] {
    llama_dart_exit_work_call call;
    ggml_backend_tensor_get(tensor, data, offset, size);
    return true;
  });
}

LLAMADART_API bool
llama_dart_ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched,
                                          struct ggml_cgraph *graph) {
  return llama_dart_barrier(false, [sched, graph] {
    llama_dart_exit_work_call call;
    return ggml_backend_sched_alloc_graph(sched, graph);
  });
}

LLAMADART_API bool
llama_dart_ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
  return llama_dart_barrier(false, [sched] {
    llama_dart_exit_work_call call;
    ggml_backend_sched_synchronize(sched);
    return true;
  });
}

LLAMADART_API uint32_t llama_dart_tts_api_version(void) {
  return LLAMA_DART_TTS_API_VERSION;
}

LLAMADART_API struct llama_dart_tts_request
llama_dart_tts_request_default(void) {
  llama_dart_tts_request request{};
  request.struct_size = sizeof(request);
  request.sequence_id = 0;
  request.prompt_batch_size = 512;
  request.max_frames = 512;
  request.top_k = 40;
  request.top_p = 0.95f;
  request.min_p = 0.0f;
  request.temperature = 0.8f;
  request.seed = LLAMA_DEFAULT_SEED;
  return request;
}

static enum llama_dart_tts_status llama_dart_tts_get_info_impl(
    const struct mtmd_context *mtmd, uint32_t accepted_model_types,
    struct llama_dart_tts_info *out_info) {
  if (mtmd == nullptr || out_info == nullptr ||
      out_info->struct_size < sizeof(*out_info)) {
    return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
  }
  const mtmd_gen_audio_info upstream = mtmd_gen_audio_get_info(mtmd);
  const llama_dart_tts_model_type model_type =
      llama_dart_tts_accepted_model_type(upstream.type, accepted_model_types);
  out_info->api_version = LLAMA_DART_TTS_API_VERSION;
  out_info->model_type = model_type;
  out_info->capabilities = llama_dart_tts_capabilities(mtmd, model_type);
  const bool supported = model_type != LLAMA_DART_TTS_MODEL_TYPE_NONE &&
                         model_type != LLAMA_DART_TTS_MODEL_TYPE_UNKNOWN;
  out_info->sample_rate = supported ? upstream.sample_rate : 0;
  out_info->channels = supported ? 1 : 0;
  return !supported
             ? LLAMA_DART_TTS_STATUS_UNSUPPORTED
             : LLAMA_DART_TTS_STATUS_OK;
}

LLAMADART_API enum llama_dart_tts_status llama_dart_tts_get_info(
    const struct mtmd_context *mtmd, struct llama_dart_tts_info *out_info) {
  return llama_dart_barrier(LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR, [=] {
    return llama_dart_tts_get_info_impl(
        mtmd, llama_dart_tts_legacy_model_types, out_info);
  });
}

static struct llama_dart_tts *llama_dart_tts_init_impl(
    struct llama_context *llama, struct mtmd_context *mtmd,
    uint32_t accepted_model_types, enum llama_dart_tts_status *out_status) {
  llama_dart_exit_creating_call call(nullptr, llama, mtmd);
  if (out_status != nullptr) {
    *out_status = LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
  }
  if (llama == nullptr || mtmd == nullptr) {
    return nullptr;
  }
  const llama_dart_tts_model_type model_type =
      llama_dart_tts_accepted_model_type(llama_dart_tts_audio_info(mtmd).type,
                                         accepted_model_types);
  const llama_dart_tts_model_traits traits =
      llama_dart_tts_traits(mtmd, model_type);
  if (!llama_dart_tts_supports_context(llama, model_type, traits)) {
    if (out_status != nullptr) {
      *out_status = LLAMA_DART_TTS_STATUS_UNSUPPORTED;
    }
    return nullptr;
  }
  const uint32_t capabilities =
      llama_dart_tts_context_capabilities(llama, model_type, traits);
  call.device_session = true;
  mtmd_helper_gen_audio *generator =
#if defined(LLAMADART_TESTING)
      llama_dart_tts_is_test_projector(mtmd) ? nullptr :
#endif
      mtmd_helper_gen_audio_init(llama, mtmd);
  if (generator == nullptr
#if defined(LLAMADART_TESTING)
      && !(llama_dart_tts_is_test_projector(mtmd) &&
           tts_test_projector->create_task)
#endif
  ) {
    if (out_status != nullptr) {
      *out_status = LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR;
    }
    return nullptr;
  }
  llama_dart_tts *tts = nullptr;
  try {
    tts = new llama_dart_tts();
  } catch (...) {
    mtmd_helper_gen_audio_free(generator);
    throw;
  }
  tts->llama = llama;
  tts->mtmd = mtmd;
  tts->generator = generator;
  tts->model_type = model_type;
  tts->capabilities = capabilities;
  tts->paired_cfg = traits.multilingual;
  tts = llama_dart_exit_track_created(tts, llama_dart_tts_free_object,
                                    LLAMA_DART_EXIT_STAGE_SESSION, llama, mtmd);
  if (out_status != nullptr) {
    *out_status = tts == nullptr ? LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR
                                : LLAMA_DART_TTS_STATUS_OK;
  }
  return tts;
}

LLAMADART_API struct llama_dart_tts *llama_dart_tts_init(
    struct llama_context *llama, struct mtmd_context *mtmd,
    enum llama_dart_tts_status *out_status) {
  llama_dart_tts *tts = llama_dart_barrier<llama_dart_tts *>(nullptr, [=] {
    return llama_dart_tts_init_impl(
        llama, mtmd, llama_dart_tts_legacy_model_types, out_status);
  });
  if (tts == nullptr && llama_dart_error.set && out_status != nullptr) {
    *out_status = LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR;
  }
  return tts;
}

LLAMADART_API void llama_dart_tts_free(struct llama_dart_tts *tts) {
  llama_dart_free_barrier(
      [tts] { llama_dart_exit_release(tts, llama_dart_tts_free_object); });
}

static void llama_dart_tts_free_object(void *object) {
  if (!llama_dart_session_destroy(object,
                                  llama_dart_internal::session_kind::tts))
    return;
  auto *tts = static_cast<llama_dart_tts *>(object);
  llama_dart_tts_release_task_resources(tts);
  mtmd_helper_gen_audio_free(tts->generator);
  tts->generator = nullptr;
  delete tts;
}

extern "C++" {
template <typename SetInput>
static llama_dart_tts_status llama_dart_tts_setup_input(
    llama_dart_tts *tts, bool has_reference, llama_dart_exit_work_call &call,
    SetInput &&set_input) {
  if (llama_dart_tts_cancelled(tts)) {
    return llama_dart_tts_mark_cancelled(tts);
  }
  call.uses_device(tts);
  const int32_t input_status = [&] {
    if (has_reference && llama_dart_tts_can_interrupt_reference(tts->model_type)) {
      // Reference setup did not previously split accelerator graphs.
      llama_dart_tts_eval_scope eval_scope(tts, true);
      return set_input();
    }
    return set_input();
  }();
  if (llama_dart_tts_cancelled(tts)) {
    return llama_dart_tts_mark_cancelled(tts);
  }
  if (input_status != 0) {
    return llama_dart_tts_fail(tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
                               "TTS input setup failed");
  }
  return LLAMA_DART_TTS_STATUS_OK;
}
}

static enum llama_dart_tts_status llama_dart_tts_start_impl(
    struct llama_dart_tts *tts,
    const struct llama_dart_tts_request *request, const char *voice,
    bool stream) {
  llama_dart_exit_work_call call;
  if (tts == nullptr) {
    return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
  }
  if (tts->state == LLAMA_DART_TTS_STATE_PROCESSING_PROMPT ||
      tts->state == LLAMA_DART_TTS_STATE_GENERATING) {
    return llama_dart_tts_error(tts, LLAMA_DART_TTS_STATUS_INVALID_STATE,
                                "a TTS task is already active");
  }
  if (request == nullptr || request->struct_size < sizeof(*request) ||
      request->text == nullptr ||
      request->text_length == 0 || request->prompt_batch_size <= 0 ||
      request->max_frames <= 0 || request->sequence_id < 0 ||
      request->top_k < 0 || !std::isfinite(request->top_p) ||
      request->top_p < 0.0f || request->top_p > 1.0f ||
      !std::isfinite(request->min_p) || request->min_p < 0.0f ||
      request->min_p > 1.0f || !std::isfinite(request->temperature) ||
      request->temperature < 0.0f ||
      (request->speaker_audio_length > 0 &&
       request->speaker_audio == nullptr)) {
    return llama_dart_tts_error(tts, LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT,
                                "invalid TTS request");
  }
  if (stream &&
      (tts->capabilities & LLAMA_DART_TTS_CAPABILITY_STREAMING_PCM) == 0) {
    return llama_dart_tts_error(
        tts, LLAMA_DART_TTS_STATUS_UNSUPPORTED,
        "this TTS model decodes its whole utterance at the end and cannot "
        "stream PCM");
  }
  if (voice != nullptr &&
      (tts->capabilities & LLAMA_DART_TTS_CAPABILITY_VOICE) == 0) {
    return llama_dart_tts_error(tts, LLAMA_DART_TTS_STATUS_UNSUPPORTED,
                                "the TTS model does not select voices");
  }
  const char *voice_name =
      voice != nullptr ? llama_dart_tts_find_voice(tts, voice) : nullptr;
  if (voice != nullptr && voice_name == nullptr) {
    return llama_dart_tts_error(tts, LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT,
                                "unknown TTS voice");
  }
  const bool has_speaker = request->speaker_audio_length > 0;
  if (has_speaker && !llama_dart_tts_accepts_speaker_reference(
                         tts->model_type, tts->capabilities)) {
    return llama_dart_tts_error(tts, LLAMA_DART_TTS_STATUS_UNSUPPORTED,
                                "the TTS model takes no speaker reference");
  }
  if (has_speaker && voice != nullptr) {
    return llama_dart_tts_error(
        tts, LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT,
        "a voice and a speaker reference cannot be combined");
  }
  if (!llama_dart_tts_language_supported(tts->capabilities,
                                         request->language)) {
    return llama_dart_tts_error(tts, LLAMA_DART_TTS_STATUS_UNSUPPORTED,
                                "the TTS model takes no language");
  }
  const bool voice_conditions =
      llama_dart_tts_voice_is_conditioning(tts->model_type);
  if (voice_conditions && voice_name == nullptr && !has_speaker &&
      llama_dart_tts_voice_count(tts->mtmd, tts->model_type,
                                 tts->capabilities) > 0) {
    // Upstream llama-tts and llama-server speak with the first voice; Pocket
    // TTS gives near silence without one.
    voice_name = llama_dart_tts_voice_name_at(tts->mtmd, tts->model_type, 0);
  }
  if (llama_dart_tts_requires_conditioning(tts->model_type) &&
      voice_name == nullptr && !has_speaker) {
    return llama_dart_tts_error(
        tts, LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT,
        "the TTS model needs a speaker reference or a voice");
  }
  const int32_t cfg_sequence_id =
      tts->paired_cfg
          ? llama_dart_tts_cfg_sequence(llama_n_seq_max(tts->llama),
                                        request->sequence_id)
          : -1;
  if (tts->paired_cfg && cfg_sequence_id < 0) {
    return llama_dart_tts_error(
        tts, LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT,
        "sequence_id must be below half of the context's n_seq_max");
  }

#if defined(LLAMADART_TESTING)
  if (llama_dart_tts_is_test_projector(tts->mtmd) &&
      tts_test_projector->create_task) {
    return llama_dart_tts_error(tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
                               "test projector cannot start synthesis");
  }
#endif

  const int8_t *cancel_flag = tts->state == LLAMA_DART_TTS_STATE_IDLE
                                 ? tts->cancel_flag : nullptr;
  llama_dart_tts_release_task_resources(tts);
  tts->cancel_flag = cancel_flag;
  tts->pcm.clear();
  tts->stream = stream;
  tts->sample_rate = 0;
  tts->sample_count = 0;
  tts->frames_generated = 0;
  tts->prompt_tokens_remaining = 0;
  tts->truncated = false;
  tts->error.clear();
  tts->cancel_requested.store(false, std::memory_order_release);
  tts->sequence_id = request->sequence_id;
  tts->prompt_batch_size = request->prompt_batch_size;
  tts->max_frames = request->max_frames;
  tts->language = request->language != nullptr ? request->language : "";

  tts->cfg_sequence_id = cfg_sequence_id;
  llama_memory_seq_rm(llama_get_memory(tts->llama), tts->sequence_id, 0, -1);
  if (tts->cfg_sequence_id >= 0) {
    llama_memory_seq_rm(llama_get_memory(tts->llama), tts->cfg_sequence_id, 0,
                        -1);
  }
  tts->owns_sequence = true;
  if (voice_conditions && voice_name != nullptr) {
#if LLAMADART_MTMD_HAS_GEN_VOICES
    tts->speaker = mtmd_gen_audio_get_voice(tts->mtmd, voice_name);
#endif
    if (tts->speaker == nullptr) {
      return llama_dart_tts_fail(tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
                                 "TTS voice lookup failed");
    }
  }
  if (has_speaker) {
    mtmd_bitmap *speaker = llama_dart_bitmap_from_buffer(
        tts->mtmd, request->speaker_audio, request->speaker_audio_length);
    if (speaker == nullptr || !mtmd_bitmap_is_audio(speaker)) {
      mtmd_bitmap_free(speaker);
      return llama_dart_tts_fail(
          tts, LLAMA_DART_TTS_STATUS_SPEAKER_DECODE_FAILED,
          "speaker reference audio could not be decoded");
    }
    tts->speaker = speaker;
  }

  std::random_device random_seed;
  const uint32_t seed =
      llama_dart_tts_resolve_seed(request->seed, [&] { return random_seed(); });
  tts->sampler = llama_dart_tts_sampler_init(
      llama_model_get_vocab(llama_get_model(tts->llama)), *request, seed);
  if (tts->sampler == nullptr) {
    return llama_dart_tts_fail(tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
                               "sampler initialization failed");
  }

  std::string prompt;
#if LLAMADART_MTMD_HAS_LFM3A_GEN
  const auto template_policy = llama_dart_tts_template_policy(tts->model_type);
  if (template_policy == llama_dart_tts_template::required ||
      (template_policy == llama_dart_tts_template::optional &&
       llama_dart_tts_has_template(tts->llama))) {
    try {
      const common_chat_templates_ptr templates =
          common_chat_templates_init(llama_get_model(tts->llama), "");
      prompt = common_chat_get_tts_prompt(
          templates.get(), std::string(request->text, request->text_length),
          tts->language, voice_name != nullptr ? voice_name : "");
    } catch (const std::exception &e) {
      return llama_dart_tts_fail(tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
                                 e.what());
    }
    if (prompt.empty()) {
      return llama_dart_tts_fail(tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
                                 "TTS chat template rendering failed");
    }
  }
#endif

  const auto audio_info = mtmd_gen_audio_get_info(tts->mtmd);
  auto input = llama_dart_audio_input_compat(tts->model_type,
                                             audio_info.model_variant);
  input.seq_id = tts->sequence_id;
  input.stream = llama_dart_tts_uses_stream_decoder(tts);
  if (stream) {
    tts->sample_rate = audio_info.sample_rate;
  }
  input.prompt = prompt.empty() ? request->text : prompt.c_str();
  input.prompt_len = prompt.empty() ? request->text_length : prompt.size();
  input.speaker_ref = tts->speaker;
  input.lang = tts->language.empty() ? nullptr : tts->language.c_str();
  input.top_k = request->top_k;
  input.top_p = request->top_p;
  input.seed = seed;
  input.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
  const auto input_status = llama_dart_tts_setup_input(
      tts, tts->speaker != nullptr, call, [&] {
        return mtmd_helper_gen_audio_set_input(tts->generator, &input);
      });
  if (input_status != LLAMA_DART_TTS_STATUS_OK) {
    return input_status;
  }
  if (llama_dart_tts_primes_code_predictor(tts->model_type) &&
      !llama_dart_tts_prime_code_predictor(tts, seed)) {
    return llama_dart_tts_fail(tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
                               "TTS seed setup failed");
  }
  tts->state = LLAMA_DART_TTS_STATE_PROCESSING_PROMPT;
  return LLAMA_DART_TTS_STATUS_OK;
}

LLAMADART_API enum llama_dart_tts_status llama_dart_tts_start(
    struct llama_dart_tts *tts,
    const struct llama_dart_tts_request *request) {
  return llama_dart_tts_barrier<llama_dart_exit_work_call>(
      tts, [=] {
        return llama_dart_tts_start_impl(tts, request, nullptr, false);
      });
}

#ifdef LLAMADART_EXPECTED_TTS_MODEL_TYPES
static_assert(llama_dart_tts_build_model_types == LLAMADART_EXPECTED_TTS_MODEL_TYPES,
              "Compiled TTS model types differ from the upstream expectation");
#endif

LLAMADART_API uint32_t llama_dart_tts_supported_model_types(void) {
  return llama_dart_tts_build_model_types;
}

LLAMADART_API enum llama_dart_tts_status llama_dart_tts_get_info_ext(
    const struct mtmd_context *mtmd, uint32_t accepted_model_types,
    struct llama_dart_tts_info *out_info) {
  return llama_dart_barrier(LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR, [=] {
    return llama_dart_tts_get_info_impl(mtmd, accepted_model_types, out_info);
  });
}

LLAMADART_API enum llama_dart_tts_status llama_dart_tts_get_info_for_context(
    const struct llama_context *llama, const struct mtmd_context *mtmd,
    uint32_t accepted_model_types, struct llama_dart_tts_info *out_info) {
  return llama_dart_barrier(LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR, [=] {
    llama_dart_exit_call call;
    if (llama == nullptr || mtmd == nullptr || out_info == nullptr ||
        out_info->struct_size < sizeof(*out_info)) {
      return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
    }
    const mtmd_gen_audio_info upstream = llama_dart_tts_audio_info(mtmd);
    const llama_dart_tts_model_type model_type =
        llama_dart_tts_accepted_model_type(upstream.type, accepted_model_types);
    const llama_dart_tts_model_traits traits =
        llama_dart_tts_traits(mtmd, model_type);
    const bool supported =
        llama_dart_tts_supports_context(llama, model_type, traits);
    out_info->api_version = LLAMA_DART_TTS_API_VERSION;
    out_info->model_type = model_type;
    out_info->capabilities =
        supported ? llama_dart_tts_context_capabilities(llama, model_type, traits)
                  : 0;
    out_info->sample_rate = supported ? upstream.sample_rate : 0;
    out_info->channels = supported ? 1 : 0;
    return supported ? LLAMA_DART_TTS_STATUS_OK
                     : LLAMA_DART_TTS_STATUS_UNSUPPORTED;
  });
}

LLAMADART_API struct llama_dart_tts *llama_dart_tts_init_ext(
    struct llama_context *llama, struct mtmd_context *mtmd,
    uint32_t accepted_model_types, enum llama_dart_tts_status *out_status) {
  llama_dart_tts *tts = llama_dart_barrier<llama_dart_tts *>(nullptr, [=] {
    return llama_dart_tts_init_impl(llama, mtmd, accepted_model_types,
                                    out_status);
  });
  if (tts == nullptr && llama_dart_error.set && out_status != nullptr) {
    *out_status = LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR;
  }
  return tts;
}

LLAMADART_API enum llama_dart_tts_status llama_dart_tts_start_with_voice(
    struct llama_dart_tts *tts, const struct llama_dart_tts_request *request,
    const char *voice) {
  return llama_dart_tts_barrier<llama_dart_exit_work_call>(
      tts,
      [=] { return llama_dart_tts_start_impl(tts, request, voice, false); });
}

LLAMADART_API enum llama_dart_tts_status llama_dart_tts_start_streaming(
    struct llama_dart_tts *tts, const struct llama_dart_tts_request *request,
    const char *voice) {
  return llama_dart_tts_barrier<llama_dart_exit_work_call>(
      tts,
      [=] { return llama_dart_tts_start_impl(tts, request, voice, true); });
}

// The model type the caller accepted and this build drives, else NONE or
// UNKNOWN; *out_capabilities is its capability mask.
static llama_dart_tts_model_type
llama_dart_tts_listed_model_type(const mtmd_context *mtmd,
                                 uint32_t accepted_model_types,
                                 uint32_t *out_capabilities) {
  const llama_dart_tts_model_type type = llama_dart_tts_accepted_model_type(
      mtmd_gen_audio_get_info(mtmd).type, accepted_model_types);
  *out_capabilities = llama_dart_tts_capabilities(mtmd, type);
  return type;
}

LLAMADART_API enum llama_dart_tts_status
llama_dart_tts_get_voice_count(const struct mtmd_context *mtmd,
                               uint32_t accepted_model_types,
                               int32_t *out_count) {
  return llama_dart_barrier(LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR, [=] {
    if (mtmd == nullptr || out_count == nullptr) {
      return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
    }
    *out_count = 0;
    uint32_t capabilities = 0;
    const llama_dart_tts_model_type type = llama_dart_tts_listed_model_type(
        mtmd, accepted_model_types, &capabilities);
    if (type == LLAMA_DART_TTS_MODEL_TYPE_NONE ||
        type == LLAMA_DART_TTS_MODEL_TYPE_UNKNOWN) {
      return LLAMA_DART_TTS_STATUS_UNSUPPORTED;
    }
    *out_count = llama_dart_tts_voice_count(mtmd, type, capabilities);
    return LLAMA_DART_TTS_STATUS_OK;
  });
}

LLAMADART_API enum llama_dart_tts_status llama_dart_tts_get_voice_name(
    const struct mtmd_context *mtmd, uint32_t accepted_model_types,
    int32_t index, char *out_name, size_t out_capacity, size_t *out_length) {
  return llama_dart_barrier(LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR, [=] {
    if (mtmd == nullptr || out_length == nullptr ||
        (out_name == nullptr && out_capacity != 0)) {
      return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
    }
    *out_length = 0;
    uint32_t capabilities = 0;
    const llama_dart_tts_model_type type = llama_dart_tts_listed_model_type(
        mtmd, accepted_model_types, &capabilities);
    if (type == LLAMA_DART_TTS_MODEL_TYPE_NONE ||
        type == LLAMA_DART_TTS_MODEL_TYPE_UNKNOWN) {
      return LLAMA_DART_TTS_STATUS_UNSUPPORTED;
    }
    if (index < 0 ||
        index >= llama_dart_tts_voice_count(mtmd, type, capabilities)) {
      return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
    }
    const char *name = llama_dart_tts_voice_name_at(mtmd, type, index);
    if (name == nullptr) {
      return LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR;
    }
    const size_t length = std::strlen(name);
    *out_length = length;
    if (out_name == nullptr) {
      return LLAMA_DART_TTS_STATUS_OK;
    }
    if (out_capacity <= length) {
      return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
    }
    std::memcpy(out_name, name, length + 1);
    return LLAMA_DART_TTS_STATUS_OK;
  });
}

static enum llama_dart_tts_status llama_dart_tts_step_impl(
    struct llama_dart_tts *tts,
    struct llama_dart_tts_progress *out_progress) {
  llama_dart_exit_work_call call;
  if (tts == nullptr || out_progress == nullptr ||
      out_progress->struct_size < sizeof(*out_progress)) {
    return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
  }
  const bool active = tts->state == LLAMA_DART_TTS_STATE_PROCESSING_PROMPT ||
                      tts->state == LLAMA_DART_TTS_STATE_GENERATING;
  if (active && llama_dart_tts_cancelled(tts)) {
    const auto status = llama_dart_tts_mark_cancelled(tts);
    llama_dart_tts_write_progress(tts, out_progress);
    return status;
  }
  const auto finish_output = [&] {
    call.uses_device(tts, llama_dart_exit_device_use::output);
    return llama_dart_tts_finish_output(tts);
  };
  llama_dart_tts_eval_scope eval_scope(tts);
  if (tts->state == LLAMA_DART_TTS_STATE_PROCESSING_PROMPT) {
    call.uses_device(tts);
    const int32_t remaining = mtmd_helper_gen_audio_step_prompt(
        tts->generator, llama_dart_tts_prompt_batch(tts->prompt_batch_size,
                                                    llama_n_batch(tts->llama)));
    if (llama_dart_tts_cancelled(tts)) {
      const auto status = llama_dart_tts_mark_cancelled(tts);
      llama_dart_tts_write_progress(tts, out_progress);
      return status;
    }
    if (remaining < 0) {
      const auto status = llama_dart_tts_fail(
          tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
          "TTS prompt processing failed");
      llama_dart_tts_write_progress(tts, out_progress);
      return status;
    }
    tts->prompt_tokens_remaining = remaining;
    if (remaining == 0) {
      tts->state = LLAMA_DART_TTS_STATE_GENERATING;
    }
    llama_dart_tts_write_progress(tts, out_progress);
    return LLAMA_DART_TTS_STATUS_OK;
  }
  if (tts->state == LLAMA_DART_TTS_STATE_GENERATING) {
    if (tts->frames_generated >= tts->max_frames) {
      tts->truncated = true;
      const auto status = finish_output();
      llama_dart_tts_write_progress(tts, out_progress);
      return status;
    }
    call.uses_device(tts, llama_dart_exit_device_use::generation);
#if defined(LLAMADART_TESTING)
    if (tts->generator == nullptr) {
      const auto status = llama_dart_tts_fail(
          tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
          "test task has no generator");
      llama_dart_tts_write_progress(tts, out_progress);
      return status;
    }
#endif
    llama_token sampled = LLAMA_TOKEN_NULL;
    if (llama_dart_tts_samples_backbone_token(tts->model_type)) {
      sampled = llama_sampler_sample(tts->sampler, tts->llama, -1);
      if (sampled == LLAMA_TOKEN_NULL) {
        const auto status = llama_dart_tts_fail(
            tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
            "TTS token sampling failed");
        llama_dart_tts_write_progress(tts, out_progress);
        return status;
      }
      const llama_vocab *vocab = llama_model_get_vocab(
          llama_get_model(tts->llama));
      if (vocab == nullptr) {
        const auto status = llama_dart_tts_fail(
            tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
            "TTS vocabulary is unavailable");
        llama_dart_tts_write_progress(tts, out_progress);
        return status;
      }
      if (llama_vocab_is_eog(vocab, sampled)) {
        const auto status = finish_output();
        llama_dart_tts_write_progress(tts, out_progress);
        return status;
      }
    }
#if LLAMADART_MTMD_HAS_LFM3A_GEN
    // LFM3-Audio frames come from the hidden state and end on its
    // end-of-audio code; a text slot would need the caller's text sampling.
    if (tts->model_type == LLAMA_DART_TTS_MODEL_TYPE_LFM3_AUDIO &&
        mtmd_helper_gen_audio_next_is_text(tts->generator)) {
      const auto status = llama_dart_tts_fail(
          tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
          "TTS generation asked for a text token");
      llama_dart_tts_write_progress(tts, out_progress);
      return status;
    }
#endif
    const float *state = llama_get_embeddings_ith(tts->llama, -1);
    const float *next_state = nullptr;
    bool stop = false;
    const bool generated =
        state != nullptr &&
        llama_dart_tts_step_gen(&mtmd_helper_gen_audio_step_gen,
                                tts->generator, sampled, state, &next_state,
                                &stop) == 0;
    if (llama_dart_tts_cancelled(tts)) {
      const auto status = llama_dart_tts_mark_cancelled(tts);
      llama_dart_tts_write_progress(tts, out_progress);
      return status;
    }
    if (!generated) {
      const auto status = llama_dart_tts_fail(
          tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
          "TTS generation step failed");
      llama_dart_tts_write_progress(tts, out_progress);
      return status;
    }
    if (tts->stream) {
      const auto samples_before = tts->sample_count;
      int32_t sample_rate = 0;
      if (!llama_dart_tts_collect_stream_pcm(tts, &sample_rate)) {
        const auto status = llama_dart_tts_fail(
            tts, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR,
            "audio output metadata is invalid");
        llama_dart_tts_write_progress(tts, out_progress);
        return status;
      }
      if (tts->sample_count != samples_before)
        call.uses_device(tts, llama_dart_exit_device_use::output);
    }
    if (next_state != nullptr) {
      ++tts->frames_generated;
    }
    if (stop || next_state == nullptr) {
      const auto status = finish_output();
      llama_dart_tts_write_progress(tts, out_progress);
      return status;
    }
    llama_dart_tts_write_progress(tts, out_progress);
    return LLAMA_DART_TTS_STATUS_OK;
  }
  llama_dart_tts_write_progress(tts, out_progress);
  return tts->state == LLAMA_DART_TTS_STATE_CANCELLED
             ? LLAMA_DART_TTS_STATUS_CANCELLED
             : LLAMA_DART_TTS_STATUS_INVALID_STATE;
}

LLAMADART_API enum llama_dart_tts_status llama_dart_tts_step(
    struct llama_dart_tts *tts,
    struct llama_dart_tts_progress *out_progress) {
  return llama_dart_tts_barrier<llama_dart_exit_work_call>(
      tts, [=] { return llama_dart_tts_step_impl(tts, out_progress); });
}

LLAMADART_API void llama_dart_tts_cancel(struct llama_dart_tts *tts) {
  if (tts != nullptr) {
    tts->cancel_requested.store(true, std::memory_order_release);
  }
}

LLAMADART_API enum llama_dart_tts_status
llama_dart_tts_set_cancel_flag(struct llama_dart_tts *tts,
                               const int8_t *flag) {
  return llama_dart_barrier(LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR, [tts, flag] {
    if (tts == nullptr || flag == nullptr) {
      return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
    }
    if (tts->state != LLAMA_DART_TTS_STATE_IDLE &&
        tts->state != LLAMA_DART_TTS_STATE_PROCESSING_PROMPT &&
        tts->state != LLAMA_DART_TTS_STATE_GENERATING) {
      return llama_dart_tts_error(tts, LLAMA_DART_TTS_STATUS_INVALID_STATE,
                                  "reset the finished TTS task before attaching a cancel flag");
    }
    tts->cancel_flag = flag;
    return LLAMA_DART_TTS_STATUS_OK;
  });
}

LLAMADART_API bool llama_dart_tts_eval_callback(struct ggml_tensor *tensor,
                                                bool ask, void *user_data) {
  (void)user_data;
  llama_dart_tts_eval_scope *scope = llama_dart_tts_active_eval;
  if (scope == nullptr) {
    return !ask;
  }
  const bool on_cpu = ask && (tensor->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                      llama_dart_tts_eval_is_cpu_tensor(tensor);
  if (ask && scope->cpu_only && !on_cpu) {
    return false;
  }
  return llama_dart_tts_eval_answer(&scope->chunker, tensor, ask,
                                    llama_dart_tts_cancelled(scope->tts), on_cpu);
}

static enum llama_dart_tts_status
llama_dart_tts_reset_impl(struct llama_dart_tts *tts) {
  llama_dart_exit_work_call call;
  if (tts == nullptr) {
    return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
  }
  llama_dart_tts_release_task_resources(tts);
  tts->cancel_requested.store(false, std::memory_order_release);
  tts->state = LLAMA_DART_TTS_STATE_IDLE;
  tts->prompt_tokens_remaining = 0;
  tts->frames_generated = 0;
  tts->truncated = false;
  tts->stream = false;
  tts->sample_rate = 0;
  tts->sample_count = 0;
  tts->pcm.clear();
  tts->language.clear();
  tts->error.clear();
  return LLAMA_DART_TTS_STATUS_OK;
}

LLAMADART_API enum llama_dart_tts_status
llama_dart_tts_reset(struct llama_dart_tts *tts) {
  return llama_dart_tts_barrier<llama_dart_exit_work_call>(
      tts, [=] { return llama_dart_tts_reset_impl(tts); });
}

LLAMADART_API enum llama_dart_tts_status llama_dart_tts_get_output_info(
    const struct llama_dart_tts *tts,
    struct llama_dart_tts_output_info *out_info) {
  llama_dart_exit_call call;
  if (tts == nullptr || out_info == nullptr ||
      out_info->struct_size < sizeof(*out_info)) {
    return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
  }
  if (!llama_dart_tts_pcm_readable(tts->state, tts->stream)) {
    return LLAMA_DART_TTS_STATUS_INVALID_STATE;
  }
#if defined(LLAMADART_TESTING)
  llama_dart_test_tts_wait_read_latch(1);
#endif
  out_info->sample_rate = tts->sample_rate;
  out_info->channels = 1;
  out_info->sample_count = tts->sample_count;
  return LLAMA_DART_TTS_STATUS_OK;
}

LLAMADART_API enum llama_dart_tts_status llama_dart_tts_read_pcm(
    const struct llama_dart_tts *tts, int64_t sample_offset,
    float *out_samples, size_t out_capacity, size_t *out_count) {
  llama_dart_exit_call call;
  if (tts == nullptr || out_count == nullptr || sample_offset < 0) {
    return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
  }
  if (!llama_dart_tts_pcm_readable(tts->state, tts->stream)) {
    return LLAMA_DART_TTS_STATUS_INVALID_STATE;
  }
#if defined(LLAMADART_TESTING)
  llama_dart_test_tts_wait_read_latch(2);
#endif
  if (static_cast<uint64_t>(sample_offset) >
      static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
  }
  const size_t offset = static_cast<size_t>(sample_offset);
  if (offset > tts->pcm.size()) {
    return LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
  }
  const size_t remaining = tts->pcm.size() - offset;
  if (out_samples == nullptr) {
    *out_count = remaining;
    return LLAMA_DART_TTS_STATUS_OK;
  }
  const size_t count = std::min(remaining, out_capacity);
  if (count > 0) {
    std::copy_n(tts->pcm.data() + offset, count, out_samples);
  }
  *out_count = count;
  return LLAMA_DART_TTS_STATUS_OK;
}

LLAMADART_API const char *
llama_dart_tts_last_error(const struct llama_dart_tts *tts) {
  return tts == nullptr ? "invalid TTS handle" : tts->error.c_str();
}

#if defined(LLAMADART_TESTING)
extern "C" llama_dart_tts_status llama_dart_test_tts_setup_reference(
    llama_dart_tts *tts, llama_dart_tts_model_type type,
    int32_t (*encode)(void *), void *data) {
  return llama_dart_tts_barrier<llama_dart_exit_work_call>(tts, [&] {
    llama_dart_exit_work_call call;
    tts->model_type = type;
    return llama_dart_tts_setup_input(tts, true, call, [&] { return encode(data); });
  });
}

extern "C" bool llama_dart_test_tts_has_cancel_flag(const llama_dart_tts *tts) {
  return tts->cancel_flag != nullptr;
}

extern "C" void llama_dart_test_tts_finish_streamed_output(
    int32_t flush_status, bool cancel_during_flush, int32_t *out_status,
    int32_t *out_state, int32_t *out_info_status, int32_t *out_read_status) {
  struct flush_ctx {
    llama_dart_tts *tts;
    int32_t status;
    bool cancel;
  };
  llama_dart_tts tts;
  tts.stream = true;
  tts.state = LLAMA_DART_TTS_STATE_GENERATING;
  tts.sample_rate = 24000;
  tts.pcm = {0.25f, -0.25f};
  tts.sample_count = 2;
  flush_ctx ctx{&tts, flush_status, cancel_during_flush};
  g_test_tts_flush_override = [](mtmd_helper_gen_audio *, void *ud) -> int32_t {
    auto *c = static_cast<flush_ctx *>(ud);
    if (c->cancel) {
      c->tts->cancel_requested.store(true);
    }
    return c->status;
  };
  g_test_tts_flush_user_data = &ctx;
  const llama_dart_tts_status st = llama_dart_tts_finish_streamed_output(&tts);
  g_test_tts_flush_override = nullptr;
  g_test_tts_flush_user_data = nullptr;
  if (out_status != nullptr) {
    *out_status = static_cast<int32_t>(st);
  }
  if (out_state != nullptr) {
    *out_state = static_cast<int32_t>(tts.state);
  }
  llama_dart_tts_output_info info{};
  info.struct_size = sizeof(info);
  if (out_info_status != nullptr) {
    *out_info_status =
        static_cast<int32_t>(llama_dart_tts_get_output_info(&tts, &info));
  }
  size_t count = 0;
  float sample = 0.0f;
  if (out_read_status != nullptr) {
    *out_read_status =
        static_cast<int32_t>(llama_dart_tts_read_pcm(&tts, 0, &sample, 1, &count));
  }
}

extern "C" struct llama_dart_tts *
llama_dart_test_tts_create_streamed_dummy(struct llama_context *llama) {
  auto *tts = new llama_dart_tts();
  tts->llama = llama;
  tts->stream = true;
  tts->state = LLAMA_DART_TTS_STATE_GENERATING;
  tts->sample_rate = 24000;
  tts->pcm = {0.25f, -0.25f};
  tts->sample_count = 2;
  return llama_dart_exit_track_created(
      tts, llama_dart_tts_free_object, LLAMA_DART_EXIT_STAGE_MODEL_USER);
}

extern "C" void llama_dart_test_tts_arm_read_latch(int32_t kind) {
  g_test_tts_read_latch_entered.store(false);
  g_test_tts_read_latch_released.store(false);
  g_test_tts_read_latch_kind.store(kind);
}

extern "C" bool llama_dart_test_tts_read_latch_entered(void) {
  return g_test_tts_read_latch_entered.load();
}

extern "C" void llama_dart_test_tts_release_read_latch(void) {
  g_test_tts_read_latch_released.store(true);
}
#endif

static bool llama_dart_reasoning_budget_valid_input(
    const llama_vocab *vocab, const char *start_tag, const char *end_tag,
    int32_t budget_tokens, const llama_token *prompt_tokens,
    int32_t prompt_token_count) {
  return vocab != nullptr && start_tag != nullptr && end_tag != nullptr &&
         start_tag[0] != '\0' && end_tag[0] != '\0' && budget_tokens >= 0 &&
         prompt_token_count >= 0 &&
         (prompt_token_count == 0 || prompt_tokens != nullptr);
}

static llama_tokens llama_dart_reasoning_budget_forced_tokens(
    const llama_vocab *vocab, const char *forced_message, const char *end_tag) {
  std::string text = forced_message == nullptr ? "" : forced_message;
  text += end_tag;
  return common_tokenize(vocab, text, false, true);
}

static struct llama_sampler *llama_dart_sampler_init_reasoning_budget_impl(
    const struct llama_vocab *vocab, const char *start_tag, const char *end_tag,
    const char *forced_message, int32_t budget_tokens,
    bool pause_grammar_while_reasoning,
    struct llama_sampler *grammar_sampler, const llama_token *prompt_tokens,
    int32_t prompt_token_count) {
  if (!llama_dart_reasoning_budget_valid_input(
          vocab, start_tag, end_tag, budget_tokens, prompt_tokens,
          prompt_token_count)) {
    return nullptr;
  }

  const auto start_tokens = common_tokenize(vocab, start_tag, false, true);
  const auto end_tokens = common_tokenize(vocab, end_tag, false, true);
  const auto forced_tokens =
      llama_dart_reasoning_budget_forced_tokens(vocab, forced_message, end_tag);
  if (start_tokens.empty() || end_tokens.empty() || forced_tokens.empty()) {
    return nullptr;
  }

  const auto initial_state = llama_dart_reasoning_budget_initial_state(
      start_tokens, {end_tokens}, prompt_tokens, prompt_token_count);
  llama_dart_budget_sampler_ptr budget_sampler(
      llama_dart_reasoning_budget_init_compat(
          &common_reasoning_budget_init, vocab, start_tokens, end_tokens,
          forced_tokens, budget_tokens, initial_state),
      llama_sampler_free);
  if (budget_sampler == nullptr) {
    return nullptr;
  }

  // The caller keeps grammar_sampler on every init failure. Only the
  // successfully wrapped sampler owns it.
  return llama_dart_reasoning_budget_wrap(
      std::unique_ptr<llama_dart_reasoning_budget>(new llama_dart_reasoning_budget{
          std::move(budget_sampler), grammar_sampler, pause_grammar_while_reasoning
      }));
}

LLAMADART_API struct llama_sampler *llama_dart_sampler_init_reasoning_budget(
    const struct llama_vocab *vocab, const char *start_tag, const char *end_tag,
    const char *forced_message, int32_t budget_tokens,
    bool pause_grammar_while_reasoning,
    struct llama_sampler *grammar_sampler, const llama_token *prompt_tokens,
    int32_t prompt_token_count) {
  return llama_dart_barrier<llama_sampler *>(nullptr, [=] {
    llama_dart_exit_call call;
    return llama_dart_sampler_init_reasoning_budget_impl(
        vocab, start_tag, end_tag, forced_message, budget_tokens,
        pause_grammar_while_reasoning, grammar_sampler, prompt_tokens,
        prompt_token_count);
  });
}

#if LLAMADART_HAS_REASONING_BUDGET_MULTI
LLAMADART_API struct llama_sampler *llama_dart_sampler_init_reasoning_budget_multi(
    const struct llama_vocab *vocab, const char *start_tag, const char *end_tag,
    const char *forced_message, const char *const *natural_end_tags,
    int32_t natural_end_tag_count, int32_t grammar_replay_end_index,
    int32_t budget_tokens, bool pause_grammar_while_reasoning,
    struct llama_sampler *grammar_sampler, const llama_token *prompt_tokens,
    int32_t prompt_token_count) {
  return llama_dart_barrier<llama_sampler *>(nullptr, [=]() -> llama_sampler * {
    llama_dart_exit_call call;
    if (!llama_dart_reasoning_budget_valid_input(
            vocab, start_tag, end_tag, budget_tokens, prompt_tokens,
            prompt_token_count) ||
        natural_end_tags == nullptr || natural_end_tag_count <= 0 ||
        grammar_replay_end_index < -1 ||
        grammar_replay_end_index >= natural_end_tag_count) {
      return nullptr;
    }

    auto start_tokens = common_tokenize(vocab, start_tag, false, true);
    auto forced_tokens =
        llama_dart_reasoning_budget_forced_tokens(vocab, forced_message, end_tag);
    if (start_tokens.empty() || forced_tokens.empty() ||
        common_tokenize(vocab, end_tag, false, true).empty()) {
      return nullptr;
    }

    std::vector<llama_tokens> end_sequences;
    end_sequences.reserve(natural_end_tag_count);
    for (int32_t i = 0; i < natural_end_tag_count; ++i) {
      const char *tag = natural_end_tags[i];
      if (tag == nullptr || tag[0] == '\0') {
        return nullptr;
      }
      auto sequence = common_tokenize(vocab, tag, false, true);
      if (sequence.empty()) {
        return nullptr;
      }
      end_sequences.push_back(std::move(sequence));
    }

    const auto initial_state = llama_dart_reasoning_budget_initial_state(
        start_tokens, end_sequences, prompt_tokens, prompt_token_count);
    const auto config = std::make_shared<const llama_dart_reasoning_budget_config>(
        llama_dart_reasoning_budget_config{
            vocab, {std::move(start_tokens)}, std::move(end_sequences),
            std::move(forced_tokens), budget_tokens, grammar_replay_end_index});
    llama_dart_budget_sampler_ptr budget(config->make_natural(initial_state),
                                         llama_sampler_free);
    if (budget == nullptr) {
      return static_cast<llama_sampler *>(nullptr);
    }

    auto context = std::unique_ptr<llama_dart_reasoning_budget>(
        new llama_dart_reasoning_budget{std::move(budget), grammar_sampler,
                                      pause_grammar_while_reasoning, config});
    llama_dart_reasoning_budget_sync_forcing(*context);
    return llama_dart_reasoning_budget_wrap(std::move(context));
  });
}
#endif

static struct llama_dart_speculative *llama_dart_speculative_init_impl(
    struct llama_model *target_model, struct llama_model *draft_model,
    struct llama_context *target_context,
    struct llama_context_params context_params,
    const struct llama_dart_speculative_params *dart_params,
    const struct llama_logit_bias *logit_bias, int32_t n_logit_bias,
    bool ignore_eos) {
  llama_dart_exit_creating_call call(nullptr, target_context, draft_model, target_model);
  if (target_context == nullptr) {
    return nullptr;
  }

  llama_dart_speculative_params default_params{};
  const llama_dart_speculative_params &params_input =
      dart_params == nullptr ? default_params : *dart_params;

  std::vector<common_speculative_type> types;
  // The barrier records the message. A typed catch here would be one more
  // place for the defect described at llama_dart_error_record_current.
  try {
    types = llama_dart_speculative_types_from_params(params_input);
  } catch (...) {
    LOG_WRN("%s: failed to resolve speculative types\n", __func__);
    throw;
  }
  const uint32_t type_mask = llama_dart_type_mask_from_types(types);
  if (type_mask == 0 ||
      llama_dart_type_mask_has(type_mask, COMMON_SPECULATIVE_TYPE_NONE)) {
    return nullptr;
  }

  if (llama_dart_count_draft_context_types(type_mask) > 1) {
    LOG_WRN("%s: selected speculative types require more than one draft "
            "context; choose at most one draft model strategy\n",
            __func__);
    return nullptr;
  }

  std::vector<llama_logit_bias> draft_biases;
  std::vector<llama_token> suppressed_tokens;
  if (n_logit_bias != 0 || ignore_eos) {
    const llama_vocab *target_vocab =
        llama_model_get_vocab(llama_get_model(target_context));
    if (target_vocab == nullptr) {
      return nullptr;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(target_vocab);
    std::vector<llama_token> eog_tokens;
    if (ignore_eos) {
      const auto is_eog = [target_vocab](llama_token token) {
        return llama_vocab_is_eog(target_vocab, token);
      };
      const int32_t eog_count =
          llama_dart_collect_eog_tokens(n_vocab, is_eog, nullptr, nullptr, 0);
      if (eog_count < 0) {
        return nullptr;
      }
      eog_tokens.resize(static_cast<size_t>(eog_count));
      llama_dart_collect_eog_tokens(n_vocab, is_eog, nullptr, eog_tokens.data(),
                                    eog_count);
    }
    if (!llama_dart_normalize_speculative_logit_bias(
            logit_bias, n_logit_bias, n_vocab, eog_tokens, draft_biases,
            suppressed_tokens)) {
      LOG_WRN("%s: invalid draft logit biases\n", __func__);
      return nullptr;
    }
  }

  const bool has_mtp =
      llama_dart_type_mask_has(type_mask, COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
  if (has_mtp && !llama_dart_mtp_target_is_empty(target_context)) {
    LOG_WRN("%s: MTP initialization requires empty target memory; reset the "
            "target before initializing MTP and ingest the prompt afterward\n",
            __func__);
    return nullptr;
  }

  common_params_speculative params =
      llama_dart_build_speculative_params(params_input, target_context,
                                          nullptr);

  // Owns what is created from here on, so that neither a failure nor an
  // exception leaves a draft context behind that nothing frees.
  struct deleter {
    void operator()(llama_dart_speculative *created) const {
      llama_dart_speculative_free_object(created);
    }
  };
  std::unique_ptr<llama_dart_speculative, deleter> speculative(
      new llama_dart_speculative());
  speculative->suppressed_tokens = std::move(suppressed_tokens);
  bool attach_draft_sampler =
      !draft_biases.empty() &&
      llama_dart_speculative_supports_draft_logit_sampler(types);

  if (llama_dart_type_mask_has_draft_context(type_mask)) {
    const bool needs_external_draft =
        llama_dart_type_mask_has_non_mtp_draft_context(type_mask);

    llama_model *resolved_draft_model = draft_model;
    if (resolved_draft_model == nullptr && has_mtp && !needs_external_draft) {
      resolved_draft_model = target_model;
    }
    if (resolved_draft_model == nullptr) {
      LOG_WRN("%s: draft model is required for selected speculative types\n",
              __func__);
      return nullptr;
    }

    if (attach_draft_sampler) {
      // A draft vocabulary may be shorter than the target's, and the backend
      // sampler asserts that each token is in range.
      const int32_t n_vocab_draft = llama_vocab_n_tokens(
          llama_model_get_vocab(resolved_draft_model));
      draft_biases.erase(
          std::remove_if(draft_biases.begin(), draft_biases.end(),
                         [n_vocab_draft](const llama_logit_bias &entry) {
                           return entry.token >= n_vocab_draft;
                         }),
          draft_biases.end());
      attach_draft_sampler = !draft_biases.empty();
    }
    if (has_mtp) {
      context_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }
    context_params.n_seq_max = 1;
    context_params.n_rs_seq = 0;
    // A block drafter samples every block output on the backend once a
    // sampler is attached, which the context rejects past
    // n_outputs_max_per_seq.
    llama_dart_apply_speculative_draft_output_limits(
        context_params, types, params.draft.n_max,
        params.draft.backend_sampling || attach_draft_sampler);
    context_params.embeddings = false;
    context_params.ctx_other = target_context;
    llama_dart_disable_draft_moe_cache(context_params);

    call.device_session = true;
    speculative->ctx_dft =
        llama_init_from_model(resolved_draft_model, context_params);
    if (speculative->ctx_dft == nullptr) {
      LOG_WRN("%s: failed to create speculative draft context\n", __func__);
      return nullptr;
    }
    llama_dart_speculative_attach_draft_threadpool(speculative.get(),
                                                   target_context);
  }

  llama_context *ctx_dft = speculative->ctx_dft;
  if (has_mtp) {
    const auto rollback =
        llama_dart_mtp_probe_rollback(target_context, ctx_dft);
    const auto target_rollback = rollback.first;
    const auto draft_rollback = rollback.second;
    const auto can_rollback = [](common_context_seq_rm_type type) {
      return type == COMMON_CONTEXT_SEQ_RM_TYPE_PART ||
             type == COMMON_CONTEXT_SEQ_RM_TYPE_RS;
    };
    if (!can_rollback(target_rollback) || !can_rollback(draft_rollback)) {
      LOG_WRN("%s: unsupported MTP seq_rm type: target=%d, draft=%d\n",
              __func__, (int)target_rollback, (int)draft_rollback);
      return nullptr;
    }
  }
  params.draft.ctx_dft = ctx_dft;
  speculative->target_output_layer_ids =
      llama_dart_speculative_target_output_layer_ids(
          target_model, ctx_dft == nullptr ? nullptr : llama_get_model(ctx_dft));

  // Initialization may change the target's outputs. Freeing resets them once
  // the target is set.
  speculative->ctx_tgt = target_context;
  try {
    speculative->spec = common_speculative_init(params, 1);
  } catch (...) {
    LOG_WRN("%s: failed to initialize common_speculative\n", __func__);
    throw;
  }
  if (speculative->spec == nullptr) {
    return nullptr;
  }
  if (attach_draft_sampler && ctx_dft != nullptr) {
    // Replaces the top-k chain that upstream attaches with backend sampling.
    // The top-k stage keeps the candidate list that the drafters read.
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> chain(
        llama_sampler_chain_init(llama_sampler_chain_default_params()),
        llama_sampler_free);
    llama_sampler_chain_add(
        chain.get(), llama_sampler_init_logit_bias(
                         llama_vocab_n_tokens(llama_model_get_vocab(
                             llama_get_model(ctx_dft))),
                         static_cast<int32_t>(draft_biases.size()),
                         draft_biases.data()));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(10));
    if (llama_set_sampler(ctx_dft, 0, chain.get())) {
      speculative->draft_sampler_chain = chain.release();
    }
  }

  speculative->embedding_requirements =
      llama_dart_speculative_embedding_requirements_for(types);
  speculative->caps_draft_process_outputs =
      llama_dart_type_mask_has(type_mask, COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
  return llama_dart_exit_track_created(
      speculative.release(), llama_dart_speculative_free_object,
      LLAMA_DART_EXIT_STAGE_SESSION, target_context);
}

LLAMADART_API struct llama_dart_speculative *llama_dart_speculative_init(
    struct llama_model *target_model, struct llama_model *draft_model,
    struct llama_context *target_context,
    struct llama_context_params context_params,
    const struct llama_dart_speculative_params *dart_params) {
  return llama_dart_barrier<llama_dart_speculative *>(nullptr, [=] {
    return llama_dart_speculative_init_impl(target_model, draft_model,
                                            target_context, context_params,
                                            dart_params, nullptr, 0, false);
  });
}

LLAMADART_API struct llama_dart_speculative *llama_dart_speculative_init_ext(
    struct llama_model *target_model, struct llama_model *draft_model,
    struct llama_context *target_context,
    struct llama_context_params context_params,
    const struct llama_dart_speculative_params *dart_params,
    const struct llama_logit_bias *logit_bias, int32_t n_logit_bias,
    bool ignore_eos) {
  return llama_dart_barrier<llama_dart_speculative *>(nullptr, [=] {
    return llama_dart_speculative_init_impl(
        target_model, draft_model, target_context, context_params, dart_params,
        logit_bias, n_logit_bias, ignore_eos);
  });
}

LLAMADART_API void
llama_dart_speculative_free(struct llama_dart_speculative *speculative) {
  llama_dart_free_barrier([speculative] {
    llama_dart_exit_release(speculative, llama_dart_speculative_free_object);
  });
}

static void llama_dart_speculative_free_object(void *object) {
  if (!llama_dart_session_destroy(
          object, llama_dart_internal::session_kind::speculative))
    return;
  auto *speculative = static_cast<llama_dart_speculative *>(object);
  // Upstream drafters detach sequence 0 when freed, so the chain is detached
  // first and freed only once nothing can reach it.
  if (speculative->draft_sampler_chain != nullptr &&
      speculative->ctx_dft != nullptr) {
    llama_set_sampler(speculative->ctx_dft, 0, nullptr);
  }
  if (speculative->spec != nullptr) {
    common_speculative_free(speculative->spec);
    speculative->spec = nullptr;
  }
  if (speculative->draft_sampler_chain != nullptr) {
    llama_sampler_free(speculative->draft_sampler_chain);
    speculative->draft_sampler_chain = nullptr;
  }
  if (speculative->ctx_tgt != nullptr) {
    llama_dart_reset_speculative_target_outputs(
        speculative->ctx_tgt, speculative->target_output_layer_ids);
  }
  if (speculative->ctx_dft != nullptr) {
    llama_free(speculative->ctx_dft);
    llama_dart_test_threadpool_event(1);
    speculative->ctx_dft = nullptr;
  }
  delete speculative;
}

LLAMADART_API struct llama_context *
llama_dart_speculative_get_draft_context(
    struct llama_dart_speculative *speculative) {
  if (speculative == nullptr) {
    return nullptr;
  }
  return speculative->ctx_dft;
}

LLAMADART_API bool llama_dart_speculative_need_embd_nextn(
    struct llama_dart_speculative *speculative) {
  return speculative != nullptr &&
         speculative->embedding_requirements.need_embd_nextn;
}

static bool llama_dart_speculative_begin_impl(
    struct llama_dart_speculative *speculative, llama_seq_id seq_id,
    const llama_token *prompt, int32_t prompt_count) {
  llama_dart_exit_work_call call;
  if (speculative == nullptr || speculative->spec == nullptr ||
      prompt_count < 0 || seq_id != 0) {
    return false;
  }

  speculative->prompt.clear();
  speculative->has_last_draft = false;
  if (prompt != nullptr && prompt_count > 0) {
    speculative->prompt.assign(prompt, prompt + prompt_count);
  }

  common_speculative_begin(speculative->spec, seq_id, speculative->prompt);
  return true;
}

LLAMADART_API bool llama_dart_speculative_begin(
    struct llama_dart_speculative *speculative, llama_seq_id seq_id,
    const llama_token *prompt, int32_t prompt_count) {
  return llama_dart_barrier<bool>(false, [=] {
    return llama_dart_speculative_begin_impl(speculative, seq_id, prompt,
                                             prompt_count);
  });
}

static bool llama_dart_speculative_process_batch_impl(
    struct llama_dart_speculative *speculative, struct llama_batch batch) {
  llama_dart_exit_work_call call;
  if (speculative == nullptr || speculative->spec == nullptr) {
    return false;
  }
  if (speculative->caps_draft_process_outputs) {
    batch = llama_dart_cap_batch_outputs(batch, speculative->process_output_mask);
  }
  call.uses_device(speculative);
  return llama_dart_speculative_process_compat(speculative->spec, batch,
                                              speculative->ctx_tgt,
                                              speculative->ctx_dft);
}

LLAMADART_API bool llama_dart_speculative_process_batch(
    struct llama_dart_speculative *speculative, struct llama_batch batch) {
  return llama_dart_barrier<bool>(false, [=] {
    return llama_dart_speculative_process_batch_impl(speculative, batch);
  });
}

#if defined(LLAMADART_TESTING)
static thread_local void (*speculative_internal_accept_hook)() = nullptr;

void llama_dart_test_speculative_set_internal_accept_hook(void (*hook)()) {
  speculative_internal_accept_hook = hook;
}
#endif

static int32_t llama_dart_speculative_draft_impl(
    struct llama_dart_speculative *speculative, llama_seq_id seq_id,
    llama_pos n_past, llama_token id_last, const llama_token *prompt,
    int32_t prompt_count, int32_t draft_token_max, llama_token *out_tokens,
    int32_t out_capacity) {
  llama_dart_exit_work_call call;
  if (speculative == nullptr || speculative->spec == nullptr ||
      out_tokens == nullptr || out_capacity < 0 || prompt_count < 0 ||
      draft_token_max <= 0 || seq_id != 0) {
    if (speculative != nullptr) {
      speculative->has_last_draft = false;
    }
    return -1;
  }

  speculative->prompt.clear();
  if (prompt != nullptr && prompt_count > 0) {
    speculative->prompt.assign(prompt, prompt + prompt_count);
  }
  speculative->draft.clear();
  speculative->has_last_draft = false;
  speculative->draft.reserve(static_cast<size_t>(draft_token_max));

  common_speculative_get_draft_params(speculative->spec, seq_id) = {
      /* .drafting = */ true,
      /* .n_max    = */ draft_token_max,
      /* .n_past   = */ n_past,
      /* .id_last  = */ id_last,
      /* .prompt   = */ &speculative->prompt,
      /* .result   = */ &speculative->draft,
  };

  call.uses_device(speculative, llama_dart_exit_device_use::generation);
  common_speculative_draft(speculative->spec);

  const int32_t limit = std::min(draft_token_max, out_capacity);
  const int32_t count = llama_dart_truncate_suppressed_draft(
      speculative->draft, speculative->suppressed_tokens, limit);
  if (count == 0 && limit > 0 && !speculative->draft.empty()) {
    // The draft began with a suppressed token. The caller does not accept a
    // draft of nothing, so accept it here as the target would.
#if defined(LLAMADART_TESTING)
    if (speculative_internal_accept_hook != nullptr) {
      speculative_internal_accept_hook();
    }
#endif
    common_speculative_accept(speculative->spec, seq_id, 0);
  }
  speculative->has_last_draft = count > 0;
  for (int32_t i = 0; i < count; ++i) {
    out_tokens[i] = speculative->draft[static_cast<size_t>(i)];
  }
  return count;
}

LLAMADART_API int32_t llama_dart_speculative_draft(
    struct llama_dart_speculative *speculative, llama_seq_id seq_id,
    llama_pos n_past, llama_token id_last, const llama_token *prompt,
    int32_t prompt_count, int32_t draft_token_max, llama_token *out_tokens,
    int32_t out_capacity) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_STATUS_EXCEPTION, [=] {
    return llama_dart_speculative_draft_impl(
        speculative, seq_id, n_past, id_last, prompt, prompt_count,
        draft_token_max, out_tokens, out_capacity);
  });
}

static void llama_dart_speculative_accept_impl(
    struct llama_dart_speculative *speculative, llama_seq_id seq_id,
    uint16_t accepted_count) {
  llama_dart_exit_work_call call;
  if (speculative == nullptr || speculative->spec == nullptr || seq_id != 0) {
    return;
  }
  if (!speculative->has_last_draft) {
    return;
  }
  common_speculative_accept(speculative->spec, seq_id, accepted_count);
  speculative->has_last_draft = false;
}

LLAMADART_API void llama_dart_speculative_accept(
    struct llama_dart_speculative *speculative, llama_seq_id seq_id,
    uint16_t accepted_count) {
  llama_dart_void_barrier([=] {
    llama_dart_speculative_accept_impl(speculative, seq_id, accepted_count);
  });
}

static int32_t llama_dart_sampler_sample_and_accept_n_impl(
    struct llama_sampler *sampler, struct llama_context *ctx,
    const int32_t *idxs, int32_t idx_count, const llama_token *draft_tokens,
    int32_t draft_count, llama_token *out_tokens, int32_t out_capacity) {
  llama_dart_exit_work_call call;
  if (sampler == nullptr || ctx == nullptr || idxs == nullptr ||
      draft_tokens == nullptr || out_tokens == nullptr || draft_count < 0 ||
      idx_count != draft_count + 1 || out_capacity < idx_count) {
    return -1;
  }

  int32_t count = 0;
  int32_t i = 0;

  const llama_vocab *vocab = llama_model_get_vocab(llama_get_model(ctx));
  for (; i < draft_count; ++i) {
    const llama_token id = llama_dart_sample_checked(sampler, ctx, idxs[i]);
    out_tokens[count++] = id;
    // As llama.cpp's common_sampler_sample_and_accept_n since v0.6.0: the
    // draft tokens after an end of generation are not output, so the sampler
    // must not accept them. As the last draft token it is still followed by
    // the target's own sample.
    if (draft_tokens[i] != id ||
        (llama_vocab_is_eog(vocab, id) && i + 1 < draft_count)) {
      break;
    }
  }

  if (i == draft_count) {
    const llama_token id = llama_dart_sample_checked(sampler, ctx, idxs[i]);
    out_tokens[count++] = id;
  }

  return count;
}

LLAMADART_API int32_t llama_dart_sampler_sample_and_accept_n(
    struct llama_sampler *sampler, struct llama_context *ctx,
    const int32_t *idxs, int32_t idx_count, const llama_token *draft_tokens,
    int32_t draft_count, llama_token *out_tokens, int32_t out_capacity) {
  return llama_dart_barrier<int32_t>(LLAMA_DART_STATUS_EXCEPTION, [=] {
    return llama_dart_sampler_sample_and_accept_n_impl(
        sampler, ctx, idxs, idx_count, draft_tokens, draft_count, out_tokens,
        out_capacity);
  });
}

LLAMADART_API uint32_t llama_dart_asr_stream_api_version(void) {
  return LLAMA_DART_ASR_STREAM_API_VERSION;
}

LLAMADART_API uint32_t llama_dart_asr_stream_supported_modes(void) {
  return llama_dart_asr_stream_mode_bit(
             LLAMA_DART_ASR_STREAM_MODE_TOKEN_DELAY) |
         llama_dart_asr_stream_mode_bit(
             LLAMA_DART_ASR_STREAM_MODE_PROMPTED_CHUNKS);
}

LLAMADART_API struct llama_dart_asr_stream_params
llama_dart_asr_stream_params_default(void) {
  llama_dart_asr_stream_params params{};
  params.struct_size = sizeof(params);
  params.max_buffered_ms = llama_dart_asr_stream_default_buffered_ms;
  params.sequence_id = 0;
  return params;
}

struct llama_dart_asr_stream {
  llama_dart_internal::session_lifetime lifetime{
      this, llama_dart_internal::session_kind::asr_stream};
  llama_context *llama = nullptr;
  mtmd_context *mtmd = nullptr;
  mtmd_audio_stream *upstream = nullptr;
  llama_sampler *sampler = nullptr;
  llama_dart_asr_stream_mode mode = LLAMA_DART_ASR_STREAM_MODE_NONE;
  llama_seq_id sequence_id = 0;
  std::vector<llama_token> prompt;
  std::vector<llama_logit_bias> logit_bias;
  llama_dart_asr_input_meter meter;
  llama_dart_asr_text_buffer text;
  std::atomic<bool> cancel_requested{false};
  const int8_t *cancel_flag = nullptr;
  llama_dart_asr_stream_state state = LLAMA_DART_ASR_STREAM_STATE_NEEDS_AUDIO;
  llama_dart_asr_step_state step;
  bool sequence_started = false;
  bool stepped = false;
  llama_token last_token = LLAMA_TOKEN_NULL;
  llama_pos n_past = 0;
  int32_t segment_breaks = 0;
  int32_t tokens_sampled = 0;
  std::string error;

  llama_dart_asr_stream(size_t capacity_samples, size_t step_samples)
      : meter(capacity_samples, step_samples) {}
  ~llama_dart_asr_stream();

#if defined(LLAMADART_TESTING)
  llama_dart_asr_test_input test_input{};
#endif
};

#if defined(LLAMADART_TESTING)
static thread_local const llama_dart_asr_test_hooks *asr_test_hooks = nullptr;
static thread_local llama_dart_asr_test_projector *asr_test_projector = nullptr;

void llama_dart_test_asr_set_hooks(const llama_dart_asr_test_hooks *hooks) {
  asr_test_hooks = hooks;
}

mtmd_context *
llama_dart_test_asr_set_projector(llama_dart_asr_test_projector *projector) {
  asr_test_projector = projector;
  return reinterpret_cast<mtmd_context *>(projector);
}

static bool llama_dart_asr_is_test_projector(const mtmd_context *mtmd) {
  return asr_test_projector != nullptr &&
         static_cast<const void *>(asr_test_projector) == mtmd;
}

llama_dart_asr_stream *
llama_dart_test_asr_input_stream(const llama_dart_asr_test_input *input,
                                llama_context *ctx) {
  const auto mode = LLAMA_DART_ASR_STREAM_MODE_PROMPTED_CHUNKS;
  auto stream = std::make_unique<llama_dart_asr_stream>(
      3 * llama_dart_asr_stream_step_samples(mode),
      llama_dart_asr_stream_step_samples(mode));
  stream->test_input = *input;
  if (ctx != nullptr) {
    stream->llama = ctx;
    stream->sampler = llama_sampler_init_greedy();
    stream->sequence_started = true;
  }
  return stream.release();
}
#endif

static bool llama_dart_asr_cancelled(llama_dart_asr_stream *stream) {
  return llama_dart_linux_exit_requested() ||
         llama_dart_tts_cancel_observed(&stream->cancel_requested,
                                        stream->cancel_flag);
}

// The audio stream and the sequence are released when a session ends, so a
// finished session holds no backend memory.
static void llama_dart_asr_release(llama_dart_asr_stream *stream) {
  if (stream->upstream != nullptr) {
#if defined(LLAMADART_TESTING)
    if (asr_test_hooks != nullptr &&
        asr_test_hooks->before_release != nullptr) {
      asr_test_hooks->before_release(stream, asr_test_hooks->data);
    }
#endif
    mtmd_audio_stream_free(stream->upstream);
    stream->upstream = nullptr;
  }
  if (stream->sampler != nullptr) {
    llama_sampler_free(stream->sampler);
    stream->sampler = nullptr;
  }
  if (stream->sequence_started) {
    llama_memory_seq_rm(llama_get_memory(stream->llama), stream->sequence_id, 0,
                        -1);
    stream->sequence_started = false;
  }
  stream->meter.clear();
  stream->cancel_flag = nullptr;
}

// A session that init abandons, such as one whose upstream stream opened and
// whose sampler then threw, still owns them.
llama_dart_asr_stream::~llama_dart_asr_stream() {
  try {
    llama_dart_asr_release(this);
  } catch (...) {
  }
}

static llama_dart_asr_stream_status
llama_dart_asr_end(llama_dart_asr_stream *stream,
                   llama_dart_asr_stream_state state,
                   llama_dart_asr_stream_status status, const char *message) {
  stream->state = state;
  stream->error = message != nullptr ? message : "";
  stream->text.finish();
  llama_dart_asr_release(stream);
  return status;
}

static llama_dart_asr_stream_status
llama_dart_asr_fail(llama_dart_asr_stream *stream, const char *message) {
  return llama_dart_asr_end(stream, LLAMA_DART_ASR_STREAM_STATE_FAILED,
                            LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR,
                            message != nullptr ? message
                                               : "unknown ASR stream error");
}

static llama_dart_asr_stream_status
llama_dart_asr_error(llama_dart_asr_stream *stream,
                     llama_dart_asr_stream_status status, const char *message) {
  stream->error = message;
  return status;
}

static void llama_dart_asr_write_progress(
    const llama_dart_asr_stream *stream,
    llama_dart_asr_stream_progress *progress) {
  progress->state = stream->state;
  progress->segment_breaks = stream->segment_breaks;
  progress->tokens_sampled = stream->tokens_sampled;
  progress->samples_buffered = static_cast<int64_t>(stream->meter.buffered());
  progress->samples_consumed = stream->step.samples_consumed;
  progress->text_available = static_cast<int64_t>(stream->text.available());
}

}

// An exception fails the session like any other upstream error, so that the
// next step does not continue it.
template <typename Call>
static llama_dart_asr_stream_status
llama_dart_asr_barrier(llama_dart_asr_stream *stream, Call &&call) noexcept {
  const llama_dart_asr_stream_status status =
      llama_dart_barrier(LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR, call);
  if (stream != nullptr && llama_dart_error.set) {
    // Releasing the session calls llama.cpp again, which the process refuses
    // once it is exiting.
    try {
      llama_dart_exit_work_call call;
      llama_dart_asr_fail(stream, llama_dart_error.message);
    } catch (...) {
      stream->state = LLAMA_DART_ASR_STREAM_STATE_FAILED;
    }
  }
  return status;
}

extern "C" {

// The tokens of the model's "asr" chat template, rendered as upstream's
// server does for live ASR: no messages and a generation prompt.
static std::vector<llama_token>
llama_dart_asr_render_prompt(const llama_model *model) {
  const char *source = llama_model_chat_template(model, "asr");
  if (source == nullptr) {
    return {};
  }
  const llama_vocab *vocab = llama_model_get_vocab(model);
  const llama_token bos = llama_vocab_bos(vocab);
  const common_chat_template tmpl(
      source, bos == LLAMA_TOKEN_NULL ? "" : common_token_to_piece(vocab, bos, true),
      "");
  jinja::context context(tmpl.source());
  jinja::global_from_json(context,
                          common_json{
                              {"bos_token", tmpl.bos_token()},
                              {"messages", common_json::array()},
                              {"add_generation_prompt", true},
                          },
                          false);
  jinja::runtime runtime(context);
  const std::string prompt =
      jinja::runtime::gather_string_parts(runtime.execute(tmpl.prog))
          ->as_string()
          .str();
  return common_tokenize(vocab, prompt, false, true);
}

struct llama_dart_asr_probe {
  llama_dart_asr_stream_status status =
      LLAMA_DART_ASR_STREAM_STATUS_UNSUPPORTED;
  llama_dart_asr_stream_mode mode = LLAMA_DART_ASR_STREAM_MODE_NONE;
  std::vector<llama_token> prompt;
  int64_t delay_tokens = 0;
  int64_t required_batch = 0;
  int64_t context_tokens = 0;
  std::string reason;
};

// What the loaded model can do: the refusals shared by get_info and init.
static llama_dart_asr_probe llama_dart_asr_probe_model_impl(
    const llama_context *llama, const mtmd_context *mtmd,
    uint32_t accepted_modes) {
  llama_dart_asr_probe probe;
  const llama_model *model = llama_get_model(llama);
#if defined(LLAMADART_TESTING)
  const bool test_projector = llama_dart_asr_is_test_projector(mtmd);
  mtmd_helper_cap cap{};
  if (test_projector) {
    cap.audio_stream = true;
  } else {
    cap = mtmd_helper_get_capabilities(model, mtmd);
  }
#else
  const mtmd_helper_cap cap = mtmd_helper_get_capabilities(model, mtmd);
#endif
  const bool has_asr_template =
      llama_model_chat_template(model, "asr") != nullptr;
  const bool supports_audio_stream =
#if defined(LLAMADART_TESTING)
      test_projector ||
#endif
      mtmd_support_audio_stream(mtmd);
  const llama_dart_asr_stream_mode mode = llama_dart_asr_stream_classify(
      supports_audio_stream && cap.audio_stream, cap.chat,
      has_asr_template);
  if (mode == LLAMA_DART_ASR_STREAM_MODE_NONE) {
    probe.reason = cap.audio_stream
                       ? "the model only prefills a chat turn from audio and "
                         "writes its text after it"
                       : "the projector has no live transcription stream";
    return probe;
  }
  if (llama_dart_asr_stream_accepted_mode(mode, accepted_modes) ==
      LLAMA_DART_ASR_STREAM_MODE_NONE) {
    probe.reason = "the live transcription mode is not in accepted_modes";
    return probe;
  }
  const int32_t sample_rate =
#if defined(LLAMADART_TESTING)
      test_projector ? llama_dart_asr_stream_sample_rate :
#endif
      mtmd_get_audio_sample_rate(mtmd);
  if (sample_rate != llama_dart_asr_stream_sample_rate) {
    probe.reason = "live transcription takes 16 kHz audio";
    return probe;
  }
  const bool mrope =
#if defined(LLAMADART_TESTING)
      test_projector ? asr_test_projector->mrope :
#endif
      mtmd_decode_use_mrope(mtmd);
  if (mrope) {
    probe.reason = "live transcription does not drive M-RoPE decoders";
    return probe;
  }
  probe.mode = mode;
  if (mode == LLAMA_DART_ASR_STREAM_MODE_PROMPTED_CHUNKS) {
    probe.prompt = llama_dart_asr_render_prompt(model);
    if (probe.prompt.empty()) {
      probe.mode = LLAMA_DART_ASR_STREAM_MODE_NONE;
      probe.reason = "the asr chat template rendered no prompt";
      return probe;
    }
  } else {
    probe.delay_tokens = llama_model_n_tokens_delay(model);
  }
  probe.required_batch = llama_dart_asr_stream_required_batch(
      mode, static_cast<int64_t>(probe.prompt.size()), probe.delay_tokens);
  probe.context_tokens = llama_n_ctx_seq(llama);
  if (llama_n_batch(llama) < probe.required_batch) {
    probe.mode = LLAMA_DART_ASR_STREAM_MODE_NONE;
    probe.reason = "n_batch is below the " +
                   std::to_string(probe.required_batch) +
                   " rows of the first batch";
    return probe;
  }
  if (probe.context_tokens < probe.required_batch) {
    probe.mode = LLAMA_DART_ASR_STREAM_MODE_NONE;
    probe.reason = "the context is smaller than the first batch";
    return probe;
  }
  probe.status = LLAMA_DART_ASR_STREAM_STATUS_OK;
  return probe;
}

static llama_dart_asr_probe
llama_dart_asr_probe_model(const llama_context *llama, const mtmd_context *mtmd,
                          uint32_t accepted_modes) {
  auto probe = llama_dart_asr_probe_model_impl(llama, mtmd, accepted_modes);
#if defined(LLAMADART_TESTING)
  if (llama_dart_asr_is_test_projector(mtmd)) {
    asr_test_projector->probe_reason = probe.reason;
  }
#endif
  return probe;
}

static llama_dart_asr_stream_status llama_dart_asr_stream_get_info_impl(
    const llama_context *llama, const mtmd_context *mtmd,
    uint32_t accepted_modes, llama_dart_asr_stream_info *out_info) {
  llama_dart_exit_call call;
  if (llama == nullptr || mtmd == nullptr || out_info == nullptr ||
      out_info->struct_size < sizeof(*out_info)) {
    return LLAMA_DART_ASR_STREAM_STATUS_INVALID_ARGUMENT;
  }
  const llama_dart_asr_probe probe =
      llama_dart_asr_probe_model(llama, mtmd, accepted_modes);
  if (probe.status != LLAMA_DART_ASR_STREAM_STATUS_OK) {
    return probe.status;
  }
  const bool token_delay = probe.mode == LLAMA_DART_ASR_STREAM_MODE_TOKEN_DELAY;
  out_info->api_version = LLAMA_DART_ASR_STREAM_API_VERSION;
  out_info->mode = probe.mode;
  out_info->sample_rate = llama_dart_asr_stream_sample_rate;
  out_info->channels = 1;
  out_info->text_interval_ms = token_delay ? llama_dart_asr_token_delay_row_ms
                                           : llama_dart_asr_chunk_ms;
  out_info->delay_ms =
      token_delay ? static_cast<int32_t>(probe.delay_tokens) *
                        llama_dart_asr_token_delay_row_ms
                  : llama_dart_asr_chunk_ms;
  out_info->max_session_ms =
      token_delay ? llama_dart_asr_stream_max_session_ms(
                        probe.context_tokens, probe.required_batch)
                  : 0;
  return LLAMA_DART_ASR_STREAM_STATUS_OK;
}

LLAMADART_API enum llama_dart_asr_stream_status llama_dart_asr_stream_get_info(
    const struct llama_context *llama, const struct mtmd_context *mtmd,
    uint32_t accepted_modes, struct llama_dart_asr_stream_info *out_info) {
  return llama_dart_barrier(LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR, [=] {
    return llama_dart_asr_stream_get_info_impl(llama, mtmd, accepted_modes,
                                               out_info);
  });
}

// Opens the audio stream and its sampler, and clears the sequence.
static bool llama_dart_asr_begin(llama_dart_asr_stream *stream) {
  mtmd_audio_stream_params params = mtmd_audio_stream_params_default();
  params.prompt = stream->prompt.empty() ? nullptr : stream->prompt.data();
  params.n_prompt = stream->prompt.size();
  stream->upstream = mtmd_audio_stream_init(stream->mtmd, params);
  if (stream->upstream == nullptr) {
    return false;
  }
  stream->sampler =
      llama_sampler_chain_init(llama_sampler_chain_default_params());
  if (stream->sampler == nullptr) {
    return false;
  }
  if (!stream->logit_bias.empty()) {
    llama_sampler_chain_add(
        stream->sampler,
        llama_sampler_init_logit_bias(
            llama_vocab_n_tokens(llama_model_get_vocab(
                llama_get_model(stream->llama))),
            static_cast<int32_t>(stream->logit_bias.size()),
            stream->logit_bias.data()));
  }
  llama_sampler_chain_add(stream->sampler, llama_sampler_init_greedy());
  llama_memory_seq_rm(llama_get_memory(stream->llama), stream->sequence_id, 0,
                      -1);
  stream->sequence_started = true;
  return true;
}

static llama_dart_asr_stream *llama_dart_asr_stream_init_impl(
    llama_context *llama, mtmd_context *mtmd, uint32_t accepted_modes,
    const llama_dart_asr_stream_params *params,
    llama_dart_asr_stream_status *out_status) {
  llama_dart_exit_creating_call call(nullptr, llama, mtmd);
  const auto report = [&](llama_dart_asr_stream_status status) {
    if (out_status != nullptr) {
      *out_status = status;
    }
  };
  report(LLAMA_DART_ASR_STREAM_STATUS_INVALID_ARGUMENT);
  const llama_dart_asr_stream_params defaults =
      llama_dart_asr_stream_params_default();
  if (params == nullptr) {
    params = &defaults;
  }
  if (llama == nullptr || mtmd == nullptr ||
      params->struct_size < sizeof(*params) || params->max_buffered_ms <= 0 ||
      params->sequence_id < 0 ||
      static_cast<uint32_t>(params->sequence_id) >= llama_n_seq_max(llama)) {
    return nullptr;
  }
  size_t capacity = 0;
  size_t max_samples = std::vector<float>().max_size();
#if defined(LLAMADART_TESTING)
  if (asr_test_hooks != nullptr) {
    max_samples = std::min(max_samples, asr_test_hooks->max_buffer_samples);
  }
#endif
  if (!llama_dart_asr_stream_buffer_capacity(params->max_buffered_ms,
                                             max_samples, &capacity)) {
    return nullptr;
  }
  llama_dart_asr_probe probe =
      llama_dart_asr_probe_model(llama, mtmd, accepted_modes);
  if (probe.status != LLAMA_DART_ASR_STREAM_STATUS_OK) {
    report(probe.status);
    return nullptr;
  }
#if defined(LLAMADART_TESTING)
  if (llama_dart_asr_is_test_projector(mtmd)) {
    GGML_ASSERT(probe.prompt.empty() &&
                "the ASR probe fixture cannot supply prompt logit bias");
    report(LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR);
    return nullptr;
  }
#endif
  auto stream = std::make_unique<llama_dart_asr_stream>(
      capacity, llama_dart_asr_stream_step_samples(probe.mode));
  stream->llama = llama;
  stream->mtmd = mtmd;
  stream->mode = probe.mode;
  stream->sequence_id = params->sequence_id;
  stream->prompt = std::move(probe.prompt);
  if (!stream->prompt.empty()) {
    stream->logit_bias.resize(
        std::max(0, mtmd_helper_audio_stream_get_logit_bias(
                        mtmd, llama_get_model(llama), nullptr, 0)));
    mtmd_helper_audio_stream_get_logit_bias(
        mtmd, llama_get_model(llama), stream->logit_bias.data(),
        static_cast<int32_t>(stream->logit_bias.size()));
  }
  call.device_session = true;
  if (!llama_dart_asr_begin(stream.get())) {
    llama_dart_asr_release(stream.get());
    report(LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR);
    return nullptr;
  }
#if defined(LLAMADART_TESTING)
  if (asr_test_hooks != nullptr && asr_test_hooks->before_track != nullptr) {
    asr_test_hooks->before_track(asr_test_hooks->data);
  }
#endif
  // track_created owns the session from here: it frees it when tracking
  // throws, and a closing owner takes it through the registry entry.
  llama_dart_asr_stream *created = llama_dart_exit_track_created(
      stream.release(), llama_dart_asr_stream_free_object,
      LLAMA_DART_EXIT_STAGE_SESSION, llama, mtmd);
  report(created == nullptr ? LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR
                            : LLAMA_DART_ASR_STREAM_STATUS_OK);
  return created;
}

LLAMADART_API struct llama_dart_asr_stream *llama_dart_asr_stream_init(
    struct llama_context *llama, struct mtmd_context *mtmd,
    uint32_t accepted_modes, const struct llama_dart_asr_stream_params *params,
    enum llama_dart_asr_stream_status *out_status) {
  llama_dart_asr_stream *stream =
      llama_dart_barrier<llama_dart_asr_stream *>(nullptr, [=] {
        return llama_dart_asr_stream_init_impl(llama, mtmd, accepted_modes,
                                               params, out_status);
      });
  if (stream == nullptr && llama_dart_error.set && out_status != nullptr) {
    *out_status = LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR;
  }
  return stream;
}

LLAMADART_API void
llama_dart_asr_stream_free(struct llama_dart_asr_stream *stream) {
  llama_dart_free_barrier([stream] {
    llama_dart_exit_release(stream, llama_dart_asr_stream_free_object);
  });
}

static void llama_dart_asr_stream_free_object(void *object) {
  if (!llama_dart_session_destroy(
          object, llama_dart_internal::session_kind::asr_stream))
    return;
  auto *stream = static_cast<llama_dart_asr_stream *>(object);
  llama_dart_asr_release(stream);
  delete stream;
}

static bool llama_dart_asr_active(const llama_dart_asr_stream *stream) {
  return stream->state == LLAMA_DART_ASR_STREAM_STATE_NEEDS_AUDIO ||
         stream->state == LLAMA_DART_ASR_STREAM_STATE_WORKING;
}

static llama_dart_asr_stream_status
llama_dart_asr_push_impl(llama_dart_asr_stream *stream, const float *samples,
                         size_t sample_count, size_t *out_accepted) {
  llama_dart_exit_work_call call;
  if (stream == nullptr || out_accepted == nullptr ||
      (samples == nullptr && sample_count > 0)) {
    return LLAMA_DART_ASR_STREAM_STATUS_INVALID_ARGUMENT;
  }
  *out_accepted = 0;
  if (!llama_dart_asr_active(stream) || stream->step.input_finished) {
    return llama_dart_asr_error(stream,
                                LLAMA_DART_ASR_STREAM_STATUS_INVALID_STATE,
                                "the ASR stream takes no more audio");
  }
  for (size_t i = 0; i < sample_count; ++i) {
    if (!std::isfinite(samples[i])) {
      return llama_dart_asr_error(
          stream, LLAMA_DART_ASR_STREAM_STATUS_INVALID_ARGUMENT,
          "audio samples must be finite");
    }
  }
#if defined(LLAMADART_TESTING)
  if (asr_test_hooks != nullptr &&
      asr_test_hooks->before_queue_insert != nullptr) {
    asr_test_hooks->before_queue_insert();
  }
#endif
  *out_accepted = stream->meter.accept(samples, sample_count);
  if (*out_accepted > 0) {
    stream->state = LLAMA_DART_ASR_STREAM_STATE_WORKING;
  }
  return LLAMA_DART_ASR_STREAM_STATUS_OK;
}

LLAMADART_API enum llama_dart_asr_stream_status llama_dart_asr_stream_push(
    struct llama_dart_asr_stream *stream, const float *samples,
    size_t sample_count, size_t *out_accepted) {
  return llama_dart_asr_barrier(stream, [=] {
    return llama_dart_asr_push_impl(stream, samples, sample_count,
                                    out_accepted);
  });
}

LLAMADART_API enum llama_dart_asr_stream_status
llama_dart_asr_stream_finish(struct llama_dart_asr_stream *stream) {
  return llama_dart_asr_barrier(stream, [=] {
    llama_dart_exit_work_call call;
    if (stream == nullptr) {
      return LLAMA_DART_ASR_STREAM_STATUS_INVALID_ARGUMENT;
    }
    if (!llama_dart_asr_active(stream) || stream->step.input_finished) {
      return llama_dart_asr_error(stream,
                                  LLAMA_DART_ASR_STREAM_STATUS_INVALID_STATE,
                                  "the ASR stream input is already finished");
    }
    stream->step.input_finished = true;
    stream->state = LLAMA_DART_ASR_STREAM_STATE_WORKING;
    return LLAMA_DART_ASR_STREAM_STATUS_OK;
  });
}

static auto llama_dart_asr_prepare_decode(llama_dart_asr_stream *stream,
                                         int32_t rows) {
  llama_context *ctx = stream->llama;
  const float *embd =
#if defined(LLAMADART_TESTING)
      stream->test_input.embeddings != nullptr ? stream->test_input.embeddings :
#endif
      mtmd_audio_stream_get_output_embd(stream->upstream);
  std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
      llama_batch_ext_init(ctx), llama_batch_ext_free);
  struct batch_ops {
    llama_batch_ext *batch;
#if defined(LLAMADART_TESTING)
    bool fail_fill = false;
#endif

    int32_t add_embd(llama_seq_id sequence, llama_embd row) const {
      return llama_batch_ext_add_embd(batch, sequence, row);
    }
    bool set_pos(int32_t idx, const llama_pos *pos) const {
      return llama_batch_ext_set_pos(batch, idx, pos);
    }
    bool set_output(int32_t idx, bool output) const {
      const bool set = llama_batch_ext_set_output_logits(batch, idx, output);
#if defined(LLAMADART_TESTING)
      // Leave a decodable batch behind if the caller forgets to discard it.
      return set && !(fail_fill && output);
#else
      return set;
#endif
    }
  } ops{batch.get()};
#if defined(LLAMADART_TESTING)
  ops.fail_fill = stream->test_input.fail_fill;
#endif
  const size_t n_embd = llama_model_n_embd_inp(llama_get_model(ctx));
  if (batch && !llama_dart_asr_fill_rows(ops, embd, rows, n_embd,
                                       stream->sequence_id, stream->n_past)) {
    batch.reset();
  }
  return [ctx, batch = std::move(batch)] {
    return batch ? llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())
                 : -1;
  };
}

#if defined(LLAMADART_TESTING)
int32_t llama_dart_test_asr_decode_rows(
    llama_context *ctx, llama_seq_id sequence_id, llama_pos n_past,
    const float *embeddings, int32_t rows, bool fail_fill) {
  llama_dart_asr_stream stream(0, 1);
  stream.llama = ctx;
  stream.sequence_id = sequence_id;
  stream.n_past = n_past;
  stream.test_input.embeddings = embeddings;
  stream.test_input.fail_fill = fail_fill;
  return llama_dart_asr_prepare_decode(&stream, rows)();
}
#endif

static llama_dart_asr_stream_status
llama_dart_asr_step_impl(llama_dart_asr_stream *stream,
                         llama_dart_asr_stream_progress *progress) {
  llama_dart_exit_work_call call;
  if (stream == nullptr || progress == nullptr ||
      progress->struct_size < sizeof(*progress)) {
    return LLAMA_DART_ASR_STREAM_STATUS_INVALID_ARGUMENT;
  }
  const auto done = [&](llama_dart_asr_stream_status status) {
    llama_dart_asr_write_progress(stream, progress);
    return status;
  };
  if (!llama_dart_asr_active(stream)) {
    return done(stream->state == LLAMA_DART_ASR_STREAM_STATE_CANCELLED
                    ? LLAMA_DART_ASR_STREAM_STATUS_CANCELLED
                    : llama_dart_asr_error(
                          stream, LLAMA_DART_ASR_STREAM_STATUS_INVALID_STATE,
                          "the ASR stream has ended"));
  }
  if (llama_dart_asr_cancelled(stream)) {
    return done(llama_dart_asr_end(
        stream, LLAMA_DART_ASR_STREAM_STATE_CANCELLED,
        LLAMA_DART_ASR_STREAM_STATUS_CANCELLED, "ASR stream cancelled"));
  }

  int32_t rows = 0;
  // Most steps only buffer audio. Upstream reaches a new encoder graph on the
  // first step, which can hold leading silence, on a flush, or on a step that
  // fails or returns rows. The decode below marks a step that returns rows.
  bool encodes = false;
  const llama_dart_asr_feed_outcome outcome =
      llama_dart_asr_step_feed_and_encode(
          stream->meter, stream->step,
          [&](const float *chunk, size_t count) {
#if defined(LLAMADART_TESTING)
            const auto &input = stream->test_input;
            if (input.push != nullptr) {
              return input.push(input.data, chunk, count) == 0;
            }
#endif
            return mtmd_audio_stream_push(stream->upstream, chunk, count) == 0;
          },
          [&]() {
            encodes = true;
#if defined(LLAMADART_TESTING)
            const auto &input = stream->test_input;
            if (input.flush != nullptr) {
              return input.flush(input.data) == 0;
            }
#endif
            return mtmd_audio_stream_flush(stream->upstream, true) == 0;
          },
          [&]() {
            if (!std::exchange(stream->stepped, true) || encodes) call.uses_device(stream);
#if defined(LLAMADART_TESTING)
            const auto &input = stream->test_input;
            if (input.step != nullptr) {
              return input.step(input.data);
            }
#endif
            return mtmd_audio_stream_step(stream->upstream, stream->last_token);
          },
          &rows);
  switch (outcome) {
  case llama_dart_asr_feed_outcome::failed_push:
  case llama_dart_asr_feed_outcome::failed_flush:
    return done(llama_dart_asr_fail(stream, "the audio stream has ended"));
  case llama_dart_asr_feed_outcome::failed_step:
    call.uses_device(stream);
    return done(llama_dart_asr_fail(stream, "audio stream step failed"));
  case llama_dart_asr_feed_outcome::finished:
    return done(llama_dart_asr_end(stream, LLAMA_DART_ASR_STREAM_STATE_FINISHED,
                                   LLAMA_DART_ASR_STREAM_STATUS_OK, ""));
  case llama_dart_asr_feed_outcome::needs_audio:
    stream->state =
        stream->meter.buffered() > 0 || stream->step.input_finished
            ? LLAMA_DART_ASR_STREAM_STATE_WORKING
            : LLAMA_DART_ASR_STREAM_STATE_NEEDS_AUDIO;
    return done(LLAMA_DART_ASR_STREAM_STATUS_OK);
  case llama_dart_asr_feed_outcome::rows_ready:
    break;
  }

  if (
#if defined(LLAMADART_TESTING)
      stream->upstream != nullptr &&
#endif
      mtmd_audio_stream_is_seq_start(stream->upstream)) {
    llama_memory_seq_rm(llama_get_memory(stream->llama), stream->sequence_id, 0,
                        -1);
    stream->n_past = 0;
    if (stream->tokens_sampled > 0) {
#if defined(LLAMADART_TESTING)
      if (asr_test_hooks != nullptr &&
          !asr_test_hooks->old_segment_tail.empty()) {
        const auto piece = asr_test_hooks->old_segment_tail;
        stream->text.append(piece.data(), piece.size());
      }
#endif
      stream->text.discard_incomplete();
#if defined(LLAMADART_TESTING)
      if (asr_test_hooks != nullptr &&
          !asr_test_hooks->new_segment_head.empty()) {
        const auto piece = asr_test_hooks->new_segment_head;
        stream->text.append(piece.data(), piece.size());
      }
#endif
      ++stream->segment_breaks;
    }
  }
  if (static_cast<int64_t>(stream->n_past) + rows >
      static_cast<int64_t>(llama_n_ctx_seq(stream->llama))) {
    return done(llama_dart_asr_end(
        stream, LLAMA_DART_ASR_STREAM_STATE_FINISHED,
        LLAMA_DART_ASR_STREAM_STATUS_CONTEXT_FULL,
        "the context has no room for more audio"));
  }
  if (static_cast<int64_t>(rows) > llama_n_batch(stream->llama)) {
    return done(llama_dart_asr_fail(stream, "the audio rows exceed n_batch"));
  }

  call.uses_device(stream, llama_dart_exit_device_use::generation);
  auto decode = llama_dart_asr_prepare_decode(stream, rows);
  const auto synchronize = [stream] {
    llama_synchronize(stream->llama);
#if defined(LLAMADART_TESTING)
    if (stream->test_input.after_synchronize != nullptr) {
      stream->test_input.after_synchronize(stream->test_input.data);
    }
#endif
  };
  int32_t decoded = 0;
  llama_token sampled = LLAMA_TOKEN_NULL;
  // Keep decode and sampling under the step's exit guard through sync.
  // The outer ASR barrier needs the original exception to fail the session.
  try {
    decoded = decode();
#if defined(LLAMADART_TESTING)
    if (stream->test_input.after_decode != nullptr) {
      stream->test_input.after_decode(stream->test_input.data);
    }
#endif
    if (decoded == 0) {
      sampled = llama_sampler_sample(stream->sampler, stream->llama, -1);
    }
  } catch (...) {
    try {
      synchronize();
    } catch (...) {
    }
    throw;
  }
  synchronize();
  if (decoded == 1) {
    return done(llama_dart_asr_end(
        stream, LLAMA_DART_ASR_STREAM_STATE_FINISHED,
        LLAMA_DART_ASR_STREAM_STATUS_CONTEXT_FULL,
        "the context has no room for more audio"));
  }
  if (decoded != 0) {
    return done(llama_dart_asr_fail(stream, "decoding the audio rows failed"));
  }
  if (sampled == LLAMA_TOKEN_NULL) {
    return done(llama_dart_asr_fail(stream, "token sampling failed"));
  }
  stream->n_past += rows;
  stream->last_token = sampled;
  ++stream->tokens_sampled;

  const llama_vocab *vocab = llama_model_get_vocab(llama_get_model(stream->llama));
  if (llama_vocab_is_eog(vocab, sampled)) {
    return done(llama_dart_asr_end(stream, LLAMA_DART_ASR_STREAM_STATE_FINISHED,
                                   LLAMA_DART_ASR_STREAM_STATUS_OK,
                                   "the model ended the transcript"));
  }
  // The model emits pad and word-boundary tokens between words.
  if (!llama_vocab_is_control(vocab, sampled)) {
    char piece[256];
    const int32_t length =
        llama_token_to_piece(vocab, sampled, piece, sizeof(piece), 0, false);
    if (length > 0) {
      stream->text.append(piece, static_cast<size_t>(length));
    } else if (length < 0) {
      std::string large(static_cast<size_t>(-length), '\0');
      const int32_t written = llama_token_to_piece(
          vocab, sampled, large.data(), static_cast<int32_t>(large.size()), 0,
          false);
      if (written > 0) {
        stream->text.append(large.data(), static_cast<size_t>(written));
      }
    }
  }
  stream->state = LLAMA_DART_ASR_STREAM_STATE_WORKING;
  return done(LLAMA_DART_ASR_STREAM_STATUS_OK);
}

LLAMADART_API enum llama_dart_asr_stream_status llama_dart_asr_stream_step(
    struct llama_dart_asr_stream *stream,
    struct llama_dart_asr_stream_progress *out_progress) {
  return llama_dart_asr_barrier(
      stream, [=] { return llama_dart_asr_step_impl(stream, out_progress); });
}

LLAMADART_API enum llama_dart_asr_stream_status llama_dart_asr_stream_read_text(
    struct llama_dart_asr_stream *stream, char *out, size_t capacity,
    size_t *out_len) {
  return llama_dart_barrier(LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR, [=] {
    llama_dart_exit_call call;
    if (stream == nullptr || out_len == nullptr ||
        (out != nullptr && capacity < 4)) {
      return LLAMA_DART_ASR_STREAM_STATUS_INVALID_ARGUMENT;
    }
    *out_len = out == nullptr ? stream->text.available()
                              : stream->text.read(out, capacity);
    return LLAMA_DART_ASR_STREAM_STATUS_OK;
  });
}

LLAMADART_API void
llama_dart_asr_stream_cancel(struct llama_dart_asr_stream *stream) {
  if (stream != nullptr) {
    stream->cancel_requested.store(true, std::memory_order_release);
  }
}

LLAMADART_API enum llama_dart_asr_stream_status
llama_dart_asr_stream_set_cancel_flag(struct llama_dart_asr_stream *stream,
                                      const int8_t *flag) {
  return llama_dart_barrier(LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR, [=] {
    llama_dart_exit_call call;
    if (stream == nullptr || flag == nullptr) {
      return LLAMA_DART_ASR_STREAM_STATUS_INVALID_ARGUMENT;
    }
    if (!llama_dart_asr_active(stream)) {
      return llama_dart_asr_error(stream,
                                  LLAMA_DART_ASR_STREAM_STATUS_INVALID_STATE,
                                  "no ASR stream is active");
    }
    stream->cancel_flag = flag;
    return LLAMA_DART_ASR_STREAM_STATUS_OK;
  });
}

static llama_dart_asr_stream_status
llama_dart_asr_reset_impl(llama_dart_asr_stream *stream) {
  llama_dart_exit_work_call call;
  if (stream == nullptr) {
    return LLAMA_DART_ASR_STREAM_STATUS_INVALID_ARGUMENT;
  }
  const bool reopened = llama_dart_asr_reset_session(
      stream->cancel_requested, [&] { llama_dart_asr_release(stream); },
      [&] {
        stream->text.clear();
        stream->state = LLAMA_DART_ASR_STREAM_STATE_NEEDS_AUDIO;
        stream->step = {};
        stream->last_token = LLAMA_TOKEN_NULL;
        stream->n_past = 0;
        stream->stepped = false;
        stream->segment_breaks = 0;
        stream->tokens_sampled = 0;
        stream->error.clear();
      },
      [&] { return llama_dart_asr_begin(stream); });
  if (!reopened) {
    return llama_dart_asr_fail(stream, "the audio stream could not be reopened");
  }
  return LLAMA_DART_ASR_STREAM_STATUS_OK;
}

LLAMADART_API enum llama_dart_asr_stream_status
llama_dart_asr_stream_reset(struct llama_dart_asr_stream *stream) {
  return llama_dart_asr_barrier(
      stream, [=] { return llama_dart_asr_reset_impl(stream); });
}

LLAMADART_API const char *
llama_dart_asr_stream_last_error(const struct llama_dart_asr_stream *stream) {
  return stream == nullptr ? "invalid ASR stream handle"
                           : stream->error.c_str();
}
}

LLAMADART_API uint32_t llama_dart_video_api_version(void) {
  return LLAMA_DART_VIDEO_API_VERSION;
}

LLAMADART_API llama_dart_video_params llama_dart_video_params_default(void) {
  llama_dart_video_params params{};
  params.struct_size = sizeof(params);
  params.fps_target = 4;
  params.timestamp_interval_ms = 5000;
  params.stall_timeout_ms = 10000;
  params.max_frames = 256;
  params.max_decoded_bytes = int64_t{256} << 20;
  return params;
}

LLAMADART_API llama_dart_video_status
llama_dart_video_get_support(const char *dir, llama_dart_video_support *out) {
  if (!out || out->struct_size < sizeof(*out))
    return LLAMA_DART_VIDEO_STATUS_INVALID_ARGUMENT;
  out->process_launch = LLAMADART_VIDEO_SUBPROCESS;
  out->ffmpeg_found = out->ffprobe_found = false;
#if LLAMADART_VIDEO_SUBPROCESS
  try {
    out->ffmpeg_found =
        !llama_dart_video_internal::resolve_tool("ffmpeg", dir).empty();
    out->ffprobe_found =
        !llama_dart_video_internal::resolve_tool("ffprobe", dir).empty();
    return LLAMA_DART_VIDEO_STATUS_OK;
  } catch (...) {
    return LLAMA_DART_VIDEO_STATUS_UPSTREAM_ERROR;
  }
#else
  (void)dir;
  return LLAMA_DART_VIDEO_STATUS_UNSUPPORTED;
#endif
}

#if LLAMADART_VIDEO_SUBPROCESS
struct llama_dart_video_item {
  std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap{
      nullptr, mtmd_bitmap_free};
  std::unique_ptr<char, decltype(&std::free)> text{nullptr, std::free};
};

struct llama_dart_video {
  llama_dart_internal::session_lifetime lifetime{
      this, llama_dart_internal::session_kind::video};
  llama_dart_video_internal::decoder_state decoder;
  std::unique_ptr<mtmd_helper_video, decltype(&mtmd_helper_video_free)> helper{
      nullptr, mtmd_helper_video_free};
  mtmd_context *ctx = nullptr;
  std::string id;
  std::vector<llama_dart_video_item> items;
  llama_dart_video_progress progress{sizeof(progress), 0, 0, 0};
  llama_dart_video_info info{sizeof(info), 0, 0, 0, -1};
  llama_dart_video_status state = LLAMA_DART_VIDEO_STATUS_OK;
  const char *error = nullptr;
  bool bitmap_taken = false;
  size_t replay_offset = 0;
};

static void llama_dart_video_free_object(void *object) {
  if (llama_dart_session_destroy(object,
                                 llama_dart_internal::session_kind::video)) {
    delete static_cast<llama_dart_video *>(object);
  }
}

static llama_dart_video_status llama_dart_video_inspect_path(const char *path) {
  const auto file = std::filesystem::u8path(path);
  unsigned char signature[12];
#ifdef _WIN32
  llama_dart_video_internal::handle handle;
  handle.reset(
      CreateFileW(file.c_str(), GENERIC_READ,
                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                  nullptr, OPEN_EXISTING, 0, nullptr));
  if (!handle || GetFileType(handle.value) != FILE_TYPE_DISK) {
    return LLAMA_DART_VIDEO_STATUS_INVALID_ARGUMENT;
  }
  DWORD count = 0;
  if (!ReadFile(handle.value, signature, sizeof(signature), &count, nullptr)) {
    return LLAMA_DART_VIDEO_STATUS_INVALID_ARGUMENT;
  }
#else
  llama_dart_video_internal::fd handle;
  handle.reset(::open(file.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
  struct stat info{};
  if (handle.value < 0 || fstat(handle.value, &info) != 0 ||
      !S_ISREG(info.st_mode)) {
    return LLAMA_DART_VIDEO_STATUS_INVALID_ARGUMENT;
  }
  const auto count = read(handle.value, signature, sizeof(signature));
  if (count < 0)
    return LLAMA_DART_VIDEO_STATUS_INVALID_ARGUMENT;
#endif
  return llama_dart_video_webp(signature, static_cast<size_t>(count))
             ? LLAMA_DART_VIDEO_STATUS_NOT_A_VIDEO
             : LLAMA_DART_VIDEO_STATUS_OK;
}

static llama_dart_video_status
llama_dart_video_finish(llama_dart_video &video, llama_dart_video_status status,
                        const char *message = nullptr) {
  video.helper.reset();
  video.decoder.close();
  std::vector<float>().swap(video.decoder.pcm);
  video.state = status;
  video.error = message;
  if (status != LLAMA_DART_VIDEO_STATUS_END)
    video.items.clear();
  return status;
}

static int llama_dart_video_replay(size_t index, void *opaque,
                                   mtmd_bitmap **bitmap, char **text) noexcept {
  auto &video = *static_cast<llama_dart_video *>(opaque);
  if (index != video.replay_offset)
    return -2;
  if (index == video.items.size())
    return -1;
  auto &item = video.items[index];
  *bitmap = item.bitmap.release();
  *text = item.text.release();
  ++video.replay_offset;
  return 0;
}
#endif

LLAMADART_API llama_dart_video *
llama_dart_video_open(mtmd_context *ctx, const char *path,
                      const unsigned char *buf, size_t len,
                      const llama_dart_video_params *params,
                      llama_dart_video_status *out_status) {
#if LLAMADART_VIDEO_SUBPROCESS
  auto *result = llama_dart_barrier<llama_dart_video *>(
      nullptr, [&]() -> llama_dart_video * {
        llama_dart_exit_creating_call call(nullptr, ctx);
        const auto report =
            [out_status](llama_dart_video_status status) -> llama_dart_video * {
          if (out_status)
            *out_status = status;
          return nullptr;
        };
        const auto defaults = llama_dart_video_params_default();
        if (!params)
          params = &defaults;
        if (!ctx || (path && (!*path || buf || len)) ||
            (!path && (!buf || !len)) ||
            params->struct_size < sizeof(*params) ||
            params->stall_timeout_ms <= 0 || params->max_frames < 0 ||
            params->max_decoded_bytes < 0 ||
            !std::isfinite(params->fps_target) || params->fps_target < 0) {
          return report(LLAMA_DART_VIDEO_STATUS_INVALID_ARGUMENT);
        }
        if (!mtmd_support_vision(ctx))
          return report(LLAMA_DART_VIDEO_STATUS_UNSUPPORTED);
        if (llama_dart_cancel_flag_set(params->cancel_flag)) {
          return report(LLAMA_DART_VIDEO_STATUS_CANCELLED);
        }
        const auto input_status = path ? llama_dart_video_inspect_path(path)
                                  : llama_dart_video_webp(buf, len)
                                      ? LLAMA_DART_VIDEO_STATUS_NOT_A_VIDEO
                                      : LLAMA_DART_VIDEO_STATUS_OK;
        if (input_status != LLAMA_DART_VIDEO_STATUS_OK)
          return report(input_status);

        auto video = std::make_unique<llama_dart_video>();
        video->ctx = ctx;
        if (params->id)
          video->id = params->id;
        auto &decoder = video->decoder;
        decoder.context = ctx;
        decoder.target_fps = params->fps_target;
        decoder.no_pixel_aspect = params->no_pixel_aspect;
        decoder.stop.flag = params->cancel_flag;
        decoder.stop.stall_ms = params->stall_timeout_ms;
        decoder.stop.tearing_down = llama_dart_exit_requested;
        if (params->max_frames)
          decoder.frame_limit = params->max_frames;
        if (params->max_decoded_bytes) {
          decoder.byte_limit = static_cast<size_t>(
              std::min<uint64_t>(params->max_decoded_bytes, SIZE_MAX));
        }
        decoder.ffmpeg_bin = llama_dart_video_internal::resolve_tool(
            "ffmpeg", params->ffmpeg_dir);
        if (decoder.ffmpeg_bin.empty())
          return report(LLAMA_DART_VIDEO_STATUS_FFMPEG_NOT_FOUND);
        decoder.ffprobe_bin = llama_dart_video_internal::resolve_tool(
            "ffprobe", params->ffmpeg_dir);
        if (decoder.ffprobe_bin.empty())
          return report(LLAMA_DART_VIDEO_STATUS_FFPROBE_NOT_FOUND);
        const auto callbacks =
            llama_dart_video_internal::make_decoder(&decoder);
        auto upstream = mtmd_helper_video_init_params_default();
        upstream.decoder = &callbacks;
        upstream.fps_target = params->fps_target;
        upstream.timestamp_interval_ms = params->timestamp_interval_ms;
        upstream.no_pixel_aspect = params->no_pixel_aspect;
        upstream.no_soundtrack = params->no_soundtrack;
        video->helper.reset(
            path ? mtmd_helper_video_init(ctx, path, upstream)
                 : mtmd_helper_video_init_from_buf(ctx, buf, len, upstream));
        if (decoder.stop.stopped())
          return report(LLAMA_DART_VIDEO_STATUS_CANCELLED);
        if (decoder.last != LLAMA_DART_VIDEO_STATUS_OK)
          return report(decoder.last);
        if (!video->helper)
          return report(LLAMA_DART_VIDEO_STATUS_NOT_A_VIDEO);
        // mtmd requests the soundtrack after configuring frames. Starting the
        // frame process here leaves only one child to reap if audio is
        // cancelled.
        const auto started = decoder.start_frames();
        if (started != LLAMA_DART_VIDEO_STATUS_OK)
          return report(started);
        if (decoder.stop.stopped())
          return report(LLAMA_DART_VIDEO_STATUS_CANCELLED);
        const auto info = mtmd_helper_video_get_info(video->helper.get());
        video->info = {sizeof(video->info), info.width, info.height, info.fps,
                       info.n_frames};
        std::vector<float>().swap(decoder.pcm); // mtmd copied the soundtrack
        auto *tracked = llama_dart_exit_track_created(
            video.release(), llama_dart_video_free_object,
            LLAMA_DART_EXIT_STAGE_SESSION);
        if (tracked) {
          if (out_status)
            *out_status = LLAMA_DART_VIDEO_STATUS_OK;
        } else {
          report(LLAMA_DART_VIDEO_STATUS_UPSTREAM_ERROR);
        }
        return tracked;
      });
  if (!result && llama_dart_error.set && out_status) {
    *out_status = LLAMA_DART_VIDEO_STATUS_UPSTREAM_ERROR;
  }
  return result;
#else
  (void)ctx;
  (void)path;
  (void)buf;
  (void)len;
  (void)params;
  if (out_status)
    *out_status = LLAMA_DART_VIDEO_STATUS_UNSUPPORTED;
  return nullptr;
#endif
}

LLAMADART_API llama_dart_video_status llama_dart_video_get_info(
    const llama_dart_video *video, llama_dart_video_info *out) {
#if LLAMADART_VIDEO_SUBPROCESS
  return llama_dart_barrier(LLAMA_DART_VIDEO_STATUS_UPSTREAM_ERROR, [&] {
    llama_dart_exit_call call;
    if (!video || !out || out->struct_size < sizeof(*out)) {
      return LLAMA_DART_VIDEO_STATUS_INVALID_ARGUMENT;
    }
    *out = video->info;
    return LLAMA_DART_VIDEO_STATUS_OK;
  });
#else
  (void)video;
  (void)out;
  return LLAMA_DART_VIDEO_STATUS_UNSUPPORTED;
#endif
}

LLAMADART_API llama_dart_video_status
llama_dart_video_step(llama_dart_video *video, llama_dart_video_progress *out) {
#if LLAMADART_VIDEO_SUBPROCESS
  return llama_dart_barrier(LLAMA_DART_VIDEO_STATUS_UPSTREAM_ERROR, [&] {
    llama_dart_exit_call call;
    if (!video || (out && out->struct_size < sizeof(*out))) {
      return LLAMA_DART_VIDEO_STATUS_INVALID_ARGUMENT;
    }
    auto &progress = video->progress;
    if (out)
      *out = progress;
    if (video->state != LLAMA_DART_VIDEO_STATUS_OK)
      return video->state;
    auto &decoder = video->decoder;
    if (decoder.stop.stopped()) {
      return llama_dart_video_finish(*video, LLAMA_DART_VIDEO_STATUS_CANCELLED,
                                     "video cancelled");
    }
    try {
      mtmd_bitmap *bitmap = nullptr;
      char *text = nullptr;
      llama_dart_video_item item;
      const int next = [&] {
#ifndef _WIN32
        llama_dart_video_internal::timestamp_locale locale;
#endif
        return mtmd_helper_video_read_next(video->helper.get(), &bitmap, &text);
      }();
      item.bitmap.reset(bitmap);
      item.text.reset(text);
      if (decoder.stop.stopped()) {
        return llama_dart_video_finish(
            *video, LLAMA_DART_VIDEO_STATUS_CANCELLED, "video cancelled");
      }
      if (next != 0) {
        const auto status = decoder.last;
        if (next == -1 && progress.frames != 0 &&
            (status == LLAMA_DART_VIDEO_STATUS_OK ||
             status == LLAMA_DART_VIDEO_STATUS_END)) {
          return llama_dart_video_finish(*video, LLAMA_DART_VIDEO_STATUS_END);
        }
        if (status == LLAMA_DART_VIDEO_STATUS_STALLED) {
          return llama_dart_video_finish(*video, status,
                                         "video decoder stalled");
        }
        if (status < 0)
          return llama_dart_video_finish(*video, status, "video decode failed");
        return llama_dart_video_finish(*video,
                                       LLAMA_DART_VIDEO_STATUS_DECODE_FAILED,
                                       "video ended before a complete frame");
      }

      const bool frame = bitmap && !mtmd_bitmap_is_audio(bitmap);
      const size_t bytes = bitmap ? mtmd_bitmap_get_n_bytes(bitmap) : 0;
      if ((frame && progress.frames == decoder.frame_limit) ||
          progress.items == INT32_MAX) {
        return llama_dart_video_finish(*video,
                                       LLAMA_DART_VIDEO_STATUS_LIMIT_EXCEEDED,
                                       "video exceeded max_frames");
      }
      const auto budget = std::min<uint64_t>(decoder.byte_limit, INT64_MAX);
      if (bytes > budget - progress.decoded_bytes) {
        return llama_dart_video_finish(*video,
                                       LLAMA_DART_VIDEO_STATUS_LIMIT_EXCEEDED,
                                       "video exceeded max_decoded_bytes");
      }
      if (frame && !video->id.empty()) {
        const auto id = video->id + "+" + std::to_string(progress.frames);
        mtmd_bitmap_set_id(bitmap, id.c_str());
      }
      video->items.push_back(std::move(item));
      progress.frames += frame;
      ++progress.items;
      progress.decoded_bytes += static_cast<int64_t>(bytes);
      if (out)
        *out = progress;
      return LLAMA_DART_VIDEO_STATUS_OK;
    } catch (...) {
      llama_dart_video_finish(*video, LLAMA_DART_VIDEO_STATUS_UPSTREAM_ERROR,
                              "video item failed");
      throw;
    }
  });
#else
  (void)video;
  (void)out;
  return LLAMA_DART_VIDEO_STATUS_UNSUPPORTED;
#endif
}

LLAMADART_API mtmd_bitmap *
llama_dart_video_take_bitmap(llama_dart_video *video,
                             llama_dart_video_status *out_status) {
#if LLAMADART_VIDEO_SUBPROCESS
  auto *bitmap =
      llama_dart_barrier<mtmd_bitmap *>(nullptr, [&]() -> mtmd_bitmap * {
        llama_dart_exit_call call;
        if (!video || video->state != LLAMA_DART_VIDEO_STATUS_END ||
            video->bitmap_taken) {
          if (out_status)
            *out_status = video ? LLAMA_DART_VIDEO_STATUS_INVALID_STATE
                                : LLAMA_DART_VIDEO_STATUS_INVALID_ARGUMENT;
          return nullptr;
        }
        auto *result = mtmd_bitmap_init_lazy(video->ctx, video->id.c_str(),
                                             video, llama_dart_video_replay);
        if (result) {
          mtmd_bitmap_set_is_video(result, true);
          video->bitmap_taken = true;
        }
        if (out_status)
          *out_status = result ? LLAMA_DART_VIDEO_STATUS_OK
                               : LLAMA_DART_VIDEO_STATUS_UPSTREAM_ERROR;
        return result;
      });
  if (!bitmap && llama_dart_error.set && out_status)
    *out_status = LLAMA_DART_VIDEO_STATUS_UPSTREAM_ERROR;
  return bitmap;
#else
  (void)video;
  if (out_status)
    *out_status = LLAMA_DART_VIDEO_STATUS_UNSUPPORTED;
  return nullptr;
#endif
}

LLAMADART_API void llama_dart_video_cancel(llama_dart_video *video) {
#if LLAMADART_VIDEO_SUBPROCESS
  if (video)
    video->decoder.stop.cancelled.store(true, std::memory_order_relaxed);
#else
  (void)video;
#endif
}

LLAMADART_API llama_dart_video_status
llama_dart_video_set_cancel_flag(llama_dart_video *video, const int8_t *flag) {
#if LLAMADART_VIDEO_SUBPROCESS
  return llama_dart_barrier(LLAMA_DART_VIDEO_STATUS_UPSTREAM_ERROR, [&] {
    llama_dart_exit_call call;
    if (!video)
      return LLAMA_DART_VIDEO_STATUS_INVALID_ARGUMENT;
    video->decoder.stop.flag.store(flag, std::memory_order_relaxed);
    return LLAMA_DART_VIDEO_STATUS_OK;
  });
#else
  (void)video;
  (void)flag;
  return LLAMA_DART_VIDEO_STATUS_UNSUPPORTED;
#endif
}

LLAMADART_API const char *
llama_dart_video_last_error(const llama_dart_video *video) {
#if LLAMADART_VIDEO_SUBPROCESS
  return video ? video->error : nullptr;
#else
  (void)video;
  return nullptr;
#endif
}

LLAMADART_API void llama_dart_video_free(llama_dart_video *video) {
#if LLAMADART_VIDEO_SUBPROCESS
  llama_dart_free_barrier([video] {
    llama_dart_exit_release(video, llama_dart_video_free_object);
  });
#else
  (void)video;
#endif
}

#if defined(LLAMADART_TESTING)
#if LLAMADART_VIDEO_SUBPROCESS
LLAMADART_API void llama_dart_test_set_webp_ready_hook(
    void (*hook)(const mtmd_bitmap *, void *), void *data) {
  llama_dart_webp_ready_hook = hook;
  llama_dart_webp_ready_data = data;
}

#if defined(__APPLE__)
LLAMADART_API bool llama_dart_test_webp_exit_armed() {
  return llama_dart_exit_state().armed.load();
}
#endif
#endif

LLAMADART_API int llama_dart_test_video_live_children() {
  return llama_dart_video_internal::live_children.load();
}

LLAMADART_API uint64_t llama_dart_test_video_last_pid() {
  return llama_dart_video_internal::last_pid.load();
}
#endif

#if defined(LLAMADART_TESTING)
LLAMADART_API void llama_dart_test_video_item(const llama_dart_video *video,
                                              size_t index,
                                              const mtmd_bitmap **bitmap,
                                              const char **text) {
#if LLAMADART_VIDEO_SUBPROCESS
  const auto &item = video->items.at(index);
  *bitmap = item.bitmap.get();
  *text = item.text.get();
#else
  (void)video;
  (void)index;
  *bitmap = nullptr;
  *text = nullptr;
#endif
}
#endif

struct llama_dart_diffusion {
  llama_dart_internal::session_lifetime lifetime{
      this, llama_dart_internal::session_kind::diffusion};
  llama_context *ctx = nullptr;
  llama_dart_diffusion_params params{};
  llama_token mask = LLAMA_TOKEN_NULL;
  int32_t n_vocab = 0;
  int32_t n_input = 0;
  bool shift_logits = true;
  int32_t num_blocks = 1;
  int32_t steps_per_block = 0;

  std::vector<llama_token> tokens;
  std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler{
      nullptr, llama_sampler_free};
  std::mt19937 rng;
  std::vector<llama_token_data> candidates;

  // The next step. A block holds [block_start, block_end) of the canvas; the
  // timestep schedule has one block that is all of it.
  int32_t block = 0;
  int32_t step = 0;
  int32_t block_start = 0;
  int32_t block_end = 0;
  int32_t block_masks = 0;

  llama_dart_diffusion_state state = LLAMA_DART_DIFFUSION_STATE_RUNNING;
  std::atomic<bool> cancel_requested{false};
  const int8_t *cancel_flag = nullptr;
  std::string error;
};

#if defined(LLAMADART_TESTING)
static thread_local const llama_dart_diffusion_test_hooks
    *diffusion_test_hooks = nullptr;
#endif

static int32_t llama_dart_diffusion_masked(const llama_dart_diffusion *session,
                                           int32_t begin, int32_t end) {
  return begin < end ? static_cast<int32_t>(std::count(
                           session->tokens.begin() + begin,
                           session->tokens.begin() + end, session->mask))
                     : 0;
}

static void llama_dart_diffusion_end(llama_dart_diffusion *session,
                                     llama_dart_diffusion_state state) {
  session->state = state;
  session->cancel_flag = nullptr;
}

// Moves to the next step that has a position to fill, passing over the steps
// of blocks that have none, and ends the session when there is none.
static void llama_dart_diffusion_settle(llama_dart_diffusion *session) {
  const bool blocks = session->params.schedule ==
                      LLAMA_DART_DIFFUSION_SCHEDULE_BLOCK_BASED;
  const int32_t length = session->params.max_length;
  if (session->step == session->steps_per_block) {
    ++session->block;
    session->step = 0;
  }
  for (; session->block < session->num_blocks;
       ++session->block, session->step = 0) {
    session->block_start =
        blocks ? session->n_input +
                     session->block * session->params.block_length
               : 0;
    session->block_end =
        blocks ? std::min(session->n_input + (session->block + 1) *
                                                 session->params.block_length,
                          length)
               : length;
    const int32_t masked = llama_dart_diffusion_masked(
        session, session->block_start, session->block_end);
    if (masked > 0) {
      if (session->step == 0) {
        session->block_masks = masked;
      }
      return;
    }
  }
  llama_dart_diffusion_end(session, LLAMA_DART_DIFFUSION_STATE_DONE);
}

static llama_dart_diffusion_status
llama_dart_diffusion_probe(const llama_context *ctx,
                           llama_dart_diffusion_info &info) {
  const llama_model *model = llama_get_model(ctx);
  const llama_vocab *vocab = llama_model_get_vocab(model);
  if (!llama_model_is_diffusion(model) ||
      llama_vocab_mask(vocab) == LLAMA_TOKEN_NULL) {
    return LLAMA_DART_DIFFUSION_STATUS_UNSUPPORTED;
  }
  info.api_version = LLAMA_DART_DIFFUSION_API_VERSION;
  info.mask_token_id = llama_vocab_mask(vocab);
  info.n_vocab = llama_vocab_n_tokens(vocab);
  char shift[8];
  info.shift_logits =
      llama_model_meta_val_str(model, "diffusion.shift_logits", shift,
                               sizeof(shift)) < 0 ||
      std::strcmp(shift, "true") == 0;
  info.max_length = static_cast<int32_t>(std::min<uint32_t>(
      {llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx),
       static_cast<uint32_t>(std::numeric_limits<int32_t>::max() / 2)}));
  return LLAMA_DART_DIFFUSION_STATUS_OK;
}

static bool
llama_dart_diffusion_valid(const llama_dart_diffusion_params &params) {
  if (params.steps <= 0 ||
      params.algorithm < LLAMA_DART_DIFFUSION_ALGORITHM_ORIGIN ||
      params.algorithm > LLAMA_DART_DIFFUSION_ALGORITHM_CONFIDENCE_BASED ||
      !std::isfinite(params.temperature) || !std::isfinite(params.top_p) ||
      params.top_p < 0.0f || !std::isfinite(params.cfg_scale) ||
      params.cfg_scale < 0.0f || params.max_output_bytes <= 0) {
    return false;
  }
  if (params.schedule == LLAMA_DART_DIFFUSION_SCHEDULE_TIMESTEP_BASED) {
    return params.eps >= 0.0f && params.eps <= 1.0f;
  }
  return params.schedule == LLAMA_DART_DIFFUSION_SCHEDULE_BLOCK_BASED &&
         params.block_length > 0 &&
         params.max_length % params.block_length == 0 &&
         params.steps % (params.max_length / params.block_length) == 0;
}

static void llama_dart_diffusion_free_object(void *object);

static llama_dart_diffusion *llama_dart_diffusion_init_impl(
    llama_context *ctx, const llama_token *tokens, int32_t n_input,
    const llama_dart_diffusion_params *params,
    llama_dart_diffusion_status *out_status) {
  llama_dart_exit_creating_call call(nullptr, ctx);
  const auto report = [&](llama_dart_diffusion_status status) {
    if (out_status != nullptr) {
      *out_status = status;
    }
  };
  report(LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT);
  if (ctx == nullptr || tokens == nullptr || n_input <= 0 ||
      params == nullptr || params->struct_size < sizeof(*params)) {
    return nullptr;
  }
  llama_dart_diffusion_info info{};
  const llama_dart_diffusion_status probed =
      llama_dart_diffusion_probe(ctx, info);
  if (probed != LLAMA_DART_DIFFUSION_STATUS_OK) {
    report(probed);
    return nullptr;
  }
  if (params->max_length <= n_input || params->max_length > info.max_length ||
      !llama_dart_diffusion_valid(*params) || llama_get_causal_attn(ctx) ||
      std::any_of(tokens, tokens + n_input, [&](llama_token token) {
        return token < 0 || token >= info.n_vocab;
      })) {
    return nullptr;
  }
  const uint64_t position_bytes = static_cast<uint64_t>(info.n_vocab) *
                                  sizeof(float) *
                                  (params->cfg_scale > 0.0f ? 2 : 1);
  if (static_cast<uint64_t>(params->max_length) >
      static_cast<uint64_t>(params->max_output_bytes) / position_bytes) {
    report(LLAMA_DART_DIFFUSION_STATUS_MEMORY_LIMIT);
    return nullptr;
  }

  auto session = std::make_unique<llama_dart_diffusion>();
  session->ctx = ctx;
  session->params = *params;
  session->mask = info.mask_token_id;
  session->n_vocab = info.n_vocab;
  session->n_input = n_input;
  session->shift_logits = info.shift_logits != 0;
  if (params->schedule == LLAMA_DART_DIFFUSION_SCHEDULE_BLOCK_BASED) {
    session->num_blocks = params->max_length / params->block_length;
  }
  session->steps_per_block = params->steps / session->num_blocks;
  session->tokens.assign(static_cast<size_t>(params->max_length),
                         info.mask_token_id);
  std::copy(tokens, tokens + n_input, session->tokens.begin());
  session->rng.seed(params->seed);
  session->candidates.resize(static_cast<size_t>(info.n_vocab));
  session->sampler.reset(
      llama_sampler_chain_init(llama_sampler_chain_default_params()));
  if (!session->sampler) {
    report(LLAMA_DART_DIFFUSION_STATUS_UPSTREAM_ERROR);
    return nullptr;
  }
  if (params->top_k > 0) {
    llama_sampler_chain_add(session->sampler.get(),
                            llama_sampler_init_top_k(params->top_k));
  }
  if (params->top_p < 1.0f) {
    llama_sampler_chain_add(session->sampler.get(),
                            llama_sampler_init_top_p(params->top_p, 1));
  }
  if (params->temperature > 0.0f) {
    llama_sampler_chain_add(session->sampler.get(),
                            llama_sampler_init_temp(params->temperature));
  }
  // Also for greedy sampling: it sets the probabilities that the confidence of
  // a position is read from.
  llama_sampler_chain_add(session->sampler.get(),
                          llama_sampler_init_dist(params->seed));
  llama_dart_diffusion_settle(session.get());

  // track_created owns the session from here.
  llama_dart_diffusion *created = llama_dart_exit_track_created(
      session.release(), llama_dart_diffusion_free_object,
      LLAMA_DART_EXIT_STAGE_SESSION, ctx);
  report(created == nullptr ? LLAMA_DART_DIFFUSION_STATUS_UPSTREAM_ERROR
                            : LLAMA_DART_DIFFUSION_STATUS_OK);
  return created;
}

static void llama_dart_diffusion_free_object(void *object) {
  if (!llama_dart_session_destroy(
          object, llama_dart_internal::session_kind::diffusion))
    return;
  delete static_cast<llama_dart_diffusion *>(object);
}

static bool llama_dart_diffusion_cancelled(llama_dart_diffusion *session) {
  return session->cancel_requested.load(std::memory_order_acquire) ||
         llama_dart_cancel_flag_set(session->cancel_flag);
}

static llama_dart_diffusion_status
llama_dart_diffusion_fail(llama_dart_diffusion *session, const char *message) {
  session->error = message;
  llama_dart_diffusion_end(session, LLAMA_DART_DIFFUSION_STATE_FAILED);
  return LLAMA_DART_DIFFUSION_STATUS_UPSTREAM_ERROR;
}

static llama_dart_diffusion_status
llama_dart_diffusion_cancel_now(llama_dart_diffusion *session) {
  session->error = "diffusion cancelled";
  llama_dart_diffusion_end(session, LLAMA_DART_DIFFUSION_STATE_CANCELLED);
  return LLAMA_DART_DIFFUSION_STATUS_CANCELLED;
}

// Decodes the canvas with every position as an output, so that the logits of
// position i are the i-th row.
static llama_dart_diffusion_status
llama_dart_diffusion_decode(llama_dart_diffusion *session,
                            const std::vector<llama_token> &canvas) {
  std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
      llama_batch_ext_init(session->ctx), llama_batch_ext_free);
  if (!batch) {
    return llama_dart_diffusion_fail(session, "no batch for the canvas");
  }
  for (size_t i = 0; i < canvas.size(); ++i) {
    const int32_t index =
        llama_batch_ext_add_token(batch.get(), 0, canvas[i]);
    const llama_pos position = static_cast<llama_pos>(i);
    if (index < 0 ||
        !llama_batch_ext_set_pos(batch.get(), index, &position) ||
        !llama_batch_ext_set_output_logits(batch.get(), index, true)) {
      return llama_dart_diffusion_fail(session,
                                       "the canvas does not fit a batch");
    }
  }
  int32_t result =
      llama_process(session->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
#if defined(LLAMADART_TESTING)
  if (diffusion_test_hooks != nullptr &&
      diffusion_test_hooks->decode_status != nullptr) {
    result = diffusion_test_hooks->decode_status(diffusion_test_hooks->data,
                                                 result);
  }
#endif
  if (result != 0) {
    // 2 is what an abort callback makes a decode return.
    if (result == 2 && llama_dart_diffusion_cancelled(session)) {
      return llama_dart_diffusion_cancel_now(session);
    }
    return llama_dart_diffusion_fail(
        session,
        ("decode failed with status " + std::to_string(result)).c_str());
  }
#if defined(LLAMADART_TESTING)
  if (diffusion_test_hooks != nullptr &&
      diffusion_test_hooks->after_decode != nullptr) {
    diffusion_test_hooks->after_decode(diffusion_test_hooks->data);
  }
#endif
  return LLAMA_DART_DIFFUSION_STATUS_OK;
}

// The sampler chain over one position's logits. The result points into
// session->candidates.
static llama_token_data_array
llama_dart_diffusion_sample(llama_dart_diffusion *session,
                            const float *logits) {
  for (int32_t id = 0; id < session->n_vocab; id++) {
    session->candidates[id] = {id, logits[id], 0.0f};
  }
  llama_token_data_array cur_p = {session->candidates.data(),
                                  session->candidates.size(), -1, false};
  llama_sampler_apply(session->sampler.get(), &cur_p);
  if (session->params.temperature <= 0.0f) {
    cur_p.selected = std::max_element(
                         cur_p.data, cur_p.data + cur_p.size,
                         [](const llama_token_data &a,
                            const llama_token_data &b) {
                           return a.logit < b.logit;
                         }) -
                     cur_p.data;
  }
  return cur_p;
}

static void llama_dart_diffusion_transfer(llama_dart_diffusion *session,
                                          const float *logits) {
  const auto &params = session->params;
  std::vector<int32_t> masked;
  for (int32_t i = session->block_start; i < session->block_end; i++) {
    if (session->tokens[i] == session->mask) {
      masked.push_back(i);
    }
  }
  const int32_t remaining = static_cast<int32_t>(masked.size());
  const auto position_logits = [&](int32_t position) {
    const int32_t row =
        llama_dart_diffusion_logits_row(session->shift_logits, position);
    return logits + static_cast<size_t>(row) * session->n_vocab;
  };
  const int32_t transfer_count =
      params.schedule == LLAMA_DART_DIFFUSION_SCHEDULE_BLOCK_BASED
          ? llama_dart_diffusion_block_transfer(
                session->step, session->steps_per_block, session->block_masks)
          : llama_dart_diffusion_timestep_transfer(
                session->step, session->steps_per_block, remaining,
                params.eps);

  if (params.algorithm == LLAMA_DART_DIFFUSION_ALGORITHM_ORIGIN) {
    const float p_transfer = (float)transfer_count / remaining;
    for (int32_t position : masked) {
      if (std::uniform_real_distribution<float>(0.0f, 1.0f)(session->rng) <
          p_transfer) {
        const auto cur_p =
            llama_dart_diffusion_sample(session, position_logits(position));
        session->tokens[position] = cur_p.data[cur_p.selected].id;
      }
    }
    return;
  }

  std::vector<std::pair<float, int32_t>> confidences;
  std::vector<llama_token> sampled(masked.size());
  for (int32_t i = 0; i < remaining; i++) {
    const auto cur_p =
        llama_dart_diffusion_sample(session, position_logits(masked[i]));
    sampled[i] = cur_p.data[cur_p.selected].id;
    confidences.emplace_back(llama_dart_diffusion_confidence(
                                 cur_p, params.algorithm, session->rng),
                             i);
  }
  const int32_t count = std::min(transfer_count, remaining);
  if (count <= 0) {
    return;
  }
  std::partial_sort(confidences.begin(), confidences.begin() + count,
                    confidences.end(), [](const auto &a, const auto &b) {
                      return a.first != b.first ? a.first > b.first
                                                : a.second < b.second;
                    });
  for (int32_t i = 0; i < count; i++) {
    const int32_t index = confidences[i].second;
    session->tokens[masked[index]] = sampled[index];
  }
}

static llama_dart_diffusion_status
llama_dart_diffusion_denoise(llama_dart_diffusion *session) {
  llama_dart_diffusion_status status =
      llama_dart_diffusion_decode(session, session->tokens);
  if (status != LLAMA_DART_DIFFUSION_STATUS_OK) {
    return status;
  }
  const float *logits = llama_get_logits(session->ctx);
  std::vector<float> guided;
  const float cfg_scale = session->params.cfg_scale;
  if (logits != nullptr && cfg_scale > 0.0f) {
    const size_t size = session->tokens.size() *
                        static_cast<size_t>(session->n_vocab);
    guided.assign(logits, logits + size);
    std::vector<llama_token> unconditional = session->tokens;
    std::fill_n(unconditional.begin(), session->n_input, session->mask);
    status = llama_dart_diffusion_decode(session, unconditional);
    if (status != LLAMA_DART_DIFFUSION_STATUS_OK) {
      return status;
    }
    logits = llama_get_logits(session->ctx);
    if (logits != nullptr) {
      for (size_t i = 0; i < size; i++) {
        guided[i] = logits[i] + (cfg_scale + 1.0f) * (guided[i] - logits[i]);
      }
      logits = guided.data();
    }
  }
  if (logits == nullptr) {
    return llama_dart_diffusion_fail(session, "the decode left no logits");
  }
  llama_dart_diffusion_transfer(session, logits);
  ++session->step;
  llama_dart_diffusion_settle(session);
  return LLAMA_DART_DIFFUSION_STATUS_OK;
}

static void llama_dart_diffusion_write_progress(
    const llama_dart_diffusion *session,
    llama_dart_diffusion_progress *progress) {
  progress->state = session->state;
  progress->total_steps = session->params.steps;
  progress->step = session->state == LLAMA_DART_DIFFUSION_STATE_DONE
                       ? session->params.steps
                       : session->block * session->steps_per_block +
                             session->step;
  progress->masked_remaining = llama_dart_diffusion_masked(
      session, 0, session->params.max_length);
  progress->n_tokens = session->params.max_length;
}

static llama_dart_diffusion_status
llama_dart_diffusion_step_impl(llama_dart_diffusion *session,
                               llama_dart_diffusion_progress *progress) {
  llama_dart_exit_work_call call;
  if (session == nullptr || progress == nullptr ||
      progress->struct_size < sizeof(*progress)) {
    return LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT;
  }
  const auto done = [&](llama_dart_diffusion_status status) {
    llama_dart_diffusion_write_progress(session, progress);
    return status;
  };
  if (session->state == LLAMA_DART_DIFFUSION_STATE_CANCELLED) {
    return done(LLAMA_DART_DIFFUSION_STATUS_CANCELLED);
  }
  if (session->state != LLAMA_DART_DIFFUSION_STATE_RUNNING) {
    session->error = "the diffusion session has ended";
    return done(LLAMA_DART_DIFFUSION_STATUS_INVALID_STATE);
  }
  if (llama_dart_diffusion_cancelled(session)) {
    return done(llama_dart_diffusion_cancel_now(session));
  }
  call.uses_device(session);
  // A backend can still be computing when a step throws.
  llama_dart_diffusion_status status;
  try {
    status = llama_dart_diffusion_denoise(session);
  } catch (...) {
    try {
      llama_synchronize(session->ctx);
    } catch (...) {
    }
    throw;
  }
  llama_synchronize(session->ctx);
  return done(status);
}

extern "C" {

#if defined(LLAMADART_TESTING)
LLAMADART_API void llama_dart_test_diffusion_set_hooks(
    const llama_dart_diffusion_test_hooks *hooks) {
  diffusion_test_hooks = hooks;
}
#endif

LLAMADART_API uint32_t llama_dart_diffusion_api_version(void) {
  return LLAMA_DART_DIFFUSION_API_VERSION;
}

LLAMADART_API struct llama_dart_diffusion_params
llama_dart_diffusion_params_default(void) {
  llama_dart_diffusion_params params{};
  params.struct_size = sizeof(params);
  params.steps = 128;
  params.algorithm = LLAMA_DART_DIFFUSION_ALGORITHM_CONFIDENCE_BASED;
  params.schedule = LLAMA_DART_DIFFUSION_SCHEDULE_UNSET;
  params.top_p = 1.0f;
  params.max_output_bytes = int64_t{1} << 30;
  return params;
}

LLAMADART_API enum llama_dart_diffusion_status llama_dart_diffusion_get_info(
    const struct llama_context *ctx,
    struct llama_dart_diffusion_info *out_info) {
  return llama_dart_barrier(LLAMA_DART_DIFFUSION_STATUS_UPSTREAM_ERROR, [=] {
    llama_dart_exit_call call;
    if (ctx == nullptr || out_info == nullptr ||
        out_info->struct_size < sizeof(*out_info)) {
      return LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT;
    }
    llama_dart_diffusion_info info{};
    info.struct_size = out_info->struct_size;
    const llama_dart_diffusion_status status =
        llama_dart_diffusion_probe(ctx, info);
    if (status == LLAMA_DART_DIFFUSION_STATUS_OK) {
      *out_info = info;
    }
    return status;
  });
}

LLAMADART_API struct llama_dart_diffusion *llama_dart_diffusion_init(
    struct llama_context *ctx, const llama_token *tokens, int32_t n_input,
    const struct llama_dart_diffusion_params *params,
    enum llama_dart_diffusion_status *out_status) {
  llama_dart_diffusion *session =
      llama_dart_barrier<llama_dart_diffusion *>(nullptr, [=] {
        return llama_dart_diffusion_init_impl(ctx, tokens, n_input, params,
                                              out_status);
      });
  if (session == nullptr && llama_dart_error.set && out_status != nullptr) {
    *out_status = LLAMA_DART_DIFFUSION_STATUS_UPSTREAM_ERROR;
  }
  return session;
}

LLAMADART_API enum llama_dart_diffusion_status llama_dart_diffusion_step(
    struct llama_dart_diffusion *session,
    struct llama_dart_diffusion_progress *out_progress) {
  const llama_dart_diffusion_status status = llama_dart_barrier(
      LLAMA_DART_DIFFUSION_STATUS_UPSTREAM_ERROR,
      [=] { return llama_dart_diffusion_step_impl(session, out_progress); });
  if (session != nullptr && llama_dart_error.set) {
    // The step's guard is gone, so teardown may be freeing the session.
    try {
      llama_dart_exit_work_call call;
      llama_dart_diffusion_fail(session, llama_dart_error.message);
    } catch (...) {
      llama_dart_diffusion_end(session, LLAMA_DART_DIFFUSION_STATE_FAILED);
    }
  }
  return status;
}

LLAMADART_API enum llama_dart_diffusion_status llama_dart_diffusion_read_tokens(
    struct llama_dart_diffusion *session, llama_token *out, size_t capacity,
    size_t *out_count) {
  return llama_dart_barrier(LLAMA_DART_DIFFUSION_STATUS_UPSTREAM_ERROR, [=] {
    llama_dart_exit_call call;
    if (session == nullptr || out_count == nullptr) {
      return LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT;
    }
    *out_count = session->tokens.size();
    if (out == nullptr) {
      return LLAMA_DART_DIFFUSION_STATUS_OK;
    }
    if (capacity < session->tokens.size()) {
      return LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT;
    }
    std::copy(session->tokens.begin(), session->tokens.end(), out);
    return LLAMA_DART_DIFFUSION_STATUS_OK;
  });
}

LLAMADART_API void
llama_dart_diffusion_cancel(struct llama_dart_diffusion *session) {
  if (session != nullptr) {
    session->cancel_requested.store(true, std::memory_order_release);
  }
}

LLAMADART_API enum llama_dart_diffusion_status
llama_dart_diffusion_set_cancel_flag(struct llama_dart_diffusion *session,
                                     const int8_t *flag) {
  return llama_dart_barrier(LLAMA_DART_DIFFUSION_STATUS_UPSTREAM_ERROR, [=] {
    llama_dart_exit_call call;
    if (session == nullptr || flag == nullptr) {
      return LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT;
    }
    if (session->state != LLAMA_DART_DIFFUSION_STATE_RUNNING) {
      session->error = "the diffusion session has ended";
      return LLAMA_DART_DIFFUSION_STATUS_INVALID_STATE;
    }
    session->cancel_flag = flag;
    return LLAMA_DART_DIFFUSION_STATUS_OK;
  });
}

LLAMADART_API const char *
llama_dart_diffusion_last_error(const struct llama_dart_diffusion *session) {
  return session == nullptr ? "invalid diffusion handle"
                            : session->error.c_str();
}

LLAMADART_API void
llama_dart_diffusion_free(struct llama_dart_diffusion *session) {
  llama_dart_free_barrier([session] {
    llama_dart_exit_release(session, llama_dart_diffusion_free_object);
  });
}
}
