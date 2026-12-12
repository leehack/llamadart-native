#pragma once

#include "llama_dart_wrapper.h"
#include "smoke_backend.h"
#include "tts_stream_smoke_check.h"

#include "llama.h"
#include "mtmd.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace tts_family_smoke {

using tts_stream_smoke::fail;
using clock = std::chrono::steady_clock;

constexpr uint32_t older_types =
    (1u << LLAMA_DART_TTS_MODEL_TYPE_QWEN3) |
    (1u << LLAMA_DART_TTS_MODEL_TYPE_LFM3_AUDIO) |
    (1u << LLAMA_DART_TTS_MODEL_TYPE_SOPRANO) |
    (1u << LLAMA_DART_TTS_MODEL_TYPE_CHATTERBOX) |
    (1u << LLAMA_DART_TTS_MODEL_TYPE_POCKET_TTS);

struct backend_guard {
    backend_guard() { llamadart_smoke_backend_init(); }
    ~backend_guard() { llama_backend_free(); }
};

template <typename T>
using tracked_ptr = std::unique_ptr<T, decltype(&llama_dart_exit_free)>;

struct fixture {
    tracked_ptr<llama_model> model{nullptr, llama_dart_exit_free};
    tracked_ptr<llama_context> context{nullptr, llama_dart_exit_free};
    tracked_ptr<mtmd_context> mtmd{nullptr, llama_dart_exit_free};
};

inline fixture load(const char *model, const char *projector, bool gpu, uint32_t n_ctx,
                    ggml_backend_sched_eval_callback callback = llama_dart_tts_eval_callback,
                    void *user_data = nullptr) {
    llama_dart_set_log_level(4);
    fixture loaded;
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = gpu ? 99 : 0;
    loaded.model.reset(llama_dart_model_load_from_file(model, model_params));
    if (!loaded.model) {
        fail("failed to load model");
        return loaded;
    }
    auto ctx_params = llama_context_default_params();
    ctx_params.n_ctx = n_ctx;
    ctx_params.n_batch = 512;
    ctx_params.n_ubatch = 512;
    ctx_params.embeddings = true;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    loaded.context.reset(llama_dart_init_from_model(loaded.model.get(), ctx_params));
    if (!loaded.context) {
        fail("failed to create context");
        return loaded;
    }
    auto mtmd_params = mtmd_context_params_default();
    mtmd_params.use_gpu = gpu;
    mtmd_params.n_threads = 4;
    mtmd_params.cb_eval = callback;
    mtmd_params.cb_eval_user_data = user_data;
    loaded.mtmd.reset(llama_dart_mtmd_init_from_file(projector, loaded.model.get(), &mtmd_params));
    if (!loaded.mtmd) {
        fail("failed to load projector");
    }
    return loaded;
}

using task_ptr = std::unique_ptr<llama_dart_tts, decltype(&llama_dart_tts_free)>;

inline task_ptr make_task(const fixture &loaded, uint32_t bit) {
    llama_dart_tts_status status{};
    task_ptr task(llama_dart_tts_init_ext(loaded.context.get(), loaded.mtmd.get(), bit, &status),
                  llama_dart_tts_free);
    if (!task || status != LLAMA_DART_TTS_STATUS_OK) {
        std::fprintf(stderr, "TTS init failed (%d)\n", status);
    }
    return task;
}

inline bool check_info(const fixture &loaded, llama_dart_tts_model_type type, int32_t rate, uint32_t caps) {
    llama_dart_tts_info info{};
    info.struct_size = sizeof(info);
    const auto *mtmd = loaded.mtmd.get();
    const auto *ctx = loaded.context.get();
    const uint32_t bit = 1u << type;
    llama_dart_tts_status status{};
    task_ptr refused(llama_dart_tts_init_ext(loaded.context.get(), loaded.mtmd.get(), older_types, &status),
                     llama_dart_tts_free);
    if (refused || status != LLAMA_DART_TTS_STATUS_UNSUPPORTED ||
        llama_dart_tts_get_info(mtmd, &info) != LLAMA_DART_TTS_STATUS_UNSUPPORTED ||
        info.model_type != LLAMA_DART_TTS_MODEL_TYPE_UNKNOWN ||
        llama_dart_tts_get_info_ext(mtmd, older_types, &info) != LLAMA_DART_TTS_STATUS_UNSUPPORTED ||
        info.model_type != LLAMA_DART_TTS_MODEL_TYPE_UNKNOWN ||
        llama_dart_tts_get_info_for_context(ctx, mtmd, older_types, &info) != LLAMA_DART_TTS_STATUS_UNSUPPORTED ||
        info.model_type != LLAMA_DART_TTS_MODEL_TYPE_UNKNOWN) {
        return fail("an export accepted a generator outside its mask");
    }
    if (llama_dart_tts_get_info_ext(mtmd, bit, &info) != LLAMA_DART_TTS_STATUS_OK ||
        info.model_type != type || info.sample_rate != rate || info.channels != 1 || info.capabilities != caps ||
        llama_dart_tts_get_info_for_context(ctx, mtmd, bit, &info) != LLAMA_DART_TTS_STATUS_OK ||
        info.model_type != type || info.sample_rate != rate || info.channels != 1 || info.capabilities != caps) {
        return fail("unexpected TTS model info");
    }
    return true;
}

inline llama_dart_tts_request speech_request() {
    auto request = llama_dart_tts_request_default();
    request.text = "Hello from Llama Dart. How are you today?";
    request.text_length = std::strlen(request.text);
    request.seed = 1;
    return request;
}

inline void append_u16(std::vector<unsigned char> &out, uint16_t value) {
    out.push_back(static_cast<unsigned char>(value));
    out.push_back(static_cast<unsigned char>(value >> 8));
}

inline void append_u32(std::vector<unsigned char> &out, uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
        out.push_back(static_cast<unsigned char>(value >> shift));
    }
}

inline std::vector<unsigned char> wav16(const std::vector<float> &pcm, int32_t sample_rate) {
    std::vector<unsigned char> out;
    const uint32_t data_size = static_cast<uint32_t>(pcm.size() * 2);
    const char *riff = "RIFF";
    out.insert(out.end(), riff, riff + 4);
    append_u32(out, 36 + data_size);
    const char *fmt = "WAVEfmt ";
    out.insert(out.end(), fmt, fmt + 8);
    append_u32(out, 16);
    append_u16(out, 1);
    append_u16(out, 1);
    append_u32(out, static_cast<uint32_t>(sample_rate));
    append_u32(out, static_cast<uint32_t>(sample_rate * 2));
    append_u16(out, 2);
    append_u16(out, 16);
    const char *data = "data";
    out.insert(out.end(), data, data + 4);
    append_u32(out, data_size);
    for (float sample : pcm) {
        const float clipped = std::max(-1.0f, std::min(1.0f, sample));
        append_u16(out, static_cast<uint16_t>(static_cast<int16_t>(std::lrintf(clipped * 32767.0f))));
    }
    return out;
}

inline bool write_file(const std::string &path, const std::vector<unsigned char> &bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(out);
}

inline double finite_rms(const std::vector<float> &pcm) {
    double energy = 0.0;
    for (float sample : pcm) {
        if (!std::isfinite(sample)) {
            return -1.0;
        }
        energy += static_cast<double>(sample) * sample;
    }
    return pcm.empty() ? 0.0 : std::sqrt(energy / pcm.size());
}

inline bool same_pcm(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

inline bool write_wav(const std::string &path, const std::vector<float> &pcm, int32_t sample_rate) {
    return write_file(path, wav16(pcm, sample_rate));
}

struct synthesis {
    std::vector<float> pcm;
    llama_dart_tts_progress progress{};
    int prompt_steps = 0;
    double start_seconds = 0.0;
    double total_seconds = 0.0;
};

inline bool synthesize(llama_dart_tts *tts, const llama_dart_tts_request &request, const char *voice,
                       int32_t rate, synthesis *out) {
    const auto start = clock::now();
    if (llama_dart_tts_start_with_voice(tts, &request, voice) != LLAMA_DART_TTS_STATUS_OK) {
        std::fprintf(stderr, "failed to start TTS: %s\n", llama_dart_tts_last_error(tts));
        return false;
    }
    out->start_seconds = std::chrono::duration<double>(clock::now() - start).count();
    out->prompt_steps = 0;
    int32_t state = LLAMA_DART_TTS_STATE_PROCESSING_PROMPT;
    do {
        if (state == LLAMA_DART_TTS_STATE_PROCESSING_PROMPT) {
            ++out->prompt_steps;
        }
        out->progress.struct_size = sizeof(out->progress);
        if (llama_dart_tts_step(tts, &out->progress) != LLAMA_DART_TTS_STATUS_OK) {
            std::fprintf(stderr, "TTS step failed after %d frames: %s\n", out->progress.frames_generated,
                         llama_dart_tts_last_error(tts));
            return false;
        }
        state = out->progress.state;
    } while (state != LLAMA_DART_TTS_STATE_COMPLETED);
    out->total_seconds = std::chrono::duration<double>(clock::now() - start).count();

    llama_dart_tts_output_info info{};
    info.struct_size = sizeof(info);
    if (llama_dart_tts_get_output_info(tts, &info) != LLAMA_DART_TTS_STATUS_OK ||
        info.sample_rate != rate || info.channels != 1 || info.sample_count <= 0 ||
        !tts_stream_smoke::read_all(tts, info.sample_count, &out->pcm) ||
        finite_rms(out->pcm) < 1e-4) {
        return fail("invalid, non-finite or silent TTS output");
    }
    return true;
}

} // namespace tts_family_smoke
