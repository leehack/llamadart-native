#include "llama_dart_wrapper.h"
#include "smoke_backend.h"
#include "tts_stream_smoke_check.h"

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using steady_clock = std::chrono::steady_clock;

static const char *const long_text =
    "Hello from Llama Dart. This sentence is here only to make the speech long "
    "enough that the decoder buffers a full window of codec frames before the "
    "end, so the flush runs in the middle of synthesis.";

static constexpr int qwen3_window_frames = 72;

static std::vector<steady_clock::time_point> chunk_ends;
static int task_breaks = 0;
static std::atomic<int8_t> *lower_after_break = nullptr;

struct reference_probe {
    std::atomic<int8_t> *flag;
    bool throw_on_eval = false;
    bool entered = false;
};

static bool recording_eval_callback(struct ggml_tensor *tensor, bool ask, void *user_data) {
    auto *probe = static_cast<reference_probe *>(user_data);
    if (probe != nullptr && ask && !probe->entered) {
        probe->entered = true;
        if (probe->throw_on_eval) {
            throw std::runtime_error("reference encode probe");
        }
        if (probe->flag != nullptr) {
            probe->flag->store(1);
        }
    }
    const bool answer = llama_dart_tts_eval_callback(tensor, ask, user_data);
    if (!ask) {
        chunk_ends.push_back(steady_clock::now());
        if (!answer) {
            ++task_breaks;
            if (lower_after_break != nullptr) {
                lower_after_break->store(0);
            }
        }
    }
    return answer;
}

static bool succeeded_after_break(int step, llama_dart_tts_status status) {
    if (task_breaks == 0 || status != LLAMA_DART_TTS_STATUS_OK) {
        return false;
    }
    std::fprintf(stderr, "step %d returned OK after %d decode break(s)\n", step, task_breaks);
    return true;
}

struct step_trace {
    double ms;
    int chunk_boundaries;
    double longest_chunk_ms;
};

static double elapsed_ms(steady_clock::time_point from, steady_clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

static void write_u16(std::ofstream &out, uint16_t value) {
    const char bytes[] = {static_cast<char>(value), static_cast<char>(value >> 8)};
    out.write(bytes, sizeof(bytes));
}

static void write_u32(std::ofstream &out, uint32_t value) {
    const char bytes[] = {
        static_cast<char>(value),
        static_cast<char>(value >> 8),
        static_cast<char>(value >> 16),
        static_cast<char>(value >> 24),
    };
    out.write(bytes, sizeof(bytes));
}

static bool write_wav(const std::string &path, const std::vector<float> &pcm, int32_t sample_rate) {
    if (pcm.size() > (std::numeric_limits<uint32_t>::max() - 44) / 2) {
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        return false;
    }
    const uint32_t data_size = static_cast<uint32_t>(pcm.size() * 2);
    out.write("RIFF", 4);
    write_u32(out, 36 + data_size);
    out.write("WAVEfmt ", 8);
    write_u32(out, 16);
    write_u16(out, 1);
    write_u16(out, 1);
    write_u32(out, static_cast<uint32_t>(sample_rate));
    write_u32(out, static_cast<uint32_t>(sample_rate * 2));
    write_u16(out, 2);
    write_u16(out, 16);
    out.write("data", 4);
    write_u32(out, data_size);
    for (float sample : pcm) {
        const float clipped = std::max(-1.0f, std::min(1.0f, sample));
        const int16_t value = static_cast<int16_t>(std::lrintf(clipped * 32767.0f));
        write_u16(out, static_cast<uint16_t>(value));
    }
    return static_cast<bool>(out);
}

static std::vector<unsigned char> read_file(const char *path) {
    if (path == nullptr) {
        return {};
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return {};
    }
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(input), {});
}

struct llama_backend_guard {
    llama_backend_guard() { llamadart_smoke_backend_init(); }
    ~llama_backend_guard() { llama_backend_free(); }
};

static bool synthesize(llama_dart_tts *tts,
                       llama_dart_tts_request *request,
                       const llama_dart_tts_info &info,
                       std::vector<float> *pcm,
                       llama_dart_tts_progress *progress,
                       double *rms,
                       std::vector<step_trace> *trace = nullptr) {
    if (llama_dart_tts_start(tts, request) != LLAMA_DART_TTS_STATUS_OK) {
        std::fprintf(stderr, "failed to start TTS: %s\n", llama_dart_tts_last_error(tts));
        return false;
    }
    task_breaks = 0;
    progress->struct_size = sizeof(*progress);
    int step = 0;
    do {
        chunk_ends.clear();
        const auto started = steady_clock::now();
        const llama_dart_tts_status status = llama_dart_tts_step(tts, progress);
        const auto returned = steady_clock::now();
        if (trace != nullptr) {
            double longest = 0.0;
            auto previous = started;
            chunk_ends.push_back(returned);
            for (const auto &end : chunk_ends) {
                longest = std::max(longest, elapsed_ms(previous, end));
                previous = end;
            }
            trace->push_back({elapsed_ms(started, returned),
                              static_cast<int>(chunk_ends.size()) - 1, longest});
        }
        if (succeeded_after_break(step++, status)) {
            return false;
        }
        if (status != LLAMA_DART_TTS_STATUS_OK) {
            std::fprintf(stderr, "TTS failed: %s\n", llama_dart_tts_last_error(tts));
            return false;
        }
    } while (progress->state != LLAMA_DART_TTS_STATE_COMPLETED);

    llama_dart_tts_output_info output{};
    output.struct_size = sizeof(output);
    if (llama_dart_tts_get_output_info(tts, &output) != LLAMA_DART_TTS_STATUS_OK ||
        output.sample_rate != info.sample_rate || output.channels != 1 || output.sample_count <= 0) {
        std::fprintf(stderr, "invalid TTS output metadata\n");
        return false;
    }
    size_t remaining = 0;
    if (llama_dart_tts_read_pcm(tts, 0, nullptr, 0, &remaining) !=
            LLAMA_DART_TTS_STATUS_OK ||
        remaining != static_cast<size_t>(output.sample_count)) {
        std::fprintf(stderr, "failed to query PCM output length\n");
        return false;
    }
    pcm->resize(remaining);
    size_t offset = 0;
    while (offset < pcm->size()) {
        size_t read = 0;
        const size_t capacity = std::min<size_t>(4096, pcm->size() - offset);
        if (llama_dart_tts_read_pcm(tts, static_cast<int64_t>(offset), pcm->data() + offset,
                                    capacity, &read) != LLAMA_DART_TTS_STATUS_OK ||
            read != capacity) {
            std::fprintf(stderr, "failed to read PCM output chunk\n");
            return false;
        }
        offset += read;
    }
    double energy = 0.0;
    for (float sample : *pcm) {
        if (!std::isfinite(sample)) {
            std::fprintf(stderr, "PCM contains non-finite samples\n");
            return false;
        }
        energy += static_cast<double>(sample) * sample;
    }
    *rms = std::sqrt(energy / pcm->size());
    if (*rms < 1e-5) {
        std::fprintf(stderr, "PCM output is effectively silent\n");
        return false;
    }
    return true;
}

static bool same_pcm(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct prompt_probe {
    std::atomic<int8_t> flag{0};
    bool raise = false;
    bool throw_on_eval = false;
    std::atomic<int> callback_calls{0};
    std::atomic<int> callback_aborts{0};

    int8_t *byte() { return reinterpret_cast<int8_t *>(&flag); }
};

static bool raise_during_prompt(ggml_tensor *, bool ask, void *data) {
    auto *probe = static_cast<prompt_probe *>(data);
    if (ask && probe->throw_on_eval) {
        probe->throw_on_eval = false;
        throw std::runtime_error("prompt decode probe");
    }
    if (ask && probe->raise) {
        probe->flag.store(1);
        probe->raise = false;
    }
    return !ask;
}

static bool caller_abort_callback(void *data) {
    auto *probe = static_cast<prompt_probe *>(data);
    ++probe->callback_calls;
    if (llama_dart_cancel_flag_abort_callback(probe->byte())) {
        ++probe->callback_aborts;
        return true;
    }
    return false;
}

static bool eval_scope_is_clear() {
    ggml_tensor weight{};
    weight.ne[0] = 3000;
    ggml_tensor node{};
    node.flags = GGML_TENSOR_FLAG_COMPUTE;
    node.op = GGML_OP_MUL_MAT;
    node.ne[0] = 1'000'000;
    node.ne[1] = node.ne[2] = node.ne[3] = 1;
    node.src[0] = &weight;
    node.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 1);
    const bool clear = node.buffer != nullptr &&
                       !llama_dart_tts_eval_callback(&node, true, nullptr);
    ggml_backend_buffer_free(node.buffer);
    return clear;
}

static bool check_prompt_cancel(llama_dart_tts *tts, llama_context *ctx,
                                llama_dart_tts_request &request,
                                const llama_dart_tts_info &info,
                                const std::vector<float> &expected_pcm,
                                prompt_probe &probe) {
    for (bool attach_flag : {true, false}) {
        for (bool callback : {false, true}) {
            llama_set_abort_callback(ctx, callback ? caller_abort_callback : nullptr,
                                     callback ? &probe : nullptr);
            if (llama_dart_tts_reset(tts) != LLAMA_DART_TTS_STATUS_OK ||
                llama_dart_tts_start(tts, &request) != LLAMA_DART_TTS_STATUS_OK ||
                (attach_flag && llama_dart_tts_set_cancel_flag(tts, probe.byte()) !=
                                    LLAMA_DART_TTS_STATUS_OK)) {
                std::fprintf(stderr, "failed to prepare prompt cancellation probe\n");
                return false;
            }
            const auto expected = attach_flag ? LLAMA_DART_TTS_STATUS_CANCELLED
                : callback ? LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR : LLAMA_DART_TTS_STATUS_OK;
            probe.raise = true;
            const int aborts_before = probe.callback_aborts.load();
            llama_dart_tts_progress progress{};
            progress.struct_size = sizeof(progress);
            const auto status = llama_dart_tts_step(tts, &progress);
            const auto expected_state = attach_flag ? LLAMA_DART_TTS_STATE_CANCELLED
                : callback ? LLAMA_DART_TTS_STATE_FAILED : LLAMA_DART_TTS_STATE_GENERATING;
            if (status != expected || progress.state != expected_state || !eval_scope_is_clear() ||
                (probe.callback_aborts.load() > aborts_before) != callback ||
                probe.flag.load() != 1) {
                std::fprintf(stderr, "prompt flag=%d callback=%d returned status=%d state=%d\n",
                             attach_flag, callback, status, progress.state);
                return false;
            }

            probe.flag.store(0);
            const int calls_before = probe.callback_calls.load();
            std::vector<float> pcm;
            double rms = 0.0;
            if (llama_dart_tts_reset(tts) != LLAMA_DART_TTS_STATUS_OK ||
                !synthesize(tts, &request, info, &pcm, &progress, &rms) ||
                !same_pcm(pcm, expected_pcm) ||
                ((probe.callback_calls.load() > calls_before) != callback)) {
                std::fprintf(stderr, "prompt cancellation changed callback or reset PCM\n");
                return false;
            }
        }
    }
    if (llama_dart_tts_start(tts, &request) != LLAMA_DART_TTS_STATUS_OK) {
        return false;
    }
    probe.throw_on_eval = true;
    llama_dart_tts_progress progress{};
    progress.struct_size = sizeof(progress);
    const auto status = llama_dart_tts_step(tts, &progress);
    const char *error = llama_dart_last_error();
    if (status != LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR ||
        error == nullptr || std::strcmp(error, "prompt decode probe") != 0 ||
        !eval_scope_is_clear()) {
        std::fprintf(stderr, "prompt decode exception was not contained\n");
        return false;
    }
    const int calls_before = probe.callback_calls.load();
    std::vector<float> pcm;
    double rms = 0.0;
    if (llama_dart_tts_reset(tts) != LLAMA_DART_TTS_STATUS_OK ||
        !synthesize(tts, &request, info, &pcm, &progress, &rms) ||
        !same_pcm(pcm, expected_pcm) || probe.callback_calls.load() == calls_before) {
        std::fprintf(stderr, "prompt decode exception changed callback or reset PCM\n");
        return false;
    }
    llama_set_abort_callback(ctx, nullptr, nullptr);
    return llama_dart_tts_reset(tts) == LLAMA_DART_TTS_STATUS_OK;
}

static bool check_reference_cancel(llama_dart_tts *tts,
                                    const llama_dart_tts_request &request,
                                    reference_probe &probe) {
    std::atomic<int8_t> flag{0};
    const auto *byte = reinterpret_cast<const int8_t *>(&flag);
    auto try_start = [&](const llama_dart_tts_request &req, llama_dart_tts_status expected) {
        if (llama_dart_tts_reset(tts) != LLAMA_DART_TTS_STATUS_OK ||
            llama_dart_tts_set_cancel_flag(tts, byte) != LLAMA_DART_TTS_STATUS_OK) {
            return false;
        }
        probe.entered = false;
        task_breaks = 0;
        const auto actual = llama_dart_tts_start(tts, &req);
        if (actual != expected || !eval_scope_is_clear()) {
            std::fprintf(stderr, "reference start returned %d, expected %d, or leaked eval scope\n",
                         actual, expected);
            return false;
        }
        return true;
    };

    flag.store(1);
    if (!try_start(request, LLAMA_DART_TTS_STATUS_CANCELLED) || probe.entered) {
        std::fprintf(stderr, "a pre-raised flag did not prevent reference encoding\n");
        return false;
    }
    flag.store(0);
    probe.flag = &flag;
    if (!try_start(request, LLAMA_DART_TTS_STATUS_CANCELLED) || !probe.entered || task_breaks == 0) {
        std::fprintf(stderr, "reference encoding did not break on the attached flag\n");
        return false;
    }
    flag.store(0);
    probe.flag = nullptr;
    probe.throw_on_eval = true;
    if (!try_start(request, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR) || !probe.entered) {
        std::fprintf(stderr, "reference encode exception was not contained\n");
        return false;
    }
    probe.throw_on_eval = false;
    auto invalid = request;
    invalid.language = "unknown_language_for_smoke";
    if (!try_start(invalid, LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR) ||
        !try_start(request, LLAMA_DART_TTS_STATUS_OK) || !probe.entered) {
        std::fprintf(stderr, "reference start did not recover from failure\n");
        return false;
    }
    return llama_dart_tts_reset(tts) == LLAMA_DART_TTS_STATUS_OK;
}

static bool cancel_during_long_step(llama_dart_tts *tts,
                                    llama_dart_tts_request *request,
                                    std::atomic<int8_t> *flag,
                                    bool lower_flag_after_break,
                                    int target_frame,
                                    double cancel_after_ms,
                                    double return_within_ms,
                                    double *cancel_to_return_ms,
                                    int *frames_before_cancel) {
    static_assert(sizeof(std::atomic<int8_t>) == sizeof(int8_t),
                  "the cancel flag must be a plain byte");
    if (llama_dart_tts_start(tts, request) != LLAMA_DART_TTS_STATUS_OK) {
        std::fprintf(stderr, "failed to start in-step cancel probe: %s\n",
                     llama_dart_tts_last_error(tts));
        return false;
    }
    if (flag != nullptr &&
        llama_dart_tts_set_cancel_flag(tts, reinterpret_cast<const int8_t *>(flag)) !=
            LLAMA_DART_TTS_STATUS_OK) {
        std::fprintf(stderr, "failed to attach cancel flag\n");
        return false;
    }
    task_breaks = 0;
    lower_after_break = lower_flag_after_break ? flag : nullptr;
    std::atomic<int> running_step{-1};
    std::atomic<int> running_after_frames{0};
    std::atomic<int64_t> running_since{0};
    std::atomic<int> cancelled_step{-1};
    std::atomic<int64_t> cancelled_at{0};
    std::atomic<bool> done{false};
    const auto origin = steady_clock::now();
    auto since_origin = [&origin] {
        return std::chrono::duration_cast<std::chrono::microseconds>(
                   steady_clock::now() - origin)
            .count();
    };
    std::thread canceller([&] {
        while (!done.load()) {
            const int step = running_step.load();
            if (step >= 0 && running_after_frames.load() == target_frame &&
                since_origin() - running_since.load() >= cancel_after_ms * 1000.0) {
                cancelled_at.store(since_origin());
                cancelled_step.store(step);
                if (flag != nullptr) {
                    flag->store(1);
                } else {
                    llama_dart_tts_cancel(tts);
                }
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
    llama_dart_tts_progress progress{};
    llama_dart_tts_status status = LLAMA_DART_TTS_STATUS_OK;
    int step = 0;
    int64_t returned_at = 0;
    bool succeeded_after_a_break = false;
    for (;; ++step) {
        const int frames = progress.frames_generated;
        progress.struct_size = sizeof(progress);
        running_since.store(since_origin());
        running_after_frames.store(frames);
        running_step.store(step);
        status = llama_dart_tts_step(tts, &progress);
        running_step.store(-1);
        returned_at = since_origin();
        succeeded_after_a_break = succeeded_after_a_break || succeeded_after_break(step, status);
        if (status != LLAMA_DART_TTS_STATUS_OK ||
            progress.state == LLAMA_DART_TTS_STATE_COMPLETED) {
            break;
        }
    }
    done.store(true);
    canceller.join();
    lower_after_break = nullptr;
    const bool same_step = cancelled_step.load() == step;
    *cancel_to_return_ms = (returned_at - cancelled_at.load()) / 1000.0;
    *frames_before_cancel = progress.frames_generated;
    if (llama_dart_tts_reset(tts) != LLAMA_DART_TTS_STATUS_OK) {
        std::fprintf(stderr, "reset after in-step cancel probe failed\n");
        return false;
    }
    if (cancelled_step.load() < 0) {
        std::fprintf(stderr, "step after frame %d did not run %.1f ms, so the in-step cancel never fired\n",
                     target_frame, cancel_after_ms);
        return false;
    }
    if (succeeded_after_a_break) {
        return false;
    }
    if (lower_flag_after_break && task_breaks == 0) {
        std::fprintf(stderr, "the decode never broke, so the flag was never lowered\n");
        return false;
    }
    if (!same_step || status != LLAMA_DART_TTS_STATUS_CANCELLED ||
        progress.state != LLAMA_DART_TTS_STATE_CANCELLED) {
        std::fprintf(stderr,
                     "in-step cancel at step %d ended at step %d with status %d state %d\n",
                     cancelled_step.load(), step, static_cast<int>(status),
                     static_cast<int>(progress.state));
        return false;
    }
    if (*cancel_to_return_ms > return_within_ms) {
        std::fprintf(stderr, "in-step cancel took %.1f ms to return, bound %.1f ms\n",
                     *cancel_to_return_ms, return_within_ms);
        return false;
    }
    return true;
}

int main(int argc, char **argv) {
    const bool use_gpu = argc > 1 && std::strcmp(argv[argc - 1], "--gpu") == 0;
    const int value_argc = argc - (use_gpu ? 1 : 0);
    if (value_argc < 4 || value_argc > 7) {
        std::fprintf(stderr,
                     "usage: %s MODEL MMPROJ OUTPUT_WAV [TEXT] [LANGUAGE] "
                     "[SPEAKER_AUDIO] [--gpu]\n",
                     argv[0]);
        return 2;
    }
    const char *text = value_argc >= 5 ? argv[4] : "Hello from Llama Dart.";
    const char *language = value_argc >= 6 ? argv[5] : "en";
    const std::vector<unsigned char> speaker =
        value_argc >= 7 ? read_file(argv[6]) : std::vector<unsigned char>();
    if (value_argc >= 7 && speaker.empty()) {
        std::fprintf(stderr, "failed to read speaker audio\n");
        return 2;
    }

    const llama_backend_guard backend;
    llama_dart_set_log_level(4);
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = use_gpu ? 99 : 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], model_params), llama_model_free);
    if (model == nullptr) {
        std::fprintf(stderr, "failed to load model\n");
        return 1;
    }
    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = 4096;
    context_params.n_batch = 512;
    context_params.n_ubatch = 512;
    context_params.n_seq_max = 2;
    context_params.embeddings = true;
    prompt_probe prompt;
    if (!use_gpu) {
        context_params.cb_eval = raise_during_prompt;
        context_params.cb_eval_user_data = &prompt;
    }
    std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), context_params), llama_free);
    if (context == nullptr) {
        std::fprintf(stderr, "failed to create context\n");
        return 1;
    }
    mtmd_context_params mtmd_params = mtmd_context_params_default();
    mtmd_params.use_gpu = use_gpu;
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> plain_mtmd(
        mtmd_init_from_file(argv[2], model.get(), mtmd_params), mtmd_free);
    mtmd_params.cb_eval = recording_eval_callback;
    reference_probe reference{};
    mtmd_params.cb_eval_user_data = &reference;
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> mtmd(
        mtmd_init_from_file(argv[2], model.get(), mtmd_params), mtmd_free);
    if (plain_mtmd == nullptr || mtmd == nullptr) {
        std::fprintf(stderr, "failed to load mmproj\n");
        return 1;
    }

    llama_dart_tts_info info{};
    info.struct_size = sizeof(info);
    if (llama_dart_tts_get_info(mtmd.get(), &info) != LLAMA_DART_TTS_STATUS_OK) {
        std::fprintf(stderr, "mmproj does not support TTS\n");
        return 1;
    }
    if (info.api_version != LLAMA_DART_TTS_API_VERSION || info.sample_rate <= 0 || info.channels != 1) {
        std::fprintf(stderr, "invalid TTS capability metadata\n");
        return 1;
    }
    if ((info.capabilities & LLAMA_DART_TTS_CAPABILITY_LANGUAGE) == 0 ||
        (!speaker.empty() &&
         (info.capabilities & LLAMA_DART_TTS_CAPABILITY_SPEAKER_REFERENCE) == 0)) {
        std::fprintf(stderr, "missing required TTS capability metadata\n");
        return 1;
    }
    llama_dart_tts_status status = LLAMA_DART_TTS_STATUS_OK;
    std::unique_ptr<llama_dart_tts, decltype(&llama_dart_tts_free)> tts(
        llama_dart_tts_init(context.get(), mtmd.get(), &status), llama_dart_tts_free);
    std::unique_ptr<llama_dart_tts, decltype(&llama_dart_tts_free)> plain_tts(
        llama_dart_tts_init(context.get(), plain_mtmd.get(), &status), llama_dart_tts_free);
    if (tts == nullptr || plain_tts == nullptr) {
        std::fprintf(stderr, "failed to initialize TTS wrapper: %d\n", static_cast<int>(status));
        return 1;
    }
    llama_dart_tts_request request = llama_dart_tts_request_default();
    request.text = text;
    request.text_length = std::char_traits<char>::length(text);
    request.language = language;
    request.seed = 1;
    request.speaker_audio = speaker.empty() ? nullptr : speaker.data();
    request.speaker_audio_length = speaker.size();
    llama_dart_tts_request invalid_request = request;
    invalid_request.top_p = std::numeric_limits<float>::quiet_NaN();
    if (llama_dart_tts_start(tts.get(), &invalid_request) !=
        LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT) {
        std::fprintf(stderr, "non-finite sampling validation failed\n");
        return 1;
    }
    // Qwen3 takes a speaker reference, so a malformed one is a decode failure.
    const unsigned char bad_speaker[] = {0};
    llama_dart_tts_request bad_speaker_request = request;
    bad_speaker_request.speaker_audio = bad_speaker;
    bad_speaker_request.speaker_audio_length = sizeof(bad_speaker);
    if (llama_dart_tts_start(tts.get(), &bad_speaker_request) !=
        LLAMA_DART_TTS_STATUS_SPEAKER_DECODE_FAILED) {
        std::fprintf(stderr, "a malformed Qwen3 speaker reference was not decoded\n");
        return 1;
    }
    std::atomic<int8_t> cancel_flag{0};
    const int8_t *cancel_flag_address = reinterpret_cast<const int8_t *>(&cancel_flag);
    if (llama_dart_tts_set_cancel_flag(tts.get(), cancel_flag_address) !=
            LLAMA_DART_TTS_STATUS_INVALID_STATE ||
        llama_dart_tts_set_cancel_flag(tts.get(), nullptr) !=
            LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT) {
        std::fprintf(stderr, "cancel flag validation failed\n");
        return 1;
    }
    if (llama_dart_tts_start(tts.get(), &request) != LLAMA_DART_TTS_STATUS_OK) {
        std::fprintf(stderr, "failed to start cancellation probe: %s\n",
                     llama_dart_tts_last_error(tts.get()));
        return 1;
    }
    llama_dart_tts_cancel(tts.get());
    llama_dart_tts_progress cancelled{};
    cancelled.struct_size = sizeof(cancelled);
    if (llama_dart_tts_step(tts.get(), &cancelled) != LLAMA_DART_TTS_STATUS_CANCELLED ||
        cancelled.state != LLAMA_DART_TTS_STATE_CANCELLED ||
        llama_dart_tts_reset(tts.get()) != LLAMA_DART_TTS_STATUS_OK) {
        std::fprintf(stderr, "TTS cancellation/reset probe failed\n");
        return 1;
    }

    std::vector<float> plain_pcm;
    llama_dart_tts_progress plain_progress{};
    double plain_rms = 0.0;
    if (!synthesize(plain_tts.get(), &request, info, &plain_pcm, &plain_progress, &plain_rms)) {
        return 1;
    }
    if (!use_gpu &&
        ((!speaker.empty() && !check_reference_cancel(tts.get(), request, reference)) ||
         !check_prompt_cancel(tts.get(), context.get(), request, info, plain_pcm, prompt))) {
        return 1;
    }

    std::vector<float> first_pcm;
    llama_dart_tts_progress first_progress{};
    double first_rms = 0.0;
    std::vector<step_trace> first_trace;
    if (!synthesize(tts.get(), &request, info, &first_pcm, &first_progress, &first_rms,
                    &first_trace)) {
        return 1;
    }
    if (!same_pcm(first_pcm, plain_pcm)) {
        std::fprintf(stderr, "the eval callback changed uncancelled PCM\n");
        return 1;
    }
    const double decode_ms = first_trace.back().ms;
    for (const step_trace &trace : first_trace) {
        if (trace.ms < decode_ms / 4 && trace.chunk_boundaries != 0) {
            std::fprintf(stderr, "a %.1f ms frame step was split into chunks\n", trace.ms);
            return 1;
        }
    }
    const int chunk_divisor = use_gpu ? 4 : 12;
    if (first_trace.back().longest_chunk_ms > decode_ms / chunk_divisor) {
        std::fprintf(stderr, "a %.1f ms chunk of the %.1f ms final audio decode exceeds 1/%d\n",
                     first_trace.back().longest_chunk_ms, decode_ms, chunk_divisor);
        return 1;
    }

    double final_cancel_ms = 0.0;
    int final_cancel_frames = 0;
    if (!cancel_during_long_step(tts.get(), &request, nullptr, false,
                                 first_progress.frames_generated, decode_ms / 4,
                                 decode_ms / 3, &final_cancel_ms, &final_cancel_frames)) {
        return 1;
    }
    llama_dart_tts_request long_request = request;
    long_request.text = long_text;
    long_request.text_length = std::char_traits<char>::length(long_text);

    double lowered_final_ms = 0.0;
    int lowered_final_frames = 0;
    std::atomic<int8_t> lowered_final_flag{0};
    const bool lowered_final_ok = cancel_during_long_step(
        tts.get(), &request, &lowered_final_flag, true, first_progress.frames_generated,
        decode_ms / 4, decode_ms / 3,
        &lowered_final_ms, &lowered_final_frames);
    if (!lowered_final_ok) {
        std::fprintf(stderr, "end-of-speech probe with the flag lowered after the break failed\n");
    }
    double lowered_window_ms = 0.0;
    int lowered_window_frames = 0;
    std::atomic<int8_t> lowered_window_flag{0};
    bool lowered_window_ok = cancel_during_long_step(
        tts.get(), &long_request, &lowered_window_flag, true, qwen3_window_frames - 1,
        decode_ms / 4, decode_ms / 3,
        &lowered_window_ms, &lowered_window_frames);
    if (lowered_window_ok && lowered_window_frames != qwen3_window_frames - 1) {
        std::fprintf(stderr,
                     "the lowered-flag cancel landed after %d frames, not in the frame-%d window\n",
                     lowered_window_frames, qwen3_window_frames);
        lowered_window_ok = false;
    }
    if (!lowered_window_ok) {
        std::fprintf(stderr, "window probe with the flag lowered after the break failed\n");
    }
    if (!lowered_final_ok || !lowered_window_ok) {
        return 1;
    }

    double window_cancel_ms = 0.0;
    int window_cancel_frames = 0;
    if (!cancel_during_long_step(tts.get(), &long_request, &cancel_flag, false,
                                 qwen3_window_frames - 1, decode_ms / 4,
                                 decode_ms / 3, &window_cancel_ms, &window_cancel_frames)) {
        return 1;
    }

    request.sequence_id = 1;
    std::vector<float> second_pcm;
    llama_dart_tts_progress second_progress{};
    double second_rms = 0.0;
    if (!synthesize(tts.get(), &request, info, &second_pcm, &second_progress, &second_rms)) {
        return 1;
    }
    if (!same_pcm(second_pcm, first_pcm)) {
        std::fprintf(stderr, "a repeated seed did not repeat the first synthesis's PCM\n");
        return 1;
    }

    // Streamed PCM: the first window of 72 frames is 138,240 samples, and the
    // streamed task ends on the PCM of a plain task with the same request.
    if ((info.capabilities & LLAMA_DART_TTS_CAPABILITY_STREAMING_PCM) == 0) {
        std::fprintf(stderr, "Qwen3-TTS does not report streamed PCM\n");
        return 1;
    }
    std::vector<float> long_plain_pcm;
    llama_dart_tts_progress long_plain_progress{};
    double long_plain_rms = 0.0;
    if (!synthesize(tts.get(), &long_request, info, &long_plain_pcm, &long_plain_progress, &long_plain_rms)) {
        return 1;
    }
    tts_stream_smoke::expectation expected_window;
    expected_window.first_frames = qwen3_window_frames;
    expected_window.first_samples = 138240;
    expected_window.min_growth_steps = 2;
    tts_stream_smoke::streamed_run streamed;
    if (!tts_stream_smoke::run_streamed(tts.get(), long_request, nullptr, info.sample_rate, expected_window,
                                        &streamed)) {
        return 1;
    }
    if (!same_pcm(streamed.pcm, long_plain_pcm)) {
        std::fprintf(stderr, "the streamed PCM differs from the plain PCM of the same seed\n");
        return 1;
    }
    if (!tts_stream_smoke::plain_task_hides_pcm(tts.get(), long_request, nullptr, 3)) {
        return 1;
    }
    if (!tts_stream_smoke::streamed_cancel(tts.get(), long_request, nullptr)) {
        return 1;
    }
    std::vector<float> after_cancel_pcm;
    llama_dart_tts_progress after_cancel_progress{};
    double after_cancel_rms = 0.0;
    if (!synthesize(tts.get(), &long_request, info, &after_cancel_pcm, &after_cancel_progress,
                    &after_cancel_rms) ||
        !same_pcm(after_cancel_pcm, long_plain_pcm)) {
        std::fprintf(stderr, "the seed did not repeat after a streamed cancel\n");
        return 1;
    }

    // A greedy talker leaves the seed only to the code predictor.
    llama_dart_tts_request greedy_request = request;
    greedy_request.temperature = 0.0f;
    std::vector<float> greedy_pcm[2];
    for (uint32_t seed = 1; seed <= 2; ++seed) {
        llama_dart_tts_progress greedy_progress{};
        double greedy_rms = 0.0;
        greedy_request.seed = seed;
        if (!synthesize(tts.get(), &greedy_request, info, &greedy_pcm[seed - 1],
                        &greedy_progress, &greedy_rms)) {
            return 1;
        }
    }
    if (same_pcm(greedy_pcm[0], greedy_pcm[1])) {
        std::fprintf(stderr, "the seed did not reach the code predictor\n");
        return 1;
    }
    if (llama_dart_tts_reset(tts.get()) != LLAMA_DART_TTS_STATUS_OK) {
        std::fprintf(stderr, "TTS final reset failed\n");
        return 1;
    }
    if (!write_wav(argv[3], second_pcm, info.sample_rate)) {
        std::fprintf(stderr, "failed to write WAV output\n");
        return 1;
    }
    std::printf("PASS backend=%s model_type=%d sample_rate=%d "
                "first_samples=%zu second_samples=%zu "
                "first_frames=%d second_frames=%d first_rms=%.6f second_rms=%.6f "
                "decode_ms=%.1f decode_chunks=%d longest_chunk_ms=%.1f "
                "final_cancel_ms=%.1f final_cancel_frames=%d "
                "window_cancel_ms=%.1f window_cancel_frames=%d "
                "lowered_final_ms=%.1f lowered_final_frames=%d "
                "lowered_window_ms=%.1f lowered_window_frames=%d "
                "stream_growth_steps=%d stream_first_samples=%lld\n",
                use_gpu ? "gpu" : "cpu", static_cast<int>(info.model_type),
                info.sample_rate, first_pcm.size(),
                second_pcm.size(), first_progress.frames_generated,
                second_progress.frames_generated, first_rms, second_rms, decode_ms,
                first_trace.back().chunk_boundaries + 1, first_trace.back().longest_chunk_ms,
                final_cancel_ms, final_cancel_frames,
                window_cancel_ms, window_cancel_frames,
                lowered_final_ms, lowered_final_frames,
                lowered_window_ms, lowered_window_frames, streamed.growth_steps,
                static_cast<long long>(streamed.first_samples));
    return 0;
}
