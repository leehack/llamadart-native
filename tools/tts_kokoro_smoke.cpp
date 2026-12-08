#include "tts_family_smoke.h"

#include "mtmd.h"

#include <string>

using namespace tts_family_smoke;

namespace {

constexpr auto type = LLAMA_DART_TTS_MODEL_TYPE_KOKORO;
constexpr uint32_t bit = 1u << type;
constexpr int32_t sample_rate = 24000;

bool check_voices(const mtmd_context *mtmd) {
    int32_t count = -1;
    if (llama_dart_tts_get_voice_count(mtmd, older_types, &count) != LLAMA_DART_TTS_STATUS_UNSUPPORTED ||
        count != 0 ||
        llama_dart_tts_get_voice_count(mtmd, bit, &count) != LLAMA_DART_TTS_STATUS_OK ||
        count != 54) {
        return fail("Kokoro must advertise 54 voices only to opted-in callers");
    }
    size_t length = 0;
    char name[sizeof("af_heart")]{};
    if (llama_dart_tts_get_voice_name(mtmd, bit, 0, nullptr, 0, &length) != LLAMA_DART_TTS_STATUS_OK ||
        length != sizeof(name) - 1 ||
        llama_dart_tts_get_voice_name(mtmd, bit, 0, name, length, &length) !=
            LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT ||
        length != sizeof(name) - 1 ||
        llama_dart_tts_get_voice_name(mtmd, bit, 0, name, sizeof(name), &length) !=
            LLAMA_DART_TTS_STATUS_OK ||
        std::strcmp(name, "af_heart") != 0 ||
        llama_dart_tts_get_voice_name(mtmd, bit, count, nullptr, 0, &length) !=
            LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT) {
        return fail("Kokoro voice listing failed");
    }
    return true;
}

struct decode_cancel {
    llama_dart_tts *armed_task = nullptr;
    bool fired = false;

    static bool callback(ggml_tensor *tensor, bool ask, void *user_data) {
        auto &cancel = *static_cast<decode_cancel *>(user_data);
        if (!ask && cancel.armed_task != nullptr) {
            llama_dart_tts_cancel(cancel.armed_task);
            cancel.armed_task = nullptr;
            cancel.fired = true;
        }
        return llama_dart_tts_eval_callback(tensor, ask, nullptr);
    }
};

bool cancel_and_reset(llama_dart_tts *tts, llama_dart_tts_progress *progress) {
    return llama_dart_tts_step(tts, progress) == LLAMA_DART_TTS_STATUS_CANCELLED &&
           progress->state == LLAMA_DART_TTS_STATE_CANCELLED &&
           tts_stream_smoke::reads_refused(tts) &&
           llama_dart_tts_reset(tts) == LLAMA_DART_TTS_STATUS_OK;
}

bool check_cancellation(llama_dart_tts *tts, const llama_dart_tts_request &request, decode_cancel *cancel) {
    llama_dart_tts_progress progress{};
    progress.struct_size = sizeof(progress);
    if (llama_dart_tts_start(tts, &request) != LLAMA_DART_TTS_STATUS_OK) {
        return fail("failed to start the before-step cancel probe");
    }
    llama_dart_tts_cancel(tts);
    if (!cancel_and_reset(tts, &progress)) {
        return fail("failed to cancel before the first step");
    }
    if (llama_dart_tts_start(tts, &request) != LLAMA_DART_TTS_STATUS_OK ||
        llama_dart_tts_step(tts, &progress) != LLAMA_DART_TTS_STATUS_OK ||
        progress.state != LLAMA_DART_TTS_STATE_GENERATING) {
        return fail("failed to reach Kokoro's final decode");
    }
    cancel->armed_task = tts;
    if (!cancel_and_reset(tts, &progress) || !cancel->fired) {
        return fail("the eval callback did not cancel Kokoro's final decode");
    }
    return true;
}

bool run(const char *model, const char *projector, const char *output, bool gpu) {
    const backend_guard backend;
    decode_cancel cancel;
    auto fixture = load(model, projector, gpu, 512, decode_cancel::callback, &cancel);
    if (!fixture.mtmd ||
        !check_info(fixture, type, sample_rate, LLAMA_DART_TTS_CAPABILITY_LANGUAGE | LLAMA_DART_TTS_CAPABILITY_VOICE) ||
        !check_voices(fixture.mtmd.get())) {
        return false;
    }
    auto task = make_task(fixture, bit);
    if (!task) {
        return false;
    }

    auto request = speech_request();
    auto speaker = request;
    const unsigned char fake_audio[] = {0};
    speaker.speaker_audio = fake_audio;
    speaker.speaker_audio_length = sizeof(fake_audio);
    if (llama_dart_tts_start(task.get(), &speaker) != LLAMA_DART_TTS_STATUS_UNSUPPORTED ||
        llama_dart_tts_start_with_voice(task.get(), &request, "nope") != LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT ||
        llama_dart_tts_start_streaming(task.get(), &request, nullptr) != LLAMA_DART_TTS_STATUS_UNSUPPORTED) {
        return fail("invalid Kokoro request did not return the expected status");
    }

    synthesis first, named, repeat, emma, michael, british, long_run;
    if (!synthesize(task.get(), request, nullptr, sample_rate, &first) ||
        !synthesize(task.get(), request, "AF_HEART", sample_rate, &named) ||
        !synthesize(task.get(), request, nullptr, sample_rate, &repeat) ||
        !synthesize(task.get(), request, "bf_emma", sample_rate, &emma) ||
        !synthesize(task.get(), request, "am_michael", sample_rate, &michael)) {
        return false;
    }
    if (!same_pcm(first.pcm, named.pcm) || !same_pcm(first.pcm, repeat.pcm) ||
        same_pcm(first.pcm, emma.pcm) || same_pcm(first.pcm, michael.pcm) ||
        same_pcm(emma.pcm, michael.pcm)) {
        return fail("Kokoro voice or seed changed unexpectedly");
    }
    std::fprintf(stdout, "kokoro default: start %.3f s, synthesis %.3f s, %zu samples\n",
                 first.start_seconds, first.total_seconds, first.pcm.size());
    auto language = request;
    language.language = "en-gb";
    if (!synthesize(task.get(), language, "af_heart", sample_rate, &british) ||
        same_pcm(first.pcm, british.pcm)) {
        return fail("Kokoro en-gb did not change the default voice's PCM");
    }
    std::string long_text;
    for (int i = 0; i < 16; ++i) {
        long_text += request.text;
        long_text += ' ';
    }
    auto long_request = request;
    long_request.text = long_text.data();
    long_request.text_length = long_text.size();
    if (!synthesize(task.get(), long_request, nullptr, sample_rate, &long_run) ||
        long_run.prompt_steps < 2) {
        return fail("Kokoro did not split the long request across prompt steps");
    }
    for (const auto *out : {&first, &named, &repeat, &emma, &michael, &british, &long_run}) {
        if (out->progress.frames_generated != 0 || out->progress.truncated) {
            return fail("Kokoro reported autoregressive frames or truncation");
        }
    }

    if (!check_cancellation(task.get(), request, &cancel) ||
        !synthesize(task.get(), request, nullptr, sample_rate, &repeat) ||
        !same_pcm(first.pcm, repeat.pcm)) {
        return fail("Kokoro task did not recover cleanly after cancellation");
    }
    if (!write_wav(std::string(output) + "-default.wav", first.pcm, sample_rate)) {
        return fail("failed to write Kokoro WAV");
    }
    std::printf("kokoro: PASS (%d long prompt steps)\n", long_run.prompt_steps);
    return true;
}

} // namespace

int main(int argc, char **argv) {
    const bool gpu = argc == 5 && std::strcmp(argv[4], "--gpu") == 0;
    if (argc != 4 && !gpu) {
        std::fprintf(stderr, "usage: %s MODEL MMPROJ OUT_PREFIX [--gpu]\n", argv[0]);
        return 2;
    }
    return run(argv[1], argv[2], argv[3], gpu) ? 0 : 1;
}
