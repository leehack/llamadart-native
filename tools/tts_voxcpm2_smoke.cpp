#include "tts_family_smoke.h"

#include <iterator>

using namespace tts_family_smoke;

namespace {

constexpr auto type = LLAMA_DART_TTS_MODEL_TYPE_VOXCPM2;
constexpr uint32_t bit = 1u << type;
constexpr int32_t sample_rate = 48000;
constexpr int32_t frame_samples = 7680;

bool empty_sequence(llama_context *context) {
    return llama_memory_seq_pos_max(llama_get_memory(context), 0) < 0;
}

bool reach_frame(llama_dart_tts *task, int32_t frame) {
    llama_dart_tts_progress progress{};
    progress.struct_size = sizeof(progress);
    while (progress.frames_generated < frame) {
        if (llama_dart_tts_step(task, &progress) != LLAMA_DART_TTS_STATUS_OK ||
            progress.state == LLAMA_DART_TTS_STATE_COMPLETED) {
            return fail("VoxCPM2 did not reach the in-flight frame");
        }
    }
    return progress.state == LLAMA_DART_TTS_STATE_GENERATING;
}

bool check_cancellation(llama_dart_tts *task, const llama_dart_tts_request &request) {
    if (llama_dart_tts_start(task, &request) != LLAMA_DART_TTS_STATUS_OK || !reach_frame(task, 3)) {
        return false;
    }
    llama_dart_tts_cancel(task);
    llama_dart_tts_progress progress{};
    progress.struct_size = sizeof(progress);
    if (llama_dart_tts_step(task, &progress) != LLAMA_DART_TTS_STATUS_CANCELLED ||
        progress.state != LLAMA_DART_TTS_STATE_CANCELLED || progress.frames_generated != 3 ||
        !tts_stream_smoke::reads_refused(task) ||
        llama_dart_tts_reset(task) != LLAMA_DART_TTS_STATUS_OK) {
        return fail("VoxCPM2 mid-generation cancel or reset failed");
    }
    return true;
}

bool run(const char *model, const char *projector, const char *output, const char *speaker, bool gpu) {
    std::vector<unsigned char> speaker_wav;
    if (speaker != nullptr) {
        std::ifstream input(speaker, std::ios::binary);
        speaker_wav.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
        if (speaker_wav.empty()) {
            return fail("failed to read the speaker reference");
        }
    }

    const backend_guard backend;
    auto fixture = load(model, projector, gpu, 4096);
    if (!fixture.mtmd ||
        !check_info(fixture, type, sample_rate,
                    LLAMA_DART_TTS_CAPABILITY_SPEAKER_REFERENCE)) {
        return false;
    }
    auto task = make_task(fixture, bit);
    if (!task) {
        return false;
    }
    auto request = speech_request();
    auto language = request;
    language.language = "en";
    if (llama_dart_tts_start_with_voice(task.get(), &request, "default") != LLAMA_DART_TTS_STATUS_UNSUPPORTED ||
        llama_dart_tts_start(task.get(), &language) != LLAMA_DART_TTS_STATUS_UNSUPPORTED ||
        llama_dart_tts_start_streaming(task.get(), &request, nullptr) != LLAMA_DART_TTS_STATUS_UNSUPPORTED) {
        return fail("VoxCPM2 accepted a voice name, language or streamed request");
    }

    synthesis first, repeat, other_seed, designed, clone, capped;
    if (!synthesize(task.get(), request, nullptr, sample_rate, &first) ||
        first.progress.truncated || first.progress.frames_generated >= request.max_frames ||
        first.pcm.size() != static_cast<size_t>(first.progress.frames_generated) * frame_samples ||
        !empty_sequence(fixture.context.get()) ||
        !synthesize(task.get(), request, nullptr, sample_rate, &repeat) ||
        !same_pcm(first.pcm, repeat.pcm)) {
        return fail("VoxCPM2 did not complete or repeat the default synthesis");
    }

    auto cap = request;
    cap.max_frames = 8;
    if (!synthesize(task.get(), cap, nullptr, sample_rate, &capped) ||
        !capped.progress.truncated || capped.progress.frames_generated != cap.max_frames ||
        capped.pcm.size() != static_cast<size_t>(cap.max_frames) * frame_samples) {
        return fail("VoxCPM2 did not cap at eight frames");
    }
    auto seed = request;
    seed.seed = 2;
    const std::string description = std::string("(A calm male narrator)") + request.text;
    auto design = request;
    design.text = description.data();
    design.text_length = description.size();
    if (!synthesize(task.get(), seed, nullptr, sample_rate, &other_seed) ||
        !synthesize(task.get(), design, nullptr, sample_rate, &designed) ||
        same_pcm(first.pcm, other_seed.pcm) || same_pcm(first.pcm, designed.pcm)) {
        return fail("VoxCPM2 seed or voice design failed to change the PCM");
    }
    if (!speaker_wav.empty()) {
        auto reference = request;
        reference.speaker_audio = speaker_wav.data();
        reference.speaker_audio_length = speaker_wav.size();
        if (!synthesize(task.get(), reference, nullptr, sample_rate, &clone) ||
            same_pcm(first.pcm, clone.pcm)) {
            return fail("VoxCPM2 speaker reference failed to change the PCM");
        }
    }

    auto second = make_task(fixture, bit);
    if (!second || !synthesize(second.get(), request, nullptr, sample_rate, &repeat) ||
        !same_pcm(first.pcm, repeat.pcm) || !empty_sequence(fixture.context.get()) ||
        !check_cancellation(task.get(), request) || !empty_sequence(fixture.context.get()) ||
        !synthesize(task.get(), request, nullptr, sample_rate, &repeat) ||
        !same_pcm(first.pcm, repeat.pcm)) {
        return fail("VoxCPM2 could not reuse its contexts after completion or cancellation");
    }

    if (llama_dart_tts_start(second.get(), &request) != LLAMA_DART_TTS_STATUS_OK ||
        !reach_frame(second.get(), 3)) {
        return fail("VoxCPM2 did not reach in-flight free probe");
    }
    second.reset();
    if (!empty_sequence(fixture.context.get())) {
        return fail("VoxCPM2 left the caller sequence populated after free");
    }
    if (!write_wav(std::string(output) + "-default.wav", first.pcm, sample_rate)) {
        return fail("failed to write VoxCPM2 WAV");
    }
    std::printf("voxcpm2 G1: PASS (%d frames, %zu samples, start %.3f s, synthesis %.3f s)\n",
                first.progress.frames_generated, first.pcm.size(), first.start_seconds, first.total_seconds);

    return true;
}

} // namespace

int main(int argc, char **argv) {
    const char *speaker = nullptr;
    bool gpu = false;
    int i = 4;
    for (; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0) {
            gpu = true;
        } else if (std::strcmp(argv[i], "--speaker") == 0 && i + 1 < argc) {
            speaker = argv[++i];
        } else {
            break;
        }
    }
    if (argc < 4 || i != argc) {
        std::fprintf(stderr, "usage: %s MODEL MMPROJ OUT_PREFIX [--speaker WAV] [--gpu]\n", argv[0]);
        return 2;
    }
    return run(argv[1], argv[2], argv[3], speaker, gpu) ? 0 : 1;
}
