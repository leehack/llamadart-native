#ifdef NDEBUG
#error "Wrapper contract tests require active assertions in every configuration"
#endif

#include "llama_dart_wrapper.h"
#include "ggml-backend.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

LLAMADART_API struct llama_dart_tts *llama_dart_test_tts_create_streamed_dummy(
    struct llama_context *llama);
LLAMADART_API enum llama_dart_tts_status llama_dart_test_tts_setup_reference(
    struct llama_dart_tts *tts, enum llama_dart_tts_model_type type,
    int32_t (*encode)(void *), void *data);
LLAMADART_API bool llama_dart_test_tts_has_cancel_flag(const struct llama_dart_tts *tts);

static void test_cancel_flag_attachment(void) {
    struct llama_dart_tts *tts = llama_dart_test_tts_create_streamed_dummy(NULL);
    assert(tts != NULL);
    const int8_t flag = 0;
    assert(llama_dart_tts_set_cancel_flag(tts, &flag) == LLAMA_DART_TTS_STATUS_OK);
    assert(llama_dart_tts_reset(tts) == LLAMA_DART_TTS_STATUS_OK);
    assert(!llama_dart_test_tts_has_cancel_flag(tts));
    assert(llama_dart_tts_set_cancel_flag(tts, &flag) == LLAMA_DART_TTS_STATUS_OK);
    llama_dart_tts_free(tts);
}

struct reference_probe {
    struct llama_dart_tts *tts;
    bool entered;
    bool interruptible;
};

static int32_t fake_reference_encode(void *data) {
    struct reference_probe *probe = data;
    probe->entered = true;
    struct ggml_tensor weights = {0};
    weights.ne[0] = 3000;
    struct ggml_tensor matmul = {0};
    matmul.flags = GGML_TENSOR_FLAG_COMPUTE;
    matmul.op = GGML_OP_MUL_MAT;
    matmul.ne[0] = 1000000;
    matmul.ne[1] = matmul.ne[2] = matmul.ne[3] = 1;
    matmul.src[0] = &weights;
    assert(!llama_dart_tts_eval_callback(&matmul, true, NULL));
    matmul.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 1);
    assert(matmul.buffer != NULL);
    assert(llama_dart_tts_eval_callback(&matmul, true, NULL) == probe->interruptible);
    llama_dart_tts_cancel(probe->tts);
    assert(llama_dart_tts_eval_callback(&matmul, false, NULL) == !probe->interruptible);
    ggml_backend_buffer_free(matmul.buffer);
    return 1;
}

static void test_reference_cancellation(void) {
    const enum llama_dart_tts_model_type types[] = {
        LLAMA_DART_TTS_MODEL_TYPE_QWEN3, LLAMA_DART_TTS_MODEL_TYPE_CHATTERBOX,
        LLAMA_DART_TTS_MODEL_TYPE_UNKNOWN,
    };
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); ++i) {
        struct reference_probe probe = {llama_dart_test_tts_create_streamed_dummy(NULL),
                                        false, types[i] == LLAMA_DART_TTS_MODEL_TYPE_QWEN3};
        assert(probe.tts != NULL);
        const int8_t raised = 1;
        const int8_t clear = 0;
        assert(llama_dart_tts_reset(probe.tts) == LLAMA_DART_TTS_STATUS_OK);
        assert(llama_dart_tts_set_cancel_flag(probe.tts, &raised) == LLAMA_DART_TTS_STATUS_OK);
        assert(llama_dart_test_tts_setup_reference(probe.tts, types[i], fake_reference_encode, &probe) ==
               LLAMA_DART_TTS_STATUS_CANCELLED);
        assert(!probe.entered);
        assert(!llama_dart_test_tts_has_cancel_flag(probe.tts));
        assert(llama_dart_tts_set_cancel_flag(probe.tts, &clear) == LLAMA_DART_TTS_STATUS_INVALID_STATE);
        assert(llama_dart_tts_reset(probe.tts) == LLAMA_DART_TTS_STATUS_OK);
        assert(llama_dart_tts_set_cancel_flag(probe.tts, &clear) == LLAMA_DART_TTS_STATUS_OK);
        assert(llama_dart_test_tts_setup_reference(probe.tts, types[i], fake_reference_encode, &probe) ==
               LLAMA_DART_TTS_STATUS_CANCELLED);
        assert(probe.entered);
        assert(!llama_dart_test_tts_has_cancel_flag(probe.tts));
        llama_dart_tts_free(probe.tts);
    }
}

static void test_context_probe_invalid_arguments(uint32_t accepted_types) {
    // MSVC's default C mode lacks max_align_t. Neither handle may be dereferenced.
    union {
        long long integer;
        long double floating;
        void *object;
        void (*function)(void);
    } placeholder;
    const struct llama_context *llama = (const struct llama_context *)&placeholder;
    const struct mtmd_context *mtmd = (const struct mtmd_context *)&placeholder;
    struct llama_dart_tts_info info;
    unsigned char before[sizeof(info)];
    memset(&info, 0x5a, sizeof(info));
    info.struct_size = sizeof(info);
    memcpy(before, &info, sizeof(info));

    assert(llama_dart_tts_get_info_for_context(NULL, mtmd, accepted_types, &info) ==
           LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(memcmp(&info, before, sizeof(info)) == 0);
    assert(llama_dart_last_error() == NULL);
    assert(llama_dart_tts_get_info_for_context(llama, NULL, accepted_types, &info) ==
           LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(memcmp(&info, before, sizeof(info)) == 0);
    assert(llama_dart_last_error() == NULL);
    assert(llama_dart_tts_get_info_for_context(llama, mtmd, accepted_types, NULL) ==
           LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_last_error() == NULL);

    info.struct_size = sizeof(info) - 1;
    memcpy(before, &info, sizeof(info));
    assert(llama_dart_tts_get_info_for_context(llama, mtmd, accepted_types, &info) ==
           LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(memcmp(&info, before, sizeof(info)) == 0);
    assert(llama_dart_last_error() == NULL);
}

int main(void) {
    assert(llama_dart_tts_api_version() == LLAMA_DART_TTS_API_VERSION);

    struct llama_dart_tts_request request = llama_dart_tts_request_default();
    assert(request.struct_size == sizeof(request));
    assert(request.sequence_id == 0);
    assert(request.prompt_batch_size == 512);
    assert(request.max_frames == 512);
    assert(request.top_k == 40);
    assert(request.top_p == 0.95f);
    assert(request.min_p == 0.0f);
    assert(request.temperature == 0.8f);
    assert(request.seed == LLAMA_DEFAULT_SEED);

    struct llama_dart_tts_info info = {0};
    info.struct_size = sizeof(info);
    assert(llama_dart_tts_get_info(NULL, &info) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_tts_get_info(NULL, NULL) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    info.struct_size = sizeof(info) - 1;
    assert(llama_dart_tts_get_info(NULL, &info) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);

    enum llama_dart_tts_status status = LLAMA_DART_TTS_STATUS_OK;
    assert(llama_dart_tts_init(NULL, NULL, &status) == NULL);
    assert(status == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);

    struct llama_dart_tts_progress progress = {0};
    progress.struct_size = sizeof(progress);
    assert(llama_dart_tts_start(NULL, &request) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_tts_step(NULL, &progress) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    progress.struct_size = sizeof(progress) - 1;
    assert(llama_dart_tts_step(NULL, &progress) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_tts_reset(NULL) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);

    struct llama_dart_tts_output_info output = {0};
    output.struct_size = sizeof(output);
    assert(llama_dart_tts_get_output_info(NULL, &output) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    output.struct_size = sizeof(output) - 1;
    assert(llama_dart_tts_get_output_info(NULL, &output) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);

    size_t count = 0;
    assert(llama_dart_tts_read_pcm(NULL, 0, NULL, 0, &count) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(strcmp(llama_dart_tts_last_error(NULL), "invalid TTS handle") == 0);

    llama_dart_tts_cancel(NULL);
    const int8_t flag = 1;
    assert(llama_dart_tts_set_cancel_flag(NULL, &flag) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);

    struct ggml_tensor node;
    memset(&node, 0, sizeof(node));
    assert(!llama_dart_tts_eval_callback(&node, true, NULL));
    assert(llama_dart_tts_eval_callback(&node, false, NULL));

    llama_dart_tts_free(NULL);
    test_cancel_flag_attachment();
    test_reference_cancellation();

    const uint32_t qwen3 = 1u << LLAMA_DART_TTS_MODEL_TYPE_QWEN3;
    const uint32_t lfm3 = 1u << LLAMA_DART_TTS_MODEL_TYPE_LFM3_AUDIO;
    const uint32_t soprano = 1u << LLAMA_DART_TTS_MODEL_TYPE_SOPRANO;
    const uint32_t chatterbox = 1u << LLAMA_DART_TTS_MODEL_TYPE_CHATTERBOX;
    const uint32_t pocket = 1u << LLAMA_DART_TTS_MODEL_TYPE_POCKET_TTS;
    const uint32_t kokoro = 1u << LLAMA_DART_TTS_MODEL_TYPE_KOKORO;
    const uint32_t voxcpm2 = 1u << LLAMA_DART_TTS_MODEL_TYPE_VOXCPM2;
    // Read from the checked-out llama.cpp headers, not from the build's own
    // probes, which would agree with a probe that wrongly compiled a type out.
    const char *expected_text = getenv("LLAMADART_EXPECTED_TTS_MODEL_TYPES");
    assert(expected_text != NULL && *expected_text != '\0');
    const uint32_t expected = (uint32_t)strtoul(expected_text, NULL, 0);
    const uint32_t supported = llama_dart_tts_supported_model_types();
    if (supported != expected) {
        fprintf(stderr,
                "supported TTS model types 0x%x, expected 0x%x (qwen3 0x%x, lfm3 0x%x, soprano 0x%x, "
                "chatterbox 0x%x, pocket 0x%x, kokoro 0x%x, voxcpm2 0x%x)\n",
                supported, expected, qwen3, lfm3, soprano, chatterbox, pocket, kokoro, voxcpm2);
    }
    assert(supported == expected);
    info.struct_size = sizeof(info);
    assert(llama_dart_tts_get_info_ext(NULL, qwen3 | lfm3, &info) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_tts_get_info_ext(NULL, qwen3 | lfm3, NULL) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    info.struct_size = sizeof(info) - 1;
    assert(llama_dart_tts_get_info_ext(NULL, qwen3 | lfm3, &info) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    status = LLAMA_DART_TTS_STATUS_OK;
    assert(llama_dart_tts_init_ext(NULL, NULL, qwen3 | lfm3, &status) == NULL);
    assert(status == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_tts_start_with_voice(NULL, &request, NULL) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_tts_start_with_voice(NULL, &request, "male") == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);

    assert(llama_dart_tts_start_streaming(NULL, &request, NULL) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_tts_start_streaming(NULL, &request, "male") == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(LLAMA_DART_TTS_CAPABILITY_STREAMING_PCM == 8u);

    const uint32_t all_types = qwen3 | lfm3 | soprano | chatterbox | pocket | kokoro | voxcpm2;
    test_context_probe_invalid_arguments(all_types);
    int32_t voice_count = -1;
    assert(llama_dart_tts_get_voice_count(NULL, all_types, &voice_count) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(voice_count == -1);
    assert(llama_dart_tts_get_voice_count(NULL, all_types, NULL) == LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    char voice_name[16] = "unchanged";
    size_t voice_length = 7;
    assert(llama_dart_tts_get_voice_name(NULL, all_types, 0, voice_name, sizeof(voice_name), &voice_length) ==
           LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_tts_get_voice_name(NULL, all_types, 0, NULL, 0, &voice_length) ==
           LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_tts_get_voice_name(NULL, all_types, 0, voice_name, sizeof(voice_name), NULL) ==
           LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
    assert(voice_length == 7 && strcmp(voice_name, "unchanged") == 0);

    // A failure that is not a caught exception leaves no last error.
    assert(llama_dart_last_error() == NULL);
    llama_dart_clear_last_error();
    assert(llama_dart_last_error() == NULL);
    return 0;
}
