#ifdef NDEBUG
#error "Wrapper contract tests require active assertions in every configuration"
#endif

#include "llama_dart_wrapper.h"

#include <assert.h>
#include <stdint.h>
#include <string.h>

int main(void) {
    assert(llama_dart_diffusion_api_version() == LLAMA_DART_DIFFUSION_API_VERSION);

    struct llama_dart_diffusion_params params = llama_dart_diffusion_params_default();
    assert(params.struct_size == sizeof(params));
    assert(params.steps == 128);
    assert(params.max_length == 0);
    assert(params.algorithm == 4);
    assert(params.schedule == -1);
    assert(params.eps == 0.0f);
    assert(params.block_length == 0);
    assert(params.temperature == 0.0f);
    assert(params.top_k == 0);
    assert(params.top_p == 1.0f);
    assert(params.seed == 0);
    assert(params.cfg_scale == 0.0f);
    assert(params.max_output_bytes == 1073741824);

    struct llama_dart_diffusion_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    assert(llama_dart_diffusion_get_info(NULL, &info) ==
           LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_diffusion_get_info(NULL, NULL) ==
           LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT);

    const llama_token tokens[1] = {1};
    enum llama_dart_diffusion_status status = LLAMA_DART_DIFFUSION_STATUS_OK;
    assert(llama_dart_diffusion_init(NULL, tokens, 1, &params, &status) == NULL);
    assert(status == LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_diffusion_init(NULL, NULL, 0, NULL, NULL) == NULL);

    struct llama_dart_diffusion_progress progress;
    memset(&progress, 0, sizeof(progress));
    progress.struct_size = sizeof(progress);
    assert(llama_dart_diffusion_step(NULL, &progress) ==
           LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT);
    assert(llama_dart_diffusion_step(NULL, NULL) ==
           LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT);

    size_t count = 7;
    assert(llama_dart_diffusion_read_tokens(NULL, NULL, 0, &count) ==
           LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT);

    const int8_t flag = 1;
    assert(llama_dart_diffusion_set_cancel_flag(NULL, &flag) ==
           LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT);

    llama_dart_diffusion_cancel(NULL);
    llama_dart_diffusion_free(NULL);
    assert(strcmp(llama_dart_diffusion_last_error(NULL), "invalid diffusion handle") == 0);

    // A failure that is not a caught exception leaves no last error.
    assert(llama_dart_last_error() == NULL);
    return 0;
}
