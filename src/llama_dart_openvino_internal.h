#pragma once

#include "llama_dart_openvino_identity.h"

#include "ggml-backend-impl.h"

#include <cstddef>
#include <cstring>

namespace llamadart_openvino {

constexpr uint32_t shim_abi = 1;
constexpr const char * module_name = "libllamadart-openvino.so";

constexpr layout current_layout() {
    return {
        sizeof(ggml_tensor), sizeof(ggml_backend_i), sizeof(ggml_backend_device_i),
        sizeof(ggml_backend_buffer_i), sizeof(ggml_backend_buffer_type_i), GGML_MAX_NAME,
    };
}

template <size_t N>
void copy_text(char (&output)[N], const char * value) noexcept {
    const size_t size = std::strlen(value);
    const size_t copied = size < N ? size : N - 1;
    std::memcpy(output, value, copied);
    output[copied] = 0;
}

} // namespace llamadart_openvino

struct llama_dart_openvino_info;

extern "C" {
uint32_t llama_dart_openvino_shim_abi() noexcept;
const char * llama_dart_openvino_shim_identity() noexcept;
llamadart_openvino::layout llama_dart_openvino_shim_layout() noexcept;
const void * llama_dart_openvino_shim_runtime_anchor() noexcept;
const void * llama_dart_openvino_shim_ggml_anchor() noexcept;
int32_t llama_dart_openvino_shim_enumerate(const char * device, llama_dart_openvino_info * info) noexcept;
const char * llama_dart_openvino_shim_selected() noexcept;
}
