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
