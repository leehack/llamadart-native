#pragma once

#include "llama_dart_wrapper.h"

LLAMADART_API int32_t llama_dart_openvino_test_diagnose(
    const char * pci, const char * accel, bool (*has_loader)(), llama_dart_openvino_info * info);

LLAMADART_API void llama_dart_openvino_test_skip_origin_checks(uint32_t mask);
