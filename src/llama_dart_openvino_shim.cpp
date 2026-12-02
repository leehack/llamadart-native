#include "llama_dart_openvino_internal.h"
#include "llama_dart_wrapper.h"
#include "llama_dart_build_identity.h"

#include "ggml-openvino-extra.h"

#include <openvino/core/version.hpp>

#include <algorithm>

using namespace llamadart_openvino;

extern "C" LLAMADART_API uint32_t llama_dart_openvino_shim_abi() noexcept {
    return shim_abi;
}

extern "C" LLAMADART_API const char * llama_dart_openvino_shim_identity() noexcept {
    return LLAMA_DART_BUILD_IDENTITY;
}

extern "C" LLAMADART_API layout llama_dart_openvino_shim_layout() noexcept {
    return current_layout();
}

extern "C" LLAMADART_API const void * llama_dart_openvino_shim_runtime_anchor() noexcept {
    return reinterpret_cast<const void *>(&ov::get_openvino_version);
}

extern "C" LLAMADART_API const void * llama_dart_openvino_shim_ggml_anchor() noexcept {
    return reinterpret_cast<const void *>(&ggml_time_us);
}

extern "C" LLAMADART_API int32_t llama_dart_openvino_shim_enumerate(
    const char * device, llama_dart_openvino_info * info) noexcept {
    try {
        const auto version = ov::get_openvino_version();
        copy_text(info->openvino_version, version.buildNumber);
        if (std::strcmp(version.buildNumber, LLAMADART_OPENVINO_RUNTIME_BUILD) != 0) {
            return LLAMA_DART_OPENVINO_VERSION_MISMATCH;
        }
        auto & core = ov_singleton_core();
        const auto devices = core.get_available_devices();
        if (std::find(devices.begin(), devices.end(), device) == devices.end()) {
            return LLAMA_DART_OPENVINO_NO_DEVICE;
        }
        copy_text(info->device_description, ggml_openvino_get_device_description(device).c_str());
        if (std::strcmp(device, "NPU") == 0) {
            try {
                info->npu_driver_version = core.get_property(device, "NPU_DRIVER_VERSION").as<uint32_t>();
            } catch (...) {
                // Driver reporting can be unavailable even on an enumerated NPU.
            }
        }
        return LLAMA_DART_OPENVINO_OK;
    } catch (...) {
        return LLAMA_DART_OPENVINO_PROBE_FAILED;
    }
}

extern "C" LLAMADART_API const char * llama_dart_openvino_shim_selected() noexcept {
    try {
        return ggml_openvino_get_device_name().c_str();
    } catch (...) {
        return nullptr;
    }
}
