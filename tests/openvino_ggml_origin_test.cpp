#include "llama_dart_wrapper.h"

#include <cstdio>
#include <cstring>
#include <dlfcn.h>

int main(int argc, char ** argv) {
    if (argc != 4) {
        return 1;
    }
    void * core = dlopen(argv[1], RTLD_LOCAL | RTLD_NOW);
    if (!core || !dlopen(argv[2], RTLD_GLOBAL | RTLD_NOW)) {
        std::fprintf(stderr, "could not load test fixture: %s\n", dlerror());
        return 1;
    }
    const auto probe = reinterpret_cast<decltype(&llama_dart_openvino_probe)>(
        dlsym(core, "llama_dart_openvino_probe"));
    llama_dart_openvino_request request{sizeof(request), LLAMA_DART_OPENVINO_DEVICE_CPU, argv[3], nullptr, 0};
    llama_dart_openvino_info info{};
    info.struct_size = sizeof(info);
    if (!probe || probe(&request, &info) != LLAMA_DART_OPENVINO_FOREIGN_RUNTIME ||
        std::strcmp(info.detail, "ggml-base instance") != 0) {
        std::fprintf(stderr, "expected ggml-base instance refusal, got %d (%s)\n", info.status, info.detail);
        return 1;
    }
    return 0;
}
