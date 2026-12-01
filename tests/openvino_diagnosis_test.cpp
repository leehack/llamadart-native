#include "llama_dart_openvino_test_hooks.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

bool has_loader() {
    return true;
}

bool missing_loader() {
    return false;
}

int main() {
    char temporary[] = "/tmp/llamadart-openvino-diagnosis-XXXXXX";
    if (!mkdtemp(temporary)) {
        return 1;
    }
    const fs::path root(temporary), pci = root / "pci", accel = root / "accel";
    fs::create_directories(pci / "device");
    fs::create_directories(accel);
    std::ofstream(pci / "device/vendor") << "0x8086\n";
    std::ofstream(pci / "device/class") << "0x030000\n";

    bool ok = true;
    const auto expect = [&](int32_t status, const char * reason, bool (*loader)()) {
        llama_dart_openvino_info info{};
        const auto result = llama_dart_openvino_test_diagnose(pci.c_str(), accel.c_str(), loader, &info);
        if (result != status || info.status != status || std::strcmp(info.detail, reason) != 0) {
            std::fprintf(stderr, "expected %d (%s), got %d (%s)\n", status, reason, result, info.detail);
            ok = false;
        }
    };
    expect(LLAMA_DART_OPENVINO_NO_DEVICE, "NPU", has_loader);
    std::ofstream(pci / "device/class") << "0x120001\n";
    expect(LLAMA_DART_OPENVINO_MISSING_DRIVER, "Intel ivpu kernel driver", has_loader);

    const auto node = accel / "accel0";
    std::ofstream(node) << "test\n";
    chmod(node.c_str(), 0);
    if (geteuid() != 0) {
        expect(LLAMA_DART_OPENVINO_DEVICE_ACCESS_DENIED, "/dev/accel access", has_loader);
    }
    chmod(node.c_str(), S_IRUSR | S_IWUSR);
    expect(LLAMA_DART_OPENVINO_MISSING_DRIVER, "libze_loader.so.1", missing_loader);
    expect(LLAMA_DART_OPENVINO_MISSING_DRIVER, "Intel NPU user-mode driver or firmware", has_loader);
    fs::remove_all(root);
    return ok ? 0 : 1;
}
