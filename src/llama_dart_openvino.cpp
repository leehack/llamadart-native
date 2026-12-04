#include "llama_dart_wrapper.h"

#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)
#include "llama_dart_openvino_internal.h"
#include "llama_dart_openvino_plugins.h"

#include <array>
#include <climits>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>

#include <dlfcn.h>
#include <link.h>
#include <unistd.h>

#if defined(LLAMADART_TESTING)
#include "llama_dart_openvino_test_hooks.h"

#include <atomic>
#endif
#endif

namespace {

int32_t result(llama_dart_openvino_info & info, llama_dart_openvino_status status,
               const char * detail) noexcept {
    info.status = status;
    if (detail) {
        size_t i = 0;
        for (; i < sizeof(info.detail) - 1 && detail[i]; ++i) {
            info.detail[i] = detail[i];
        }
        info.detail[i] = 0;
    }
    return status;
}

#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)
namespace fs = std::filesystem;
using namespace llamadart_openvino;

constexpr const char * device_setting = "GGML_OPENVINO_DEVICE";
constexpr const char * cache_setting = "GGML_OPENVINO_CACHE_DIR";
constexpr const char * runtime_name = "libopenvino.so.2650";
constexpr const char * runtime_sonames[] = {runtime_name, "libtbb.so.12", "libOpenCL.so.1"};
constexpr const char * shared_files[] = {
    module_name, runtime_sonames[0], runtime_sonames[1], runtime_sonames[2], "plugins.xml",
};

#if defined(LLAMADART_TESTING)
std::atomic<uint32_t> skip_origin_checks{0};
#endif

struct option {
    const char * name;
    std::array<std::string_view, 3> values;
};

constexpr option settings[] = {
    {"GGML_OPENVINO_STATEFUL_EXECUTION", {"0"}},
    {"GGML_OPENVINO_PROFILING", {"0", "1", "2"}},
    {"GGML_OPENVINO_LOG_UNSUPPORTED_OPS", {"0", "1"}},
    {"GGML_OPENVINO_LOG_SUPPORTS_OP", {"0", "1", "2"}},
    {"GGML_OPENVINO_NPU_COMPILER_TYPE", {"DRIVER", "PLUGIN", "PREFER_PLUGIN"}},
};

std::string invalid_setting(const char * device, const char * cache) {
    constexpr std::string_view prefix = "GGML_OPENVINO_";
    for (auto env = environ; env && *env; ++env) {
        const std::string_view entry(*env);
        const auto equals = entry.find('=');
        const auto name = entry.substr(0, equals);
        if (name.substr(0, prefix.size()) != prefix || equals == entry.size() - 1) {
            continue;
        }
        const auto value = equals == entry.npos ? std::string_view{} : entry.substr(equals + 1);
        if (name == device_setting && value == device) {
            continue;
        }
        if (name == cache_setting && cache && value == cache) {
            continue;
        }
        bool allowed = false;
        for (const auto & setting : settings) {
            if (name != setting.name) {
                continue;
            }
            for (const auto allowed_value : setting.values) {
                allowed |= !allowed_value.empty() && value == allowed_value;
            }
            break;
        }
        if (!allowed) {
            return std::string(name);
        }
    }
    return {};
}

bool set_if_empty(const char * name, const char * value) {
    const char * current = std::getenv(name);
    return !value || (current && *current) || setenv(name, value, 1) == 0;
}

int32_t diagnose_npu(const fs::path & pci, const fs::path & accel, bool (*has_level_zero)(),
                     llama_dart_openvino_info & info) {
    std::error_code error;
    bool found_node = false;
    for (fs::directory_iterator it(accel, error), end; !error && it != end; it.increment(error)) {
        const auto name = it->path().filename().string();
        if (name.compare(0, 5, "accel") != 0) {
            continue;
        }
        found_node = true;
        if (access(it->path().c_str(), R_OK | W_OK) == 0) {
            const char * missing = has_level_zero() ? "Intel NPU user-mode driver or firmware" : "libze_loader.so.1";
            return result(info, LLAMA_DART_OPENVINO_MISSING_DRIVER, missing);
        }
    }
    if (found_node) {
        return result(info, LLAMA_DART_OPENVINO_DEVICE_ACCESS_DENIED, "/dev/accel access");
    }
    for (fs::directory_iterator it(pci, error), end; !error && it != end; it.increment(error)) {
        std::ifstream vendor(it->path() / "vendor");
        std::ifstream device_class(it->path() / "class");
        unsigned vendor_id = 0, class_id = 0;
        if (vendor >> std::hex >> vendor_id && device_class >> std::hex >> class_id &&
            vendor_id == 0x8086 && (class_id & 0xffff00) == 0x120000) {
            return result(info, LLAMA_DART_OPENVINO_MISSING_DRIVER, "Intel ivpu kernel driver");
        }
    }
    return result(info, LLAMA_DART_OPENVINO_NO_DEVICE, "NPU");
}

bool has_level_zero() {
    void * library = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        return false;
    }
    dlclose(library);
    return true;
}

struct selection {
    std::mutex mutex;
    int32_t device = 0;
    ggml_backend_dev_t handle = nullptr;
    llama_dart_openvino_info info{};
};

selection & process_selection() {
    static selection state;
    return state;
}

template <typename Fn>
Fn symbol(void * module, const char * name) {
    return reinterpret_cast<Fn>(dlsym(module, name));
}

const char * load_error() {
    const char * error = dlerror();
    if (!error) {
        return "dlopen failed";
    }
    // The loader may name a file from outside the supplied sidecar.
    const char * separator = std::strstr(error, ": ");
    if (!separator || std::strchr(separator + 2, '/')) {
        return "dlopen failed";
    }
    return separator + 2;
}

bool regular_file(const fs::path & path) {
    std::error_code error;
    return fs::is_regular_file(fs::symlink_status(path, error));
}

std::string layout_problem(const fs::path & directory) {
    std::ifstream input(directory / "plugins.xml", std::ios::binary);
    constexpr std::string_view expected = llama_dart_openvino_plugins_xml;
    std::array<char, expected.size()> bytes{};
    if (!input.read(bytes.data(), bytes.size()) ||
        std::string_view(bytes.data(), bytes.size()) != expected ||
        input.peek() != std::char_traits<char>::eof() || input.bad()) {
        return "plugin list: plugins.xml";
    }
    for (const auto & entry : fs::directory_iterator(directory)) {
        const auto name = entry.path().filename().string();
        if (name.compare(0, 9, "openvino-") == 0) {
            return "plugin directory: " + name;
        }
        if (name.compare(0, 11, "libopenvino") == 0 && fs::is_symlink(entry.symlink_status())) {
            return "plugin file: " + name;
        }
    }
    return {};
}

const char * basename_of(const char * path) {
    const char * slash = std::strrchr(path, '/');
    return slash ? slash + 1 : path;
}

// OpenVINO resolves its plugin directory from the loader's recorded runtime name.
bool directory_matches(const char * path, const std::string & directory) {
    const char * slash = std::strrchr(path, '/');
    if (!slash || slash - path >= PATH_MAX) {
        return false;
    }
    char parent[PATH_MAX];
    const size_t length = slash == path ? 1 : static_cast<size_t>(slash - path);
    std::memcpy(parent, path, length);
    parent[length] = '\0';
    char resolved[PATH_MAX];
    return realpath(parent, resolved) && directory == resolved;
}

bool handle_matches(void * handle, const char * name, const std::string & directory) {
    link_map * map = nullptr;
    return dlinfo(handle, RTLD_DI_LINKMAP, &map) == 0 && map && map->l_name &&
           std::strcmp(basename_of(map->l_name), name) == 0 && directory_matches(map->l_name, directory);
}

bool address_matches(const void * address, const char * name, const std::string & directory) {
    Dl_info location{};
    return address && dladdr(address, &location) && location.dli_fname &&
           (!name || std::strcmp(basename_of(location.dli_fname), name) == 0) &&
           directory_matches(location.dli_fname, directory);
}

std::string runtime_problem(const std::string & directory, bool loaded) {
    // RTLD_NOLOAD uses the same SONAME match as DT_NEEDED without mapping a new object.
    for (const char * soname : runtime_sonames) {
        void * handle = dlopen(soname, RTLD_NOLOAD | RTLD_LAZY);
        if (handle) {
            const bool matches = handle_matches(handle, soname, directory);
            dlclose(handle);
            if (matches) {
                continue;
            }
        } else if (!loaded) {
            continue;
        }
        return std::string("runtime origin: ") + soname;
    }

    struct mapped_runtime {
        const std::string & directory;
        char foreign[256]{};
    } mapped{directory};
    dl_iterate_phdr([](dl_phdr_info * info, size_t, void * data) {
        auto & state = *static_cast<mapped_runtime *>(data);
        if (!info->dlpi_name) {
            return 0;
        }
        const char * name = basename_of(info->dlpi_name);
        if (std::strncmp(name, "libopenvino", 11) == 0 &&
            (!directory_matches(info->dlpi_name, state.directory) ||
             (std::strncmp(name, "libopenvino.so", 14) == 0 && std::strcmp(name, runtime_name) != 0))) {
            copy_text(state.foreign, name);
            return 1;
        }
        return 0;
    }, &mapped);
    if (*mapped.foreign) {
        return std::string("foreign runtime object: ") + mapped.foreign;
    }
    if (!loaded) {
        for (const char * name : {"get_openvino_version", "TBB_runtime_version", "TBB_runtime_interface_version"}) {
            const void * address = dlsym(RTLD_DEFAULT, name);
            if (address && !address_matches(address, nullptr, directory)) {
                return std::string("global runtime symbol: ") + name;
            }
        }
    }
    return {};
}

int32_t run(const llama_dart_openvino_request & request, llama_dart_openvino_info & info,
            ggml_backend_dev_t * out_device) {
    const fs::path directory(request.sidecar_dir ? request.sidecar_dir : "");
    if (!directory.is_absolute() || request.flags != 0 ||
        (request.cache_dir && (!fs::path(request.cache_dir).is_absolute() ||
                              !fs::is_directory(request.cache_dir)))) {
        return result(info, LLAMA_DART_OPENVINO_INVALID_ARGUMENT, "sidecar_dir, cache_dir or flags");
    }
    const bool npu = request.device == LLAMA_DART_OPENVINO_DEVICE_NPU;
    if (!npu && request.device != LLAMA_DART_OPENVINO_DEVICE_CPU) {
        return result(info, LLAMA_DART_OPENVINO_UNSUPPORTED_DEVICE, "expected NPU or CPU");
    }

    auto & state = process_selection();
    const std::lock_guard<std::mutex> lock(state.mutex);
    if (state.handle) {
        if (state.device != request.device) {
            return result(info, LLAMA_DART_OPENVINO_DEVICE_CONFLICT, "OpenVINO device already selected");
        }
        const auto size = info.struct_size;
        info = state.info;
        info.struct_size = size;
        if (out_device) {
            *out_device = state.handle;
        }
        return info.status;
    }

    const char * device = npu ? "NPU" : "CPU";
    const auto invalid = invalid_setting(device, request.cache_dir);
    if (!invalid.empty()) {
        return result(info, LLAMA_DART_OPENVINO_INVALID_SETTING, invalid.c_str());
    }
    for (const char * file : shared_files) {
        if (!regular_file(directory / file)) {
            return result(info, LLAMA_DART_OPENVINO_SIDECAR_MISSING, file);
        }
    }
    if (npu) {
        for (const char * file : {"libopenvino_intel_npu_plugin.so",
                                 "libopenvino_intel_npu_compiler_loader.so",
                                 "libopenvino_intel_npu_vm_runtime.so"}) {
            if (!regular_file(directory / file)) {
                return result(info, LLAMA_DART_OPENVINO_SIDECAR_MISSING, file);
            }
        }
    }

    const auto layout_error = layout_problem(directory);
    if (!layout_error.empty()) {
        return result(info, LLAMA_DART_OPENVINO_FOREIGN_RUNTIME, layout_error.c_str());
    }
    const auto sidecar = fs::canonical(directory).string();
    uint32_t skip = 0;
#if defined(LLAMADART_TESTING)
    skip = skip_origin_checks.load(std::memory_order_relaxed);
#endif
    if (!(skip & 1)) {
        const auto problem = runtime_problem(sidecar, false);
        if (!problem.empty()) {
            return result(info, LLAMA_DART_OPENVINO_FOREIGN_RUNTIME, problem.c_str());
        }
    }

    // The runtime and the private ggml device can outlive the caller.
    // RTLD_NODELETE retains their state without accumulating dlopen references.
    void * module = dlopen((fs::path(sidecar) / module_name).c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!module) {
        return result(info, LLAMA_DART_OPENVINO_SIDECAR_LOAD_FAILED, load_error());
    }
    struct module_ref {
        void * handle;
        ~module_ref() { dlclose(handle); }
    } reference{module};

    const auto abi = symbol<decltype(&llama_dart_openvino_shim_abi)>(module, "llama_dart_openvino_shim_abi");
    const auto identity = symbol<decltype(&llama_dart_openvino_shim_identity)>(module, "llama_dart_openvino_shim_identity");
    const auto get_layout = symbol<decltype(&llama_dart_openvino_shim_layout)>(module, "llama_dart_openvino_shim_layout");
    const auto enumerate = symbol<decltype(&llama_dart_openvino_shim_enumerate)>(
        module, "llama_dart_openvino_shim_enumerate");
    const auto selected = symbol<decltype(&llama_dart_openvino_shim_selected)>(module, "llama_dart_openvino_shim_selected");
    const auto init = symbol<ggml_backend_reg_t (*)()>(module, "ggml_backend_init");
    const auto runtime_anchor = symbol<decltype(&llama_dart_openvino_shim_runtime_anchor)>(
        module, "llama_dart_openvino_shim_runtime_anchor");
    const auto ggml_anchor = symbol<decltype(&llama_dart_openvino_shim_ggml_anchor)>(
        module, "llama_dart_openvino_shim_ggml_anchor");
    if (!abi || !identity || !get_layout || !enumerate || !selected || !init ||
        !runtime_anchor || !ggml_anchor || abi() != shim_abi) {
        return result(info, LLAMA_DART_OPENVINO_VERSION_MISMATCH, "shim ABI");
    }
    if (!(skip & 2)) {
        if (!handle_matches(module, module_name, sidecar)) {
            return result(info, LLAMA_DART_OPENVINO_FOREIGN_RUNTIME, "module origin");
        }
        const auto problem = runtime_problem(sidecar, true);
        if (!problem.empty()) {
            return result(info, LLAMA_DART_OPENVINO_FOREIGN_RUNTIME, problem.c_str());
        }
        if (!address_matches(runtime_anchor(), runtime_name, sidecar)) {
            return result(info, LLAMA_DART_OPENVINO_FOREIGN_RUNTIME, "runtime binding: libopenvino.so.2650");
        }
        if (ggml_anchor() != reinterpret_cast<const void *>(&ggml_time_us)) {
            return result(info, LLAMA_DART_OPENVINO_FOREIGN_RUNTIME, "ggml-base instance");
        }
    }
    const auto field = identity_mismatch(llama_dart_build_identity(), identity());
    if (!field.empty()) {
        const auto detail = "build identity: " + std::string(field);
        return result(info, LLAMA_DART_OPENVINO_VERSION_MISMATCH, detail.c_str());
    }
    if (!layout_matches(current_layout(), get_layout())) {
        return result(info, LLAMA_DART_OPENVINO_VERSION_MISMATCH, "ggml layout");
    }

    const auto enumeration = enumerate(device, &info);
    const auto probe_problem = runtime_problem(sidecar, true);
    if (!probe_problem.empty()) {
        return result(info, LLAMA_DART_OPENVINO_FOREIGN_RUNTIME, probe_problem.c_str());
    }
    switch (enumeration) {
        case LLAMA_DART_OPENVINO_OK:
            break;
        case LLAMA_DART_OPENVINO_VERSION_MISMATCH:
            return result(info, LLAMA_DART_OPENVINO_VERSION_MISMATCH, "OpenVINO runtime");
        case LLAMA_DART_OPENVINO_NO_DEVICE:
            return npu ? diagnose_npu("/sys/bus/pci/devices", "/dev/accel", has_level_zero, info)
                       : result(info, LLAMA_DART_OPENVINO_NO_DEVICE, "CPU");
        default:
            return result(info, LLAMA_DART_OPENVINO_PROBE_FAILED, "OpenVINO enumeration");
    }
    if (!out_device) {
        return result(info, LLAMA_DART_OPENVINO_OK, nullptr);
    }

    if (!set_if_empty(device_setting, device) || !set_if_empty(cache_setting, request.cache_dir)) {
        return result(info, LLAMA_DART_OPENVINO_PROBE_FAILED, "could not set OpenVINO environment");
    }
    const auto reg = init();
    if (!reg || reg->api_version != GGML_BACKEND_API_VERSION) {
        return result(info, LLAMA_DART_OPENVINO_VERSION_MISMATCH, "ggml backend API");
    }
    const auto open_problem = runtime_problem(sidecar, true);
    if (!open_problem.empty()) {
        return result(info, LLAMA_DART_OPENVINO_FOREIGN_RUNTIME, open_problem.c_str());
    }
    const auto selected_device = selected();
    if (!selected_device || std::strcmp(selected_device, device) != 0) {
        return result(info, LLAMA_DART_OPENVINO_PROBE_FAILED, "OpenVINO device selection");
    }
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
        const auto candidate = ggml_backend_reg_dev_get(reg, i);
        if (candidate && ggml_backend_dev_type(candidate) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            state.device = request.device;
            state.info = info;
            state.handle = candidate;
            *out_device = candidate;
            return result(info, LLAMA_DART_OPENVINO_OK, nullptr);
        }
    }
    return result(info, LLAMA_DART_OPENVINO_PROBE_FAILED, "OpenVINO device handle");
}
#endif

int32_t dispatch(const llama_dart_openvino_request * request, llama_dart_openvino_info * info,
                 bool opening, ggml_backend_dev_t * out_device) noexcept {
    if (out_device) {
        *out_device = nullptr;
    }
    if (!info || info->struct_size < sizeof(*info)) {
        return LLAMA_DART_OPENVINO_INVALID_ARGUMENT;
    }
    const auto size = info->struct_size;
    *info = {};
    info->struct_size = size;
    if (!request || request->struct_size < sizeof(*request) || (opening && !out_device)) {
        return result(*info, LLAMA_DART_OPENVINO_INVALID_ARGUMENT, "request, info or out_device");
    }
#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)
    try {
        return run(*request, *info, out_device);
    } catch (...) {
        return result(*info, LLAMA_DART_OPENVINO_PROBE_FAILED, "OpenVINO sidecar operation");
    }
#else
    return result(*info, LLAMA_DART_OPENVINO_UNSUPPORTED_PLATFORM, "OpenVINO sidecar requires Linux x64");
#endif
}

} // namespace

uint32_t llama_dart_openvino_api_version() {
    return LLAMA_DART_OPENVINO_API_VERSION;
}

int32_t llama_dart_openvino_probe(const llama_dart_openvino_request * request, llama_dart_openvino_info * info) {
    return dispatch(request, info, false, nullptr);
}

int32_t llama_dart_openvino_open(const llama_dart_openvino_request * request, llama_dart_openvino_info * info,
                                ggml_backend_dev_t * out_device) {
    return dispatch(request, info, true, out_device);
}

#if defined(LLAMADART_TESTING) && defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)
void llama_dart_openvino_test_skip_origin_checks(uint32_t mask) {
    skip_origin_checks.store(mask, std::memory_order_relaxed);
}

int32_t llama_dart_openvino_test_diagnose(const char * pci, const char * accel, bool (*has_loader)(),
                                         llama_dart_openvino_info * info) {
    return diagnose_npu(pci, accel, has_loader, *info);
}
#endif
