#include "llama_dart_wrapper.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>

#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)
#include "gguf.h"

#if defined(LLAMADART_TESTING)
#include "llama_dart_openvino_test_hooks.h"
#endif

#include <thread>
#include <dlfcn.h>
#include <link.h>
#endif

namespace {

namespace fs = std::filesystem;

int fail(const char * expression) {
    std::fprintf(stderr, "OpenVINO contract failed: %s\n", expression);
    return 1;
}

#define CHECK(condition) do { if (!(condition)) return fail(#condition); } while (false)

llama_dart_openvino_info info() {
    llama_dart_openvino_info value{};
    value.struct_size = sizeof(value);
    return value;
}

bool expect(int32_t actual, const llama_dart_openvino_info & value, int32_t status,
            std::string_view detail) {
    if (actual == status && value.status == status && detail == value.detail) {
        return true;
    }
    std::fprintf(stderr, "expected status %d (%.*s), got %d / %d (%s)\n",
                 status, static_cast<int>(detail.size()), detail.empty() ? "" : detail.data(), actual, value.status, value.detail);
    return false;
}

#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)
bool loaded_library(const char * name) {
    return dl_iterate_phdr([](dl_phdr_info * object, size_t, void * opaque) -> int {
        const char * base = std::strrchr(object->dlpi_name, '/');
        return std::strcmp(base ? base + 1 : object->dlpi_name, static_cast<const char *>(opaque)) == 0;
    }, const_cast<char *>(name)) != 0;
}

bool preload(const fs::path & library, int scope = RTLD_LOCAL) {
    if (dlopen(library.c_str(), RTLD_NOW | scope)) {
        return true;
    }
    std::fprintf(stderr, "test preload failed: %s\n", dlerror());
    return false;
}

bool openvino_registry_clean(size_t count) {
    if (ggml_backend_dev_count() != count) {
        return false;
    }
    for (size_t index = 0; index < count; ++index) {
        if (std::string_view(ggml_backend_dev_name(ggml_backend_dev_get(index))).rfind("OPENVINO", 0) == 0) {
            return false;
        }
    }
    return true;
}

bool openvino_in_sidecar(const fs::path & directory, const fs::path & core) {
    const auto canonical = fs::canonical(directory);
    const auto core_directory = fs::canonical(core);
    struct audit {
        const fs::path & directory;
        const fs::path & core;
        int runtime_count = 0;
        int base_count = 0;
        bool ok = true;
    } state{canonical, core_directory};
    dl_iterate_phdr([](dl_phdr_info * object, size_t, void * opaque) -> int {
        auto & state = *static_cast<audit *>(opaque);
        const fs::path path(object->dlpi_name);
        const auto name = path.filename().string();
        std::error_code error;
        if (name.rfind("libggml-base.so", 0) == 0) {
            ++state.base_count;
            state.ok &= fs::canonical(path.parent_path(), error) == state.core;
        }
        if (name == "libopenvino.so.2650") {
            ++state.runtime_count;
        }
        if (name.rfind("libopenvino", 0) == 0) {
            state.ok &= fs::canonical(path.parent_path(), error) == state.directory;
        }
        return 0;
    }, &state);
    return state.ok && state.base_count == 1 && state.runtime_count == 1;
}

bool make_model(const char * path) {
    constexpr int width = 128, hidden = 256, vocab = 256, layers = 2;
    gguf_context * file = gguf_init_empty();
    gguf_set_val_str(file, "general.architecture", "llama");
    gguf_set_val_str(file, "tokenizer.ggml.model", "no_vocab");
    gguf_set_val_u32(file, "llama.vocab_size", vocab);
    gguf_set_val_u32(file, "llama.context_length", 256);
    gguf_set_val_u32(file, "llama.embedding_length", width);
    gguf_set_val_u32(file, "llama.feed_forward_length", hidden);
    gguf_set_val_u32(file, "llama.block_count", layers);
    gguf_set_val_u32(file, "llama.attention.head_count", 4);
    gguf_set_val_f32(file, "llama.attention.layer_norm_rms_epsilon", 1e-5f);

    ggml_context * data = ggml_init({4 * 1024 * 1024, nullptr, false});
    uint32_t seed = 1;
    const auto add = [&](const std::string & name, int columns, int rows = 0) {
        auto * tensor = rows == 0 ? ggml_new_tensor_1d(data, GGML_TYPE_F32, columns)
                                  : ggml_new_tensor_2d(data, GGML_TYPE_F32, columns, rows);
        ggml_set_name(tensor, (name + ".weight").c_str());
        auto * weights = static_cast<float *>(tensor->data);
        for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
            seed = seed * 1664525u + 1013904223u;
            weights[i] = rows == 0 ? 1.0f : (static_cast<float>(seed >> 8) / 16777216.0f - 0.5f) * 0.1f;
        }
        gguf_add_tensor(file, tensor);
    };
    add("token_embd", width, vocab);
    add("output_norm", width);
    add("output", width, vocab);
    for (int layer = 0; layer < layers; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        for (const char * name : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
            add(prefix + name, width, width);
        }
        add(prefix + "attn_norm", width);
        add(prefix + "ffn_norm", width);
        add(prefix + "ffn_up", width, hidden);
        add(prefix + "ffn_gate", width, hidden);
        add(prefix + "ffn_down", hidden, width);
    }
    const bool written = gguf_write_to_file(file, path, false);
    gguf_free(file);
    ggml_free(data);
    return written;
}

int decode(const char * model_path, ggml_backend_dev_t device, int layers, bool exit_live = false) {
    std::string log;
    llama_log_set([](ggml_log_level, const char * text, void * data) {
        static_cast<std::string *>(data)->append(text);
    }, &log);
    struct restore_log {
        ~restore_log() { llama_log_set(nullptr, nullptr); }
    } guard;

    auto model_params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {device, nullptr};
    model_params.devices = device ? devices : nullptr;
    model_params.n_gpu_layers = layers;
    auto * model = llama_model_load_from_file(model_path, model_params);
    if (!model) {
        std::fputs(log.c_str(), stderr);
        return fail("model load");
    }
    const bool saw_openvino = log.find("OPENVINO") != std::string::npos;
    const bool placed = log.find("OPENVINO0 model buffer") != std::string::npos;
    auto context_params = llama_context_default_params();
    context_params.n_ctx = 128;
    context_params.n_batch = context_params.n_ubatch = 32;
    context_params.n_threads = context_params.n_threads_batch = 2;
    auto * context = llama_init_from_model(model, context_params);
    bool decoded = false;
    if (context) {
        std::thread worker([&] {
            llama_token tokens[] = {3, 4, 5};
            decoded = llama_decode(context, llama_batch_get_one(tokens, 3)) == 0 &&
                      llama_get_logits_ith(context, -1) != nullptr;
        });
        worker.join();
    }
    if (decoded && saw_openvino == (device != nullptr) && (!device || placed)) {
        if (exit_live) {
            llama_log_set(nullptr, nullptr);
            std::exit(0);
        }
        llama_free(context);
        llama_model_free(model);
        return 0;
    }
    std::fputs(log.c_str(), stderr);
    llama_free(context);
    llama_model_free(model);
    return fail("OpenVINO placement and decode");
}

#endif

} // namespace

int main(int argc, char ** argv) {
    CHECK(argc >= 3);
    const std::string_view scenario(argv[1]);
    const std::string directory = fs::absolute(argv[2]).string();
    llama_dart_openvino_request request{sizeof(request), LLAMA_DART_OPENVINO_DEVICE_CPU,
                                       directory.c_str(), nullptr, 0};
    auto result = info();
    ggml_backend_dev_t device = nullptr;
    CHECK(llama_dart_openvino_api_version() == LLAMA_DART_OPENVINO_API_VERSION);

#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)
    if (scenario == "make-model") {
        CHECK(make_model(directory.c_str()));
        return 0;
    }
    const char * marker = std::getenv("LLAMADART_CANARY_MARKER");
    const auto marker_exists = [&] { return marker && fs::exists(marker); };
    const auto probe = [&] { return llama_dart_openvino_probe(&request, &result); };
    const auto open = [&] { return llama_dart_openvino_open(&request, &result, &device); };
    const auto refusal = [&](int32_t status, std::string_view detail) {
        const size_t count = ggml_backend_dev_count();
        const bool probe_refused = expect(probe(), result, status, detail);
        const bool open_refused = expect(open(), result, status, detail);
        return probe_refused && open_refused && !device && openvino_registry_clean(count);
    };

    if (scenario == "refusal") {
        CHECK(argc == 5);
        CHECK(refusal(std::stoi(argv[3]), argv[4]));
        CHECK(!loaded_library("libllamadart-openvino.so"));
        CHECK(!marker_exists());
        return 0;
    }
    if (scenario == "mismatch") {
        CHECK(argc == 4);
        CHECK(refusal(LLAMA_DART_OPENVINO_VERSION_MISMATCH, std::string("build identity: ") + argv[3]));
        CHECK(!marker_exists());
        return 0;
    }
    if (scenario == "load-failed") {
        CHECK(probe() == LLAMA_DART_OPENVINO_SIDECAR_LOAD_FAILED);
        CHECK(open() == LLAMA_DART_OPENVINO_SIDECAR_LOAD_FAILED && !device);
        CHECK(!loaded_library("libllamadart-openvino.so"));
        return 0;
    }

    if (scenario == "foreign-runtime" || scenario == "foreign-runtime-after-load" ||
        scenario == "foreign-runtime-unchecked" || scenario == "foreign-tbb" || scenario == "foreign-opencl") {
        CHECK(argc == 4);
        const fs::path foreign = argv[3];
        const char * soname = scenario == "foreign-opencl" ? "libOpenCL.so.1" : "libtbb.so.12";
        CHECK(preload(foreign / soname));
        if (scenario != "foreign-opencl" && scenario != "foreign-tbb") {
            soname = "libopenvino.so.2650";
            CHECK(preload(foreign / soname));
        }
        const bool after_load = scenario == "foreign-runtime-after-load";
        const bool unchecked = scenario == "foreign-runtime-unchecked";
#if defined(LLAMADART_TESTING)
        llama_dart_openvino_test_skip_origin_checks(unchecked ? 3 : after_load ? 1 : 0);
#endif
        CHECK(refusal(LLAMA_DART_OPENVINO_FOREIGN_RUNTIME, std::string("runtime origin: ") + soname));
        CHECK(loaded_library("libllamadart-openvino.so") == (after_load || unchecked));
        CHECK(marker_exists() == unchecked);
        return 0;
    }

    if (scenario == "foreign-runtime-global-symbol" || scenario == "foreign-binding-after-load") {
        CHECK(argc == 4);
        CHECK(preload(argv[3], RTLD_GLOBAL));
        const bool after_load = scenario == "foreign-binding-after-load";
#if defined(LLAMADART_TESTING)
        llama_dart_openvino_test_skip_origin_checks(after_load ? 1 : 0);
#endif
        const char * detail = after_load ? "runtime binding: libopenvino.so.2650" : "global runtime symbol: get_openvino_version";
        CHECK(refusal(LLAMA_DART_OPENVINO_FOREIGN_RUNTIME, detail));
        CHECK(loaded_library("libllamadart-openvino.so") == after_load);
        CHECK(!marker_exists());
        return 0;
    }

    if (scenario == "load-all") {
        ggml_backend_load_all_from_path(directory.c_str());
        CHECK(openvino_registry_clean(ggml_backend_dev_count()));
        CHECK(!loaded_library("libllamadart-openvino.so"));
        if (argc == 4) {
            ggml_backend_load_all_from_path(argv[3]);
            CHECK(openvino_registry_clean(ggml_backend_dev_count()));
            CHECK(!loaded_library("libllamadart-openvino.so"));
        }
        return 0;
    }

    CHECK(argc == 5);
    const char * core = argv[3];
    const char * model = argv[4];
    llama_backend_init();
    ggml_backend_load_all_from_path(core);
    const size_t count = ggml_backend_dev_count();
    CHECK(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));

    if (scenario == "pair-npu" || scenario == "npu-absent") {
        request.device = LLAMA_DART_OPENVINO_DEVICE_NPU;
        CHECK(refusal(LLAMA_DART_OPENVINO_NO_DEVICE, "NPU"));
        CHECK(!marker_exists());
        return scenario == "npu-absent" ? decode(model, nullptr, 0) : 0;
    }
    if (scenario == "own-runtime-preloaded") {
        CHECK(preload(fs::path(directory) / "libtbb.so.12"));
        CHECK(preload(fs::path(directory) / "libopenvino.so.2650"));
    }
    CHECK(expect(probe(), result, LLAMA_DART_OPENVINO_OK, ""));
    CHECK(expect(open(), result, LLAMA_DART_OPENVINO_OK, ""));
    CHECK(device && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU);
    CHECK(openvino_registry_clean(count));
    CHECK(openvino_in_sidecar(directory, core));
    CHECK(!marker_exists());

    if (scenario == "settings-accepted") {
        return 0;
    }
    if (scenario == "device-conflict" || scenario == "reopen") {
        const auto first = device;
        CHECK(open() == LLAMA_DART_OPENVINO_OK && device == first);
        request.device = LLAMA_DART_OPENVINO_DEVICE_NPU;
        CHECK(expect(open(), result, LLAMA_DART_OPENVINO_DEVICE_CONFLICT, "OpenVINO device already selected"));
        CHECK(!device);
        return 0;
    }
    CHECK(decode(model, device, 99, scenario == "process-exit") == 0);
    CHECK(!marker_exists());
    if (scenario == "default-not-contaminated") {
        CHECK(decode(model, nullptr, 99) == 0);
        CHECK(openvino_registry_clean(count));
    }
    return 0;
#else
    if (scenario == "unsupported") {
        const auto marker = fs::path(directory).parent_path() / "openvino-windows-load-marker";
        fs::remove(marker);
#if defined(_WIN32)
        CHECK(fs::is_regular_file(fs::path(directory) / "llamadart-openvino.dll"));
        CHECK(_putenv_s("LLAMADART_CANARY_MARKER", marker.string().c_str()) == 0);
#endif
        CHECK(expect(llama_dart_openvino_probe(&request, &result), result,
                     LLAMA_DART_OPENVINO_UNSUPPORTED_PLATFORM, "OpenVINO sidecar requires Linux x64"));
        CHECK(expect(llama_dart_openvino_open(&request, &result, &device), result,
                     LLAMA_DART_OPENVINO_UNSUPPORTED_PLATFORM, "OpenVINO sidecar requires Linux x64"));
        CHECK(!device);
        CHECK(!fs::exists(marker));
        return 0;
    }
#endif
    return fail("unknown scenario");
}
