#include "ggml-feats.h"
#include <sys/system_properties.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <sys/wait.h>
#include <unistd.h>

namespace {

struct scenario {
    const char *name;
    const char *soc;
    const char *override_value;
    bool hardware_sme;
    bool default_off;
    int expected_cap;
    int property_error = 0;
};

constexpr int automatic_cap = -1;
constexpr scenario cases[] = {
    {"tensor-g6", "Tensor G6", nullptr, true, true, 0},
    {"lowercase", "tensor g6", nullptr, true, true, 0},
    {"trim", " \t\rTensor G6 \n\v\f", nullptr, true, true, 0},
    {"google", "Google Tensor G6", nullptr, true, true, 0},
    {"google-lowercase", "google tensor g6", nullptr, true, true, 0},
    {"g5", "Tensor G5", nullptr, true, false, automatic_cap},
    {"g7", "Tensor G7", nullptr, true, false, automatic_cap},
    {"g60", "Tensor G60", nullptr, true, false, automatic_cap},
    {"g6-pro", "Tensor G6 Pro", nullptr, true, false, automatic_cap},
    {"g6-plus", "Tensor G6+", nullptr, true, false, automatic_cap},
    {"qualcomm", "SM8850", nullptr, true, false, automatic_cap},
    {"mediatek", "MT6993", nullptr, true, false, automatic_cap},
    {"empty", "", nullptr, true, false, automatic_cap},
    {"whitespace", "   ", nullptr, true, false, automatic_cap},
    {"absent", nullptr, nullptr, true, false, automatic_cap},
    {"property-error", nullptr, nullptr, true, false, automatic_cap, -1},
    {"override-one", "Tensor G6", "1", true, false, 1},
    {"override-two", "Tensor G6", "2", true, false, 2},
    {"override-off", "Tensor G6", "0", true, false, 0},
    {"override-invalid", "Tensor G6", "bogus", true, true, 0},
    {"no-sme", "Tensor G6", nullptr, false, false, 0},
};

const scenario *current = nullptr;

ggml_feats_arch64_runtime_t test_runtime_features() {
    ggml_feats_arch64_runtime_t features{};
    features.has_dotprod = true;
    features.has_i8mm = true;
    features.has_fp16 = true;
    features.has_svei8mm = true;
    features.has_sme = current->hardware_sme;
    features.has_sme2 = current->hardware_sme;
    features.sve_cnt = 16;
    return features;
}

}  // namespace

#define ggml_feats_get_arch64_runtime test_runtime_features
#include LLAMADART_KLEIDIAI_HOST_SOURCE
#undef ggml_feats_get_arch64_runtime

extern "C" int __system_property_get(const char *name, char *value) {
    if (std::strcmp(name, "ro.soc.model") != 0) {
        return 0;
    }
    if (current->soc == nullptr) {
        return current->property_error;
    }
    const size_t size = std::strlen(current->soc);
    std::memcpy(value, current->soc, size + 1);
    return static_cast<int>(size);
}

namespace {

void capture_log(enum ggml_log_level, const char *message, void *data) {
    *static_cast<std::string *>(data) += message;
}

int run_case(const scenario &test) {
    current = &test;
    if (unsetenv("GGML_TOTAL_THREADS") != 0 ||
        unsetenv("GGML_KLEIDIAI_CHUNK_MULTIPLIER") != 0 ||
        (test.override_value ? setenv("GGML_KLEIDIAI_SME", test.override_value, 1)
                             : unsetenv("GGML_KLEIDIAI_SME")) != 0) {
        std::perror("set test environment");
        return EXIT_FAILURE;
    }

    std::string logs;
    ggml_log_set(capture_log, &logs);
    const auto buffer_type = ggml_backend_cpu_kleidiai_buffer_type();
    ggml_log_set(nullptr, nullptr);

    const bool enabled = test.expected_cap != 0;
    auto features = CPU_FEATURE_DOTPROD | CPU_FEATURE_I8MM | CPU_FEATURE_FP16 | CPU_FEATURE_SVEI8MM;
    if (enabled) {
        features |= CPU_FEATURE_SME | CPU_FEATURE_SME2;
    }
    const bool cap_matches = test.expected_cap == automatic_cap ? ctx.sme_thread_cap > 0
                                                                 : ctx.sme_thread_cap == test.expected_cap;
    const auto default_log = logs.find(
        "kleidiai: SME disabled by default on Tensor G6 (llamadart Tensor G6 SME default off); "
        "set GGML_KLEIDIAI_SME=1 to override\n");
    const auto disabled_log = logs.find("kleidiai: SME disabled\n");
    const bool invalid_override = test.override_value && std::strcmp(test.override_value, "bogus") == 0;
    const auto invalid_log = logs.find("kleidiai: invalid GGML_KLEIDIAI_SME='bogus'");
    const auto debug_log = logs.find(" debug override)\n");
    if (!buffer_type || !cap_matches || ctx.features != features ||
        !ctx.kernels_q4 || !ctx.kernels_q8 ||
        (ctx.kernels_q4k != nullptr) != enabled || (ctx.kernels_f32 != nullptr) != enabled ||
        (default_log != std::string::npos) != test.default_off ||
        (disabled_log != std::string::npos) != !enabled ||
        (test.default_off && default_log >= disabled_log) ||
        (invalid_override && (invalid_log == std::string::npos || invalid_log >= default_log)) ||
        (debug_log != std::string::npos) != (enabled && test.override_value != nullptr)) {
        std::fprintf(stderr, "%s failed (SME cap=%d, features=%d, Q4=%d, Q8=%d, Q4_K=%d, F32=%d)\n%s",
                     test.name, ctx.sme_thread_cap, ctx.features, ctx.kernels_q4 != nullptr,
                     ctx.kernels_q8 != nullptr, ctx.kernels_q4k != nullptr, ctx.kernels_f32 != nullptr,
                     logs.c_str());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        for (const auto &test : cases) {
            if (std::strcmp(test.name, argv[2]) == 0) {
                return run_case(test);
            }
        }
    }
    if (argc != 1) {
        std::fprintf(stderr, "Usage: %s [--case <name>]\n", argv[0]);
        return EXIT_FAILURE;
    }

    int result = EXIT_SUCCESS;
    for (const auto &test : cases) {
        // KleidiAI initializes once per process.
        const pid_t child = fork();
        if (child < 0) {
            std::perror("fork");
            return EXIT_FAILURE;
        }
        if (child == 0) {
            _exit(run_case(test));
        }
        int status = 0;
        pid_t waited;
        do {
            waited = waitpid(child, &status, 0);
        } while (waited < 0 && errno == EINTR);
        if (waited < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != EXIT_SUCCESS) {
            std::fprintf(stderr, "Failed case: %s (wait status=%d)\n", test.name, status);
            result = EXIT_FAILURE;
        }
    }
    return result;
}
