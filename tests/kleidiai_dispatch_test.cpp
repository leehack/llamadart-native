// Execute against the real compiled CPU backend, never a copied selector.
// Synthetic capability masks only inspect tables; they must not run kernels.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu/traits.h"
#include "ggml-cpu.h"
#include "ggml-feats.h"
#include "kernels.h"
#include "kleidiai.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

// Older upstream headers lack SVE I8MM; masks beyond their enum range are invalid.
template <typename Feature, typename = void>
struct has_sve_i8mm_feature : std::false_type {};
template <typename Feature>
struct has_sve_i8mm_feature<Feature, std::void_t<decltype(Feature::CPU_FEATURE_SVEI8MM)>> : std::true_type {};
constexpr bool kHasSveI8mm = has_sve_i8mm_feature<cpu_feature>::value;
constexpr int kSveI8mmSve = 69; // SVE + SVE I8MM + DOTPROD
constexpr int kFeatureMasks = kHasSveI8mm ? 128 : 64;

template <typename Feature, typename Runtime>
static Feature sve_i8mm_feature(const Runtime & runtime) {
    if constexpr (has_sve_i8mm_feature<Feature>::value) {
        if (runtime.has_svei8mm) return Feature::CPU_FEATURE_SVEI8MM;
    }
    return Feature::CPU_FEATURE_NONE;
}

static void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

static int expected_mask(int mask, ggml_type type) {
    if (type == GGML_TYPE_Q4_0) {
        if ((mask & 48) == 48) return 48; // SME2 + FP16
#ifndef __APPLE__
        if (kHasSveI8mm && (mask & kSveI8mmSve) == kSveI8mmSve) return kSveI8mmSve;
        if (!kHasSveI8mm && (mask & 7) == 7) return 7; // SVE + I8MM + DOTPROD
        if ((mask & 3) == 3) return 3;
#endif
        if (mask & 1) return 1;
    } else if (type == GGML_TYPE_Q4_K) {
#if LLAMADART_KLEIDIAI_HAS_KQUANTS
        if ((mask & 48) == 48) return 48; // SME2 + FP16; no non-SME implementation
#endif
    } else if (type == GGML_TYPE_Q8_0
#if LLAMADART_KLEIDIAI_HAS_KQUANTS
               || type == GGML_TYPE_Q6_K
#endif
    ) {
        if (mask & 16) return 16;
        if (mask & 8) return 8;
        if (kHasSveI8mm && (mask & kSveI8mmSve) == kSveI8mmSve) return kSveI8mmSve;
        if ((mask & 3) == 3) return 3;
        if (mask & 1) return 1;
    } else if (type == GGML_TYPE_F32) {
        if (mask & 16) return 16;
        if (mask & 8) return 8;
    } else if (type == GGML_TYPE_F16 && (mask & 16)) {
        return 16;
    }
    return -1;
}

static bool g_selected_sve_i8mm = false;

static void check_selection(ggml_kleidiai_kernels * kernel, int expected, int mask) {
    g_selected_sve_i8mm |= kernel && static_cast<int>(kernel->required_cpu) == kSveI8mmSve;
    require((kernel != nullptr) == (expected >= 0), "selector null/fallback mismatch");
    if (kernel) {
        require(static_cast<int>(kernel->required_cpu) == expected, "selector chose wrong capability family");
        require((mask & kernel->required_cpu) == kernel->required_cpu, "selector bypassed required feature");
        require(kernel->gemm.run_kernel_ex && kernel->rhs_info.pack_func_ex, "selected incomplete kernel");
    }
}

static void selector_tests() {
    const ggml_type types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K,
                               GGML_TYPE_Q6_K, GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q5_0 };
    for (int bits = 0; bits < kFeatureMasks; ++bits) {
        auto mask = static_cast<cpu_feature>(bits);
        check_selection(ggml_kleidiai_select_kernels_q4_0(mask), expected_mask(bits, GGML_TYPE_Q4_0), bits);
#if LLAMADART_KLEIDIAI_HAS_KQUANTS
        check_selection(ggml_kleidiai_select_kernels_q4_k(mask), expected_mask(bits, GGML_TYPE_Q4_K), bits);
#endif
        check_selection(ggml_kleidiai_select_kernels_q8_0(mask), expected_mask(bits, GGML_TYPE_Q8_0), bits);
        check_selection(ggml_kleidiai_select_kernels_f32(mask), expected_mask(bits, GGML_TYPE_F32), bits);
        for (auto type : types) {
            ggml_tensor weights = {}, input = {}, output = {};
            weights.type = type;
            input.type = output.type = GGML_TYPE_F32;
            output.op = GGML_OP_MUL_MAT;
            output.src[0] = &weights;
            output.src[1] = &input;
            auto kernel = ggml_kleidiai_select_kernels(mask, &output);
            check_selection(kernel, expected_mask(bits, type), bits);
            if (kernel) {
                const auto rhs_type = type == GGML_TYPE_Q6_K ? GGML_TYPE_Q8_0 : type;
                require(kernel->rhs_type == rhs_type && kernel->lhs_type == GGML_TYPE_F32 &&
                        kernel->op_type == GGML_TYPE_F32, "selector chose wrong tensor family");
            }
            for (auto op : { GGML_OP_ADD, GGML_OP_GET_ROWS }) {
                output.op = op;
                require(!ggml_kleidiai_select_kernels(mask, &output), "wrong operation accepted");
            }
            output.op = GGML_OP_MUL_MAT;
            output.src[1] = nullptr;
            require(!ggml_kleidiai_select_kernels(mask, &output), "missing source accepted");
            output.src[1] = &input;
            output.src[0] = nullptr;
            require(!ggml_kleidiai_select_kernels(mask, &output), "missing weights accepted");
            output.src[0] = &weights;
            input.type = GGML_TYPE_I32;
            require(!ggml_kleidiai_select_kernels(mask, &output), "wrong input type accepted");
            input.type = GGML_TYPE_F32;
            output.type = GGML_TYPE_F16;
            require(!ggml_kleidiai_select_kernels(mask, &output), "wrong output type accepted");
        }
    }
    require(!kHasSveI8mm || g_selected_sve_i8mm, "sweep never selected the SVE I8MM kernel family");
    std::printf("PASS: real selectors, all %d feature masks, positive and negative tensor paths\n", kFeatureMasks);
}

static void check_sve256_selection(cpu_feature mask, const ggml_tensor * output, int columns) {
    const auto kernel = ggml_kleidiai_select_kernels(mask, output);
    const int selected = kernel ? static_cast<int>(kernel->required_cpu) : -1;
    std::printf("Selection: %s columns=%d required_cpu=%d\n",
                ggml_type_name(output->src[0]->type), columns, selected);
    require(selected == kSveI8mmSve, "selector did not choose the SVE256+I8MM kernel family (mask 69)");
    require((columns == 1 ? kernel->gemv : kernel->gemm).run_kernel_ex,
            "selected SVE256+I8MM kernel has no matmul implementation");
}

struct kleidiai_log_capture {
    std::vector<std::string> lines;

    bool contains(const char * line) const {
        return std::find(lines.begin(), lines.end(), line) != lines.end();
    }
};

static void capture_kleidiai_log(ggml_log_level level, const char * text, void * data) {
    std::fputs(text, stderr);
    std::fflush(stderr);
    if (level == GGML_LOG_LEVEL_INFO) {
        static_cast<kleidiai_log_capture *>(data)->lines.emplace_back(text);
    }
}

static void matmul_test(ggml_type type, int columns, bool use_kleidiai, cpu_feature sve256_mask) {
    const int k = (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) ? 256 : 64;
    constexpr int rows = 16;
    auto backend = ggml_backend_cpu_init();
    require(backend != nullptr, "CPU backend unavailable");
    ggml_backend_cpu_set_n_threads(backend, 2);
    ggml_init_params params = { 1024 * 1024, nullptr, true };
    auto weights_ctx = ggml_init(params);
    auto ctx = ggml_init(params);
    require(weights_ctx && ctx, "context allocation failed");
    auto weights = ggml_new_tensor_2d(weights_ctx, type, k, rows);
    auto input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, columns);
    auto output = ggml_mul_mat(ctx, weights, input);
    if (sve256_mask != CPU_FEATURE_NONE) check_sve256_selection(sve256_mask, output, columns);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    // Explicitly use the production KleidiAI repacking buffer, so this cannot
    // pass by exercising only the ordinary GGML fallback implementation.
    auto weights_buffer = ggml_backend_alloc_ctx_tensors_from_buft(weights_ctx,
        use_kleidiai ? ggml_backend_cpu_kleidiai_buffer_type() : ggml_backend_cpu_buffer_type());
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(weights_buffer && buffer, "CPU buffer unavailable");
    require((weights->extra != nullptr) == use_kleidiai, "wrong optimized/fallback buffer path");
    require(ggml_backend_dev_supports_op(ggml_backend_get_device(backend), output),
            "CPU backend declined the selected buffer/operation");
    std::vector<float> raw(k * rows), restored(k * rows), inputs(k * columns);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = (static_cast<int>(i * 13 % 17) - 8) * 0.125f;
    for (size_t i = 0; i < inputs.size(); ++i) inputs[i] = (i * 7 % 11 < 5) ? -1.0f : 1.0f;
    std::vector<unsigned char> quantized(ggml_nbytes(weights));
    require(ggml_quantize_chunk(type, raw.data(), quantized.data(), 0, rows, k, nullptr) == quantized.size(),
            "quantization size mismatch");
    ggml_get_type_traits(type)->to_float(quantized.data(), restored.data(), restored.size());
    ggml_backend_tensor_set(weights, quantized.data(), 0, quantized.size());
    ggml_backend_tensor_set(input, inputs.data(), 0, inputs.size() * sizeof(float));
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "KleidiAI graph compute failed");
    std::vector<float> actual(rows * columns);
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (int n = 0; n < columns; ++n) {
        for (int m = 0; m < rows; ++m) {
            float expected = 0;
            float max_weight = 0, input_l1 = 0;
            for (int i = 0; i < k; ++i) {
                expected += restored[m * k + i] * inputs[n * k + i];
                max_weight = std::fmax(max_weight, std::fabs(restored[m * k + i]));
                input_l1 += std::fabs(inputs[n * k + i]);
            }
            // Q6_K is dequantized and rounded to signed Q8 with a row scale.
            // Bound that documented extra rounding by half one Q8 step.
            const float tolerance = 0.005f +
                (use_kleidiai && type == GGML_TYPE_Q6_K ? max_weight * input_l1 / 254.0f : 0);
            if (!std::isfinite(actual[n * rows + m]) || std::fabs(actual[n * rows + m] - expected) > tolerance) {
                std::fprintf(stderr, "%s columns=%d row=%d col=%d expected=%f actual=%f\n",
                             ggml_type_name(type), columns, m, n, expected, actual[n * rows + m]);
                require(false, "KleidiAI result differs from scalar dequantized reference");
            }
        }
    }
    std::printf("PASS: %s %s matmul %dx%dx%d vs scalar reference\n", ggml_type_name(type),
                use_kleidiai ? "KleidiAI repack +" : "baseline fallback", rows, columns, k);
    ggml_backend_buffer_free(buffer);
    ggml_backend_buffer_free(weights_buffer);
    ggml_free(ctx);
    ggml_free(weights_ctx);
    ggml_backend_free(backend);
}

static bool f16_batched_matmul_test(ggml::cpu::extra_buffer_type * kleidiai, bool sme2,
                                    int k, int m, int n, int ne02, int ne03, int r2, int r3) {
    const int ne12 = ne02 * r2;
    const int ne13 = ne03 * r3;
    constexpr float sentinel = -12345.0f;
    auto backend = ggml_backend_cpu_init();
    require(backend != nullptr, "CPU backend unavailable");
    ggml_backend_cpu_set_n_threads(backend, 4);
    auto ctx = ggml_init({ 1024 * 1024, nullptr, true });
    require(ctx != nullptr, "context allocation failed");
    auto weights = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, k, m, ne02, ne03);
    auto input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k, n, ne12, ne13);
    auto output = ggml_mul_mat(ctx, weights, input);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer != nullptr, "CPU buffer unavailable");

    // These binary fractions are exact in FP16 and in KleidiAI's BF16 packing.
    std::vector<ggml_fp16_t> weight_data(ggml_nelements(weights));
    std::vector<float> input_data(ggml_nelements(input));
    for (size_t i = 0; i < weight_data.size(); ++i) {
        weight_data[i] = ggml_fp32_to_fp16((static_cast<int>(i * 13 % 9) - 4) / 16.0f);
    }
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = (static_cast<int>(i * 7 % 11) - 5) / 16.0f;
    }
    std::vector<float> actual(ggml_nelements(output), sentinel);
    ggml_backend_tensor_set(weights, weight_data.data(), 0, ggml_nbytes(weights));
    ggml_backend_tensor_set(input, input_data.data(), 0, ggml_nbytes(input));
    ggml_backend_tensor_set(output, actual.data(), 0, ggml_nbytes(output));

    const bool accelerated = kleidiai->get_tensor_traits(output) != nullptr;
    const bool expected_acceleration = sme2 && ne13 == 1;
    const bool dispatch_ok = accelerated == expected_acceleration;
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "F16 batched matmul compute failed");
    ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));

    bool values_ok = true;
    for (int i13 = 0; i13 < ne13; ++i13) {
        int untouched = 0;
        int mismatched = 0;
        for (int i12 = 0; i12 < ne12; ++i12) {
            for (int col = 0; col < n; ++col) {
                for (int row = 0; row < m; ++row) {
                    const size_t w = (((i13 / r3) * ne02 + i12 / r2) * m + row) * k;
                    const size_t x = ((i13 * ne12 + i12) * n + col) * k;
                    const float result = actual[((i13 * ne12 + i12) * n + col) * m + row];
                    double expected = 0.0;
                    for (int i = 0; i < k; ++i) {
                        expected += static_cast<double>(ggml_fp16_to_fp32(weight_data[w + i])) * input_data[x + i];
                    }
                    untouched += result == sentinel;
                    mismatched += !std::isfinite(result) || std::fabs(result - expected) > 0.001;
                }
            }
        }
        if (untouched || mismatched) {
            std::fprintf(stderr, "F16 batch i13=%d: %d/%d untouched, %d mismatched\n",
                         i13, untouched, ne12 * n * m, mismatched);
            values_ok = false;
        }
    }
    std::printf("%s: F16 matmul k=%d m=%d n=%d weights batches=%dx%d input batches=%dx%d "
                "KleidiAI=%d expected=%d\n", dispatch_ok && values_ok ? "PASS" : "FAIL",
                k, m, n, ne02, ne03, ne12, ne13, accelerated, expected_acceleration);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return dispatch_ok && values_ok;
}

int main(int argc, char ** argv) {
    const bool selectors_only = argc == 2 && std::strcmp(argv[1], "--selectors-only") == 0;
    const bool require_sve256_i8mm = argc == 2 && std::strcmp(argv[1], "--require-sve256-i8mm") == 0;
    require(argc == 1 || selectors_only || require_sve256_i8mm, "unknown test arguments");
    selector_tests();
    // Synthetic masks must never cause advanced kernels to execute.
    if (selectors_only) return 0;
    const auto runtime = ggml_feats_get_arch64_runtime();
    const auto sve_i8mm = sve_i8mm_feature<cpu_feature>(runtime);
    std::printf("Runtime: dotprod=%d i8mm=%d sve=%d svei8mm=%d sve_cnt=%d sme=%d sme2=%d\n",
                runtime.has_dotprod, runtime.has_i8mm, runtime.has_sve, sve_i8mm != CPU_FEATURE_NONE,
                runtime.sve_cnt, runtime.has_sme, runtime.has_sme2);
    kleidiai_log_capture logs;
    ggml_log_set(capture_kleidiai_log, &logs);
    const auto kleidiai_buft = ggml_backend_cpu_kleidiai_buffer_type();
    ggml_log_set(nullptr, nullptr);
    require(kleidiai_buft != nullptr, "KleidiAI buffer type unavailable");
    auto sve256_mask = CPU_FEATURE_NONE;
    if (require_sve256_i8mm) {
        require(kHasSveI8mm && runtime.has_dotprod && runtime.has_sve && sve_i8mm != CPU_FEATURE_NONE &&
                runtime.sve_cnt == 32 && !runtime.has_sme, "runtime lacks SVE256+I8MM with SME disabled");
        require(LLAMADART_KLEIDIAI_HAS_KQUANTS, "Q6_K KleidiAI support is unavailable");
        require(logs.contains("kleidiai: primary q4 kernel feature SVE\n"),
                "production KleidiAI context did not select SVE for q4");
        require(logs.contains("kleidiai: primary q8 kernel feature SVE\n"),
                "production KleidiAI context did not select SVE for q8");
        require(logs.contains("kleidiai: SME disabled\n"),
                "production KleidiAI context did not report SME disabled");
        sve256_mask = CPU_FEATURE_DOTPROD | CPU_FEATURE_SVE | sve_i8mm;
        if (runtime.has_i8mm) sve256_mask |= CPU_FEATURE_I8MM;
        if (runtime.has_fp16) sve256_mask |= CPU_FEATURE_FP16;
    }
    // Both Q4_0 and Q8_0 have NEON dot-product implementations. Without it,
    // exercise the ordinary CPU fallback, never force unsupported kernels.
    const bool use_kleidiai = runtime.has_dotprod;
    for (auto type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }) {
        for (int columns : { 1, 4, 9 }) matmul_test(type, columns, use_kleidiai, sve256_mask);
    }
    // These weights must remain usable on non-SME CPUs. v0.7.0 adds Q6_K
    // through the Q8 kernels; Q4_K still requires SME2 + FP16 and falls back.
    for (auto type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        const bool optimized = LLAMADART_KLEIDIAI_HAS_KQUANTS && type == GGML_TYPE_Q6_K && use_kleidiai;
        const auto required_mask = type == GGML_TYPE_Q6_K ? sve256_mask : CPU_FEATURE_NONE;
        for (int columns : { 1, 4, 9 }) matmul_test(type, columns, optimized, required_mask);
    }
    auto kleidiai = static_cast<ggml::cpu::extra_buffer_type *>(kleidiai_buft->context);
    require(kleidiai != nullptr, "KleidiAI tensor traits unavailable");
    const bool sme2 = runtime.has_sme2 && !logs.contains("kleidiai: SME disabled\n");
    bool f16_ok = f16_batched_matmul_test(kleidiai, sme2, 256, 16, 16, 1, 1, 1, 2);
    f16_ok &= f16_batched_matmul_test(kleidiai, sme2, 256, 16, 16, 3, 2, 1, 1);
    f16_ok &= f16_batched_matmul_test(kleidiai, sme2, 64, 8, 33, 2, 3, 2, 1);
    f16_ok &= f16_batched_matmul_test(kleidiai, sme2, 256, 16, 16, 2, 1, 2, 1);
    require(f16_ok, "F16 batched matmul dispatch or result mismatch");
    return 0;
}
