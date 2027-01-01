#include "ggml-backend.h"
#include "gguf.h"
#include "gguf_file_test_support.h"
#include "llama_dart_wrapper.h"
#include "mtmd-impl.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "mtmd.h"

#ifdef NDEBUG
#error "Wrapper contract tests require active assertions"
#endif

static void real_image_limit(const char *model_path, const char *projector_path,
                             int limit, bool encode) {
  assert(llama_dart_mtmd_supports_image_token_limit(projector_path, limit) == 1);
  llama_model_params model_params = llama_model_default_params();
  model_params.n_gpu_layers = 0;
  model_params.vocab_only = true;
  llama_model *model = llama_dart_model_load_from_file(model_path, model_params);
  assert(model != nullptr);
  std::vector<unsigned char> pixels(1600 * 1600 * 3, 127);
  mtmd_bitmap *bitmap = mtmd_bitmap_init(1600, 1600, pixels.data());
  const mtmd_bitmap *bitmaps[] = {bitmap};
  size_t counts[2] = {};
  for (int run = 0; run < 2; ++run) {
    auto params = mtmd_context_params_default();
    params.use_gpu = false;
    params.warmup = false;
    params.n_threads = 4;
    if (run == 1) params.image_max_tokens = limit;
    mtmd_context *projector = llama_dart_mtmd_init_from_file(projector_path, model, &params);
    assert(projector != nullptr);
    auto *chunks = mtmd_input_chunks_init();
    const char *marker = mtmd_get_marker(projector);
    const mtmd_input_text text{marker, std::strlen(marker), true, true};
    assert(llama_dart_mtmd_tokenize(projector, chunks, &text, bitmaps, 1) == 0);
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
      const auto *chunk = mtmd_input_chunks_get(chunks, i);
      if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
        counts[run] += mtmd_input_chunk_get_n_tokens(chunk);
        if (encode && run == 1) {
          assert(llama_dart_mtmd_encode_chunk(projector, chunk) == 0);
        }
      }
    }
    mtmd_input_chunks_free(chunks);
    llama_dart_exit_free(projector);
  }
  std::printf("real image tokens: default=%zu capped=%zu\n", counts[0], counts[1]);
  assert(counts[0] > static_cast<size_t>(limit) && counts[1] > 0 &&
         counts[1] <= static_cast<size_t>(limit));
  mtmd_bitmap_free(bitmap);
  llama_dart_exit_free(model);
}

namespace {
void capture(ggml_log_level, const char *text, void *context) {
  *static_cast<std::string *>(context) += text;
}

long logged(const std::string &log, const char *label) {
  const size_t at = log.find(label);
  return at == std::string::npos
             ? -1
             : std::atol(log.c_str() + at + std::strlen(label));
}

struct outcome {
  bool passed = false, range_rejected = false;
  long min_px = -1, max_px = -1;
  std::string error;

  bool operator==(const outcome &other) const {
    return passed == other.passed && range_rejected == other.range_rejected &&
           min_px == other.min_px && max_px == other.max_px;
  }
};

outcome upstream(const char *path, int min_tokens, int max_tokens) {
  std::string log;
  mtmd_log_set(capture, &log);
  auto params = mtmd_context_params_default();
  params.use_gpu = false;
  params.warmup = false;
  params.image_min_tokens = min_tokens > 0 ? min_tokens : -1;
  params.image_max_tokens = max_tokens > 0 ? max_tokens : -1;
  mtmd_context *ctx = mtmd_init_from_file(path, nullptr, params);
  mtmd_log_set(nullptr, nullptr);
  assert(ctx == nullptr); // The fixtures contain no tensors.
  outcome out;
  out.range_rejected =
      log.find("is less than image_min_pixels") != std::string::npos;
  out.passed = log.find("load_hparams: projector:") != std::string::npos;
  out.min_px = logged(log, "load_hparams: image_min_pixels:");
  out.max_px = logged(log, "load_hparams: image_max_pixels:");
  const size_t err = log.find("error:");
  if (err != std::string::npos)
    out.error = log.substr(err, log.find('\n', err) - err);
  return out;
}

using extra_fn = std::function<void(gguf_context *)>;

void write_projector(const char *path, const char *type, int patch,
                     const extra_fn &extra) {
  gguf_context *g = gguf_init_empty();
  if (type)
    gguf_set_val_str(g, "clip.projector_type", type);
  gguf_set_val_bool(g, "clip.has_vision_encoder", true);
  gguf_set_val_u32(g, "clip.vision.embedding_length", 32);
  gguf_set_val_u32(g, "clip.vision.attention.head_count", 2);
  gguf_set_val_u32(g, "clip.vision.feed_forward_length", 64);
  gguf_set_val_u32(g, "clip.vision.block_count", 1);
  gguf_set_val_u32(g, "clip.vision.projection_dim", 32);
  gguf_set_val_f32(g, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
  gguf_set_val_u32(g, "clip.vision.image_size", 224);
  gguf_set_val_u32(g, "clip.vision.patch_size", patch);
  const float mean[3] = {0.5f, 0.5f, 0.5f};
  gguf_set_arr_data(g, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
  gguf_set_arr_data(g, "clip.vision.image_std", GGUF_TYPE_FLOAT32, mean, 3);
  if (extra)
    extra(g);
  assert(gguf_write_to_file(g, path, true));
  gguf_free(g);
}

struct fixture {
  std::string name;
  const char *type;
  int patch;
  long area; // pixels per token that upstream uses for the custom limits
  extra_fn extra;
  bool gemma4 = false;
};

extra_fn u32(const char *key, uint32_t value, extra_fn next = nullptr) {
  return [=](gguf_context *g) {
    gguf_set_val_u32(g, key, value);
    if (next)
      next(g);
  };
}
const char *kMin = "clip.vision.image_min_pixels";
const char *kMax = "clip.vision.image_max_pixels";
const char *kScale = "clip.vision.projector.scale_factor";
const char *kSpatial = "clip.vision.spatial_merge_size";

void test_budget_differential(const char *path) {
  std::vector<fixture> fixtures;
  const auto add = [&](std::string name, const char *type, int patch, long area,
                       extra_fn extra = nullptr, bool gemma4 = false) {
    fixtures.push_back(
        {std::move(name), type, patch, area, std::move(extra), gemma4});
  };
  const auto with_pixel_variants = [&](const char *type, int patch, long area,
                                       extra_fn base = nullptr) {
    const std::string name = type;
    add(name, type, patch, area, base);
    add(name + "+min", type, patch, area, u32(kMin, area * 111, base));
    add(name + "+max", type, patch, area, u32(kMax, area * 333, base));
    add(name + "+minmax", type, patch, area,
        u32(kMin, area * 111, u32(kMax, area * 333, base)));
  };

  add("idefics3", "idefics3", 14, 196);
  add("idefics3/scale2", "idefics3", 14, 784, u32(kScale, 2));
  add("lightonocr", "lightonocr", 14, 196);
  add("lightonocr/merge2", "lightonocr", 14, 784, u32(kSpatial, 2));
  add("lfm2", "lfm2", 16, 256);
  add("lfm2/scale2", "lfm2", 16, 1024, u32(kScale, 2));
  add("d1omni_v", "d1omni_v", 16, 256);
  add("pixtral", "pixtral", 16, 256);
  add("pixtral/edge1024", "pixtral", 16, 256,
      u32("clip.vision.preproc_image_size", 1024));
  add("pixtral/edge1000/merge2", "pixtral", 16, 1024,
      u32("clip.vision.preproc_image_size", 1000, u32(kSpatial, 2)));
  add("kimivl", "kimivl", 14, 196);
  with_pixel_variants("kimik25", 14, 196);
  with_pixel_variants("kimik31", 14, 784, u32(kScale, 2));
  add("deepseek4v", "deepseek4v", 14, 784, u32(kScale, 2, u32(kMin, 784 * 4)));
  add("deepseek41v", "deepseek41v", 14, 784,
      u32(kScale, 2, u32(kMin, 784 * 4)));
  add("gemma4v", "gemma4v", 16, 2304, nullptr, true);
  add("gemma4v/scale2", "gemma4v", 16, 1024, u32(kScale, 2), true);
  add("gemma4uv", "gemma4uv", 16, 2304, nullptr, true);
  with_pixel_variants("qwen2vl_merger", 14, 784);
  with_pixel_variants("qwen2.5vl_merger", 14, 784,
                      u32("clip.vision.n_wa_pattern", 8));
  with_pixel_variants("qwen3vl_merger", 16, 1024);
  with_pixel_variants("ling3vl", 16, 1024);
  add("qwen2.5o", "qwen2.5o", 14, 784, u32("clip.vision.n_wa_pattern", 8));
  add("sensenova_u1", "sensenova_u1", 14, 784,
      u32(kMin, 784 * 111, u32(kMax, 784 * 333)));
  add("lfm3vl", "lfm3vl", 16, 1024, [](gguf_context *g) {
    gguf_set_val_str(g, "clip.vision.image_resize_algo", "bilinear");
    gguf_set_val_u32(g, kSpatial, 2);
    gguf_set_val_u32(g, "clip.vision.attention.head_count_kv", 2);
    gguf_set_val_u32(g, kMin, 1024 * 111 + 5);
    gguf_set_val_u32(g, kMax, 1024 * 333 + 7);
  });
  add("lfm3vl/bigmax", "lfm3vl", 16, 1024, [](gguf_context *g) {
    gguf_set_val_str(g, "clip.vision.image_resize_algo", "bilinear");
    gguf_set_val_u32(g, kSpatial, 2);
    gguf_set_val_u32(g, "clip.vision.attention.head_count_kv", 2);
    gguf_set_val_u32(g, kMin, 1024 * 4);
    gguf_set_val_u32(g, kMax, 1024 * 9000);
  });
  add("minimax_m3", "minimax_m3", 14, 784);
  add("minimax_m3/merge3", "minimax_m3", 14, 1764, u32(kSpatial, 3));
  add("inkling2v", "inkling2v", 14, 784, u32(kSpatial, 2));
  add("muse-glimmer", "muse-glimmer", 14, 784);
  add("muse-glimmer-1.5", "muse-glimmer-1.5", 14, 784);
  add("youtuvl", "youtuvl", 16, 1024, [](gguf_context *g) {
    gguf_set_val_u32(g, "clip.vision.window_size", 8);
    const int32_t layers[2] = {0, 1};
    gguf_set_arr_data(g, "clip.vision.wa_layer_indexes", GGUF_TYPE_INT32,
                      layers, 2);
  });
  add("glm4v", "glm4v", 14, 784);
  add("glm5v", "glm5v", 14, 784, [](gguf_context *g) {
    gguf_set_val_f32(g, "clip.vision.swiglu_clamp", 10.0f);
    gguf_set_val_u32(g, kMin, 784 * 111);
    gguf_set_val_u32(g, kMax, 784 * 333);
  });
  with_pixel_variants("hunyuanvl", 16, 1024);
  with_pixel_variants("hy_v4_flash", 16, 1024);
  add("hy_v4_flash/merge3", "hy_v4_flash", 16, 2304, u32(kSpatial, 3));
  for (const char *type :
       {"gemma3", "gemma3nv", "mlp", "phi4", "internvl", "llama4", "dots_ocr",
        "magevl", "paddleocr", "exaone4_5"}) {
    add(std::string("other/") + type, type, 14, 196, [](gguf_context *g) {
      gguf_set_val_u32(g, kMin, 196 * 111);
      gguf_set_val_u32(g, kMax, 196 * 333);
      gguf_set_val_u32(g, kScale, 2);
      gguf_set_val_u32(g, kSpatial, 2);
      gguf_set_val_u32(g, "clip.vision.attention.head_count_kv", 2);
      gguf_set_val_u32(g, "clip.vision.window_size", 8);
    });
  }

  const int mins[] = {0, 1, 8, 16, 64, 70, 100, 150, 300, 2000, 5000};
  const int maxs[] = {0,   1,   8,   15,   16,   32,   64,   100,
                      150, 200, 256, 1120, 1121, 4096, 5000, 70000};
  int comparisons = 0;
  for (const auto &f : fixtures) {
    write_projector(path, f.type, f.patch, f.extra);
    const auto baseline = upstream(path, 0, 0);
    if (!baseline.passed) {
      std::fprintf(stderr, "%s: upstream baseline failed: %s\n", f.name.c_str(),
                   baseline.error.c_str());
      std::abort();
    }
    for (int minimum : mins) {
      for (int maximum : maxs) {
        if (minimum == 0 && maximum == 0)
          continue;
        const auto observed = upstream(path, minimum, maximum);
        const bool applied =
            observed.passed &&
            (minimum == 0 || observed.min_px == minimum * f.area) &&
            (maximum == 0 || observed.max_px == maximum * f.area);
        const bool cap = f.gemma4 &&
                         (maximum > 1120 || (minimum == 0 && maximum < 70));
        const auto result =
            llama_dart_mtmd_supports_image_token_budget(path, minimum, maximum);
        ++comparisons;
        if ((observed.passed || observed.range_rejected) &&
            (result == LLAMA_DART_IMAGE_TOKEN_BUDGET_SUPPORTED) ==
                (applied && !cap) &&
            (result != LLAMA_DART_IMAGE_TOKEN_BUDGET_OUT_OF_RANGE ||
             observed.range_rejected || (observed.passed && !applied) || cap) &&
            (result != LLAMA_DART_IMAGE_TOKEN_BUDGET_ERROR) &&
            (!cap || result == LLAMA_DART_IMAGE_TOKEN_BUDGET_OUT_OF_RANGE)) {
          continue;
        }
        std::fprintf(
            stderr,
            "%s (%d, %d): probe=%d upstream passed=%d range_rejected=%d "
            "pixels=[%ld, %ld] %s\n",
            f.name.c_str(), minimum, maximum, result, observed.passed,
            observed.range_rejected, observed.min_px, observed.max_px,
            observed.error.c_str());
        std::abort();
      }
    }
  }
  std::printf("Compared %d image budgets against mtmd hparams\n", comparisons);
}

void test_budget_completeness(const char *path) {
  // These types cannot load hparams from either synthetic vision fixture.
  const std::set<std::string> requires_other_metadata{
      "gemma3na",       "ultravox",
      "glma",           "vibevoice_asr",
      "voxtral",        "voxtral_rt",
      "meralion",       "dots3note_v",
      "deepseekocr",    "deepseekocr2",
      "lfm3a",          "parakeet",
      "granite_speech", "nemotron_transcribe",
      "mimovl",         "granite4_vision",
      "mimo_audio",     "muse-spark-audio",
      "fish_rt_a",      "cohere_asr_v2"};
  const std::pair<int, int> requests[] = {
      {7, 0}, {0, 9973}, {7, 9973}, {9973, 0}, {0, 7}};
  std::set<std::string> skipped;
  for (const auto &entry : PROJECTOR_TYPE_NAMES) {
    const auto &name = entry.second;
    bool any_baseline = false;
    for (bool with_pixels : {true, false}) {
      write_projector(path, name.c_str(), 16, [&](gguf_context *g) {
        gguf_set_val_u32(g, kScale, 2);
        gguf_set_val_u32(g, kSpatial, 2);
        gguf_set_val_u32(g, "clip.vision.n_wa_pattern", 8);
        gguf_set_val_u32(g, "clip.vision.window_size", 8);
        const int32_t layers[] = {0, 1};
        gguf_set_arr_data(g, "clip.vision.wa_layer_indexes", GGUF_TYPE_INT32,
                          layers, 2);
        gguf_set_val_f32(g, "clip.vision.swiglu_clamp", 10.0f);
        gguf_set_val_str(g, "clip.vision.image_resize_algo", "bilinear");
        gguf_set_val_u32(g, "clip.vision.attention.head_count_kv", 2);
        gguf_set_val_u32(g, "clip.vision.preproc_max_tiles", 4);
        if (name == "granite_docling_v2") {
          const int32_t feature_layers[] = {0};
          gguf_set_arr_data(g, "clip.vision.feature_layer", GGUF_TYPE_INT32,
                            feature_layers, 1);
        }
        if (with_pixels) {
          gguf_set_val_u32(g, kMin, 1024 * 111);
          gguf_set_val_u32(g, kMax, 1024 * 333);
        }
      });
      const auto baseline = upstream(path, 0, 0);
      if (!baseline.passed)
        continue;
      any_baseline = true;
      bool reacts = false;
      bool recognized = false;
      for (auto [minimum, maximum] : requests) {
        if (!(upstream(path, minimum, maximum) == baseline))
          reacts = true;
        const auto result =
            llama_dart_mtmd_supports_image_token_budget(path, minimum, maximum);
        assert(result != LLAMA_DART_IMAGE_TOKEN_BUDGET_ERROR);
        if (result != LLAMA_DART_IMAGE_TOKEN_BUDGET_UNSUPPORTED)
          recognized = true;
      }
      if (reacts != recognized) {
        std::fprintf(
            stderr, "%s (pixel keys=%d): mtmd reacts=%d, probe recognizes=%d\n",
            name.c_str(), with_pixels, reacts, recognized);
        std::abort();
      }
    }
    if (!any_baseline) {
      if (requires_other_metadata.count(name) == 0) {
        std::fprintf(
            stderr,
            "%s: neither upstream completeness fixture loaded hparams\n",
            name.c_str());
        std::abort();
      }
      skipped.insert(name);
    }
  }
  assert(skipped == requires_other_metadata);
  std::printf("Checked image-budget coverage across %zu projector types\n",
              PROJECTOR_TYPE_NAMES.size());
}

void test_budget_fixed_expectations(const char *path) {
  constexpr auto supported = LLAMA_DART_IMAGE_TOKEN_BUDGET_SUPPORTED;
  constexpr auto unsupported = LLAMA_DART_IMAGE_TOKEN_BUDGET_UNSUPPORTED;
  constexpr auto out_of_range = LLAMA_DART_IMAGE_TOKEN_BUDGET_OUT_OF_RANGE;
  constexpr auto error = LLAMA_DART_IMAGE_TOKEN_BUDGET_ERROR;
  struct expectation {
    int32_t min;
    int32_t max;
    int32_t status;
  };
  const auto expect = [&](const char *type, uint32_t patch,
                          const extra_fn &extra,
                          std::initializer_list<expectation> checks) {
    write_projector(path, type, patch, extra);
    for (const auto &check : checks) {
      const auto actual = llama_dart_mtmd_supports_image_token_budget(
          path, check.min, check.max);
      if (actual != check.status) {
        std::fprintf(stderr, "%s (%d, %d): probe=%d expected=%d\n",
                     type ? type : "(missing type)", check.min, check.max,
                     actual, check.status);
        std::abort();
      }
    }
  };
  expect("lfm2", 16, {},
         {{0, 32, out_of_range},
          {16, 32, supported},
          {0, 64, supported},
          {300, 0, out_of_range},
          {0, INT32_MAX, out_of_range},
          {-5, 128, supported}});
  assert(llama_dart_mtmd_supports_image_token_limit(path, 128) == 0);
  expect("gemma4v", 16, {},
         {{0, 512, supported},
          {0, 69, out_of_range},
          {0, 70, supported},
          {0, 1120, supported},
          {0, 1121, out_of_range},
          {16, 32, supported},
          {2000, 0, out_of_range}});
  expect("qwen2.5vl_merger", 14, {},
         {{0, 4, supported},
          {1024, 0, supported},
          {5000, 0, out_of_range},
          {1024, 2048, supported}});
  assert(llama_dart_mtmd_supports_image_token_limit(path, 128) == 0);
  expect("qwen2.5vl_merger", 14, u32(kSpatial, 3), {{0, 512, unsupported}});
  const auto pixels = [](uint32_t area) {
    return u32(kMin, 111 * area, u32(kMax, 333 * area));
  };
  expect("qwen2.5vl_merger", 14, pixels(784),
         {{0, 50, supported},
          {0, 150, supported},
          {300, 0, supported},
          {400, 0, out_of_range}});
  expect("qwen2.5o", 14, {}, {{0, 512, supported}});
  expect("hunyuanvl", 16, u32(kMax, 333 * 1024),
         {{0, 2000, unsupported}, {300, 0, supported}, {400, 0, out_of_range}});
  expect("hunyuanvl", 16, {}, {{0, 100, supported}, {64, 100, supported}});
  expect("hunyuanvl", 16, u32(kSpatial, 3), {{64, 100, unsupported}});
  expect("kimik25", 14, pixels(196),
         {{0, 200, unsupported}, {100, 0, unsupported}});
  expect("kimik25", 14, {}, {{0, 1, out_of_range}, {0, 2, supported}});
  expect("deepseek4v", 14, u32(kScale, 2, u32(kMin, 784 * 4)),
         {{0, 15, out_of_range},
          {0, 16, supported},
          {600, 100, out_of_range},
          {100, 0, supported},
          {385, 0, out_of_range}});
  expect("deepseek4v", 14, u32(kMin, 784 * 4), {{0, 16, unsupported}});
  expect("idefics3", 14, {},
         {{512, 0, out_of_range}, {0, 512, supported}, {8, 512, supported}});
  expect("pixtral", 16, u32("clip.vision.preproc_image_size", 1024),
         {{8, 0, supported}, {0, 5000, supported}, {5000, 0, out_of_range}});
  expect("lfm3vl", 16, u32(kSpatial, 2, pixels(1024)),
         {{0, 100, supported}, {0, 200, supported}, {400, 0, out_of_range}});
  expect("glm5v", 14, pixels(784),
         {{0, 100, supported}, {0, 200, supported}});
  expect("glm5v", 14, {}, {{0, 200, unsupported}});
  expect("sensenova_u1", 14, {}, {{0, 8, supported}, {0, 16, supported}});
  expect("muse-glimmer", 14, {}, {{8, 512, supported}});
  expect("muse-glimmer-1.5", 14, {}, {{8, 512, supported}});
  for (const char *type :
       {"muse_glimmer", "gemma3", "mlp", "phi4", "gemma4a", "unknown"}) {
    expect(type, 14, {}, {{0, 512, unsupported}});
  }
  expect(nullptr, 16, {}, {{0, 512, unsupported}});
  expect("lfm2", 0, {}, {{0, 128, unsupported}});
  expect("lfm2", 16,
         [](gguf_context *g) {
           gguf_remove_key(g, "clip.vision.patch_size");
           gguf_set_val_str(g, "clip.vision.patch_size", "16");
         },
         {{0, 128, unsupported}});
  const auto vision_type = [](gguf_context *g) {
    gguf_set_val_str(g, "clip.vision.projector_type", "qwen3vl_merger");
  };
  expect("gemma3", 16, vision_type, {{0, 512, unsupported}});
  expect("", 16, vision_type, {{0, 512, supported}});
  assert(llama_dart_mtmd_supports_image_token_budget(path, 0, 0) == error);
  assert(std::strstr(llama_dart_last_error(), "positive minimum or maximum"));
  assert(llama_dart_mtmd_supports_image_token_budget(path, -5, -1) == error);
  assert(std::strstr(llama_dart_last_error(), "positive minimum or maximum"));
  assert(llama_dart_mtmd_supports_image_token_budget(nullptr, 0, 1) == error);
  assert(std::remove(path) == 0);
  assert(llama_dart_mtmd_supports_image_token_budget(path, 0, 1) == error);
  assert(std::strstr(llama_dart_last_error(), "GGUF metadata"));
  expect("lfm2", 16, {}, {{0, 64, supported}});
  assert(llama_dart_last_error() == nullptr);
}

namespace ft = gguf_file_test;

constexpr const char *kPathMarker = "proj-secret-marker-7c2b";

void reject_file(const char *path) {
  assert(llama_dart_mtmd_supports_image_token_budget(path, 0, 256) == -1);
  const char *error = llama_dart_last_error();
  assert(error && std::strstr(error, "GGUF metadata"));
  ft::check_private(error, kPathMarker, "projector budget error");
  assert(llama_dart_mtmd_supports_image_token_limit(path, 256) == -1);
  error = llama_dart_last_error();
  assert(error && std::strstr(error, "GGUF metadata"));
  ft::check_private(error, kPathMarker, "projector limit error");
}

void test_path_diagnostics(const ft::fs::path &dir) {
  const auto path = [&](const char *suffix) {
    return dir / (std::string(kPathMarker) + suffix);
  };
  const auto missing = path("-missing.gguf").u8string();
  const auto unreadable = path("-unreadable.gguf");
  const auto directory = path("-directory");
  const auto bad = path("-invalid.gguf");
  const auto bad_path = bad.u8string();
  assert(ft::fs::create_directory(directory));
  const auto probe = [&] {
    reject_file(missing.c_str());
    ft::with_unreadable_file(unreadable, reject_file);
    reject_file(directory.u8string().c_str());
#ifdef _WIN32
    reject_file("NUL");
    ft::with_named_pipe(dir, reject_file);
#else
    reject_file("/dev/null");
#endif
    ft::write_bytes(bad, "NOT_GGUF");
    reject_file(bad_path.c_str());
    ft::write_bytes(bad, std::string("GGUF") + std::string(12, '\0'));
    reject_file(bad_path.c_str());
  };

  for (int level : {3, 1}) {
    llama_dart_set_log_level(level);
    const auto log = ft::capture_stderr(dir / "stderr.log", probe);
    ft::check_private(log, kPathMarker,
                      level == 3 ? "projector warn stderr"
                                 : "projector debug stderr");
  }
  std::string log;
  ggml_log_set(ft::capture_log, &log);
  llama_log_set(ft::capture_log, &log);
  probe();
  llama_dart_set_log_level(3);
  ft::check_private(log, kPathMarker, "projector log callback");
}

} // namespace

int main(int argc, char **argv) {
#ifdef LLAMADART_TEST_CPU_BACKEND
  assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#endif
#ifndef _WIN32
  if (argc == 3 && std::strcmp(argv[1], "--fifo-probe") == 0) {
    std::string log;
    ggml_log_set(ft::capture_log, &log);
    llama_log_set(ft::capture_log, &log);
    reject_file(argv[2]);
    llama_dart_set_log_level(3);
    assert(log.empty());
    assert(!llama_dart_open_regular_file(argv[2]).file);
    return 0;
  }
#endif
  if (argc == 3 || argc == 4) {
    const int limit = argc == 4 ? std::atoi(argv[3]) : 512;
    real_image_limit(argv[1], argv[2], limit, argc == 4);
    return 0;
  }
  const ft::temp_directory dir("llamadart-image-token");
  test_path_diagnostics(dir.path);
  assert(llama_dart_image_token_budget_api_version() == 1);
  const auto regular = dir.path / "gemma4v.gguf";
  write_projector(regular.u8string().c_str(), "gemma4v", 16, {});
  ft::check_special_files(
      argv[0], dir.path, regular,
      [](const char *path) {
        assert(llama_dart_mtmd_supports_image_token_budget(path, 0, 256) == 1);
        assert(llama_dart_mtmd_supports_image_token_limit(path, 256) == 1);
      },
      reject_file);
  const char *path = "image_token_limit_metadata.gguf";
  const auto check = [path](const char *key, const char *type, int limit, int expected) {
    gguf_context *metadata = gguf_init_empty();
    if (type != nullptr) gguf_set_val_str(metadata, key, type);
    assert(gguf_write_to_file(metadata, path, true));
    gguf_free(metadata);
    assert(llama_dart_mtmd_supports_image_token_limit(path, limit) == expected);
  };
  for (const char *type : {"gemma4v", "gemma4uv"}) {
    for (int limit : {70, 256, 512, 1120}) {
      check("clip.projector_type", type, limit, 1);
      check("clip.vision.projector_type", type, limit, 1);
    }
    check("clip.projector_type", type, 69, 0);
    check("clip.projector_type", type, 1121, 0);
  }
  for (const char *type : {"gemma3", "mlp", "gemma4a", "unknown"}) {
    check("clip.projector_type", type, 512, 0);
  }
  check("clip.projector_type", nullptr, 512, 0);
  gguf_context *mixed = gguf_init_empty();
  gguf_set_val_str(mixed, "clip.projector_type", "gemma3");
  gguf_set_val_str(mixed, "clip.vision.projector_type", "gemma4v");
  assert(gguf_write_to_file(mixed, path, true));
  assert(llama_dart_mtmd_supports_image_token_limit(path, 512) == 0);
  gguf_set_val_str(mixed, "clip.projector_type", "");
  assert(gguf_write_to_file(mixed, path, true));
  assert(llama_dart_mtmd_supports_image_token_limit(path, 512) == 1);
  gguf_free(mixed);
  gguf_context *metadata = gguf_init_empty();
  gguf_set_val_u32(metadata, "clip.projector_type", 7);
  assert(gguf_write_to_file(metadata, path, true));
  gguf_free(metadata);
  assert(llama_dart_mtmd_supports_image_token_limit(path, 512) == 0);
  assert(llama_dart_mtmd_supports_image_token_limit(path, 0) == -1);
  assert(std::strstr(llama_dart_last_error(), "positive limit") != nullptr);
  assert(llama_dart_mtmd_supports_image_token_limit(nullptr, 512) == -1);
  std::remove(path);
  assert(llama_dart_mtmd_supports_image_token_limit(path, 512) == -1);
  assert(std::strstr(llama_dart_last_error(), "GGUF metadata") != nullptr);
  // A later successful probe clears the caught-error slot.
  check("clip.projector_type", "gemma4v", 512, 1);
  assert(llama_dart_last_error() == nullptr || llama_dart_last_error()[0] == 0);
  test_budget_fixed_expectations(path);
  test_budget_differential(path);
  test_budget_completeness(path);
  std::remove(path);
}
