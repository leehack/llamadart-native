#include "llama_dart_image_token_limit_internal.h"
#include "llama_dart_gguf_internal.h"
#include "llama_dart_wrapper.h"
#if __has_include("mtmd-impl.h")
#include "mtmd-impl.h"
#else
#include "clip-impl.h"
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

int32_t llama_dart_image_token_limit_supported(const char *mmproj_fname,
                                             int32_t max_tokens) {
  const auto opened = llama_dart_open_gguf_metadata(mmproj_fname);
  if (!opened.gguf) {
    throw std::runtime_error("could not read projector GGUF metadata");
  }
  const gguf_context *meta = opened.gguf.get();
  auto key = gguf_find_key(meta, "clip.projector_type");
  if (key >= 0 && gguf_get_kv_type(meta, key) != GGUF_TYPE_STRING) {
    return 0;
  }
  if (key < 0 || std::strlen(gguf_get_val_str(meta, key)) == 0) {
    key = gguf_find_key(meta, "clip.vision.projector_type");
  }
  if (key < 0 || gguf_get_kv_type(meta, key) != GGUF_TYPE_STRING) {
    return 0;
  }
  const char *type = gguf_get_val_str(meta, key);
#if __has_include("mtmd-impl.h")
  if (projector_type_from_string(type) == PROJECTOR_TYPE_UNKNOWN) {
#else
  if (clip_projector_type_from_string(type) == PROJECTOR_TYPE_UNKNOWN) {
#endif
    return 0;
  }
  // v0.6.0 applies custom_image_max_tokens for these dynamic projectors
  // through set_limit_image_tokens(70, 1120). Never raise their metadata
  // budget or set a maximum below the default minimum-pixel threshold.
  return (std::strcmp(type, "gemma4v") == 0 ||
          std::strcmp(type, "gemma4uv") == 0) &&
                 max_tokens >= 70 && max_tokens <= 1120
             ? 1
             : 0;
}

#if __has_include("mtmd-impl.h")
namespace {

constexpr auto kUnsupported = LLAMA_DART_IMAGE_TOKEN_BUDGET_UNSUPPORTED;
constexpr auto kSupported = LLAMA_DART_IMAGE_TOKEN_BUDGET_SUPPORTED;
constexpr auto kOutOfRange = LLAMA_DART_IMAGE_TOKEN_BUDGET_OUT_OF_RANGE;

// 1: present and valid, 0: absent, -1: not a uint32 or above INT32_MAX.
int read_u32(const gguf_context *meta, const char *key, int64_t &out) {
  const auto id = gguf_find_key(meta, key);
  if (id < 0)
    return 0;
  if (gguf_get_kv_type(meta, id) != GGUF_TYPE_UINT32)
    return -1;
  const uint32_t value = gguf_get_val_u32(meta, id);
  if (value > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
    return -1;
  out = value;
  return 1;
}
} // namespace

int32_t llama_dart_image_token_budget_status(const char *path,
                                             int32_t min_tokens,
                                             int32_t max_tokens) {
  const auto opened = llama_dart_open_gguf_metadata(path);
  if (!opened.gguf)
    throw std::runtime_error("could not read projector GGUF metadata");
  const gguf_context *meta = opened.gguf.get();

  // Same key precedence as llama_dart_image_token_limit_supported.
  auto key = gguf_find_key(meta, "clip.projector_type");
  if (key >= 0 && gguf_get_kv_type(meta, key) != GGUF_TYPE_STRING)
    return kUnsupported;
  if (key < 0 || std::strlen(gguf_get_val_str(meta, key)) == 0) {
    key = gguf_find_key(meta, "clip.vision.projector_type");
  }
  if (key < 0 || gguf_get_kv_type(meta, key) != GGUF_TYPE_STRING)
    return kUnsupported;
  projector_type type = projector_type_from_string(gguf_get_val_str(meta, key));
  if (type == PROJECTOR_TYPE_QWEN25O)
    type = PROJECTOR_TYPE_QWEN25VL;

  const char *kScale = "clip.vision.projector.scale_factor";
  const char *kSpatial = "clip.vision.spatial_merge_size";
  const int64_t kIntMax = std::numeric_limits<int32_t>::max();

  int64_t n_merge = 1;             // before the optional key
  const char *merge_key = nullptr; // key that replaces it
  bool merge_required = false;
  int64_t merge_must_be = 0; // 0: any positive value
  int64_t default_min = -1;  // tokens; -1: the pixels stay unset
  int64_t default_max = -1;
  bool meta_fallback =
      false;              // metadata pixels are the default of an unset side
  bool meta_wins = false; // metadata pixels override a requested side
  bool deepseek = false;
  bool gemma4 = false;
  bool cap_default_patches = false;
  int64_t default_cap = 0;
  switch (type) {
  case PROJECTOR_TYPE_IDEFICS3:
    merge_key = kScale;
    break;
  case PROJECTOR_TYPE_LIGHTONOCR:
    merge_key = kSpatial;
    cap_default_patches = true;
    break;
  case PROJECTOR_TYPE_LFM2:
  case PROJECTOR_TYPE_D1OMNI_V:
    merge_key = kScale;
    default_min = 64;
    default_max = 256;
    break;
  case PROJECTOR_TYPE_PIXTRAL:
    merge_key = kSpatial;
    default_min = 8;
    default_max = 1024;
    cap_default_patches = true;
    break;
  case PROJECTOR_TYPE_KIMIVL:
    merge_key = kScale;
    default_min = 8;
    default_max = 1024;
    cap_default_patches = true;
    break;
  case PROJECTOR_TYPE_KIMIK25:
  case PROJECTOR_TYPE_KIMIK31:
    merge_key = kScale;
    default_min = 2;
    default_max = 4096;
    break;
  case PROJECTOR_TYPE_DEEPSEEK4V:
    merge_key = kScale;
    merge_required = true;
    deepseek = true;
    default_max = 384;
    cap_default_patches = true;
    break;
  case PROJECTOR_TYPE_DEEPSEEK41V:
    merge_key = kScale;
    merge_required = true;
    deepseek = true;
    default_max = 1024;
    cap_default_patches = true;
    break;
  case PROJECTOR_TYPE_GEMMA4V:
  case PROJECTOR_TYPE_GEMMA4UV:
    n_merge = 3;
    merge_key = kScale;
    default_min = 70;
    default_max = 1120;
    gemma4 = true;
    default_cap = 280;
    break;
  case PROJECTOR_TYPE_QWEN2VL:
  case PROJECTOR_TYPE_QWEN25VL:
  case PROJECTOR_TYPE_QWEN3VL:
  case PROJECTOR_TYPE_LING3VL:
    n_merge = 2;
    merge_key = kSpatial;
    merge_must_be = 2;
    default_min = 8;
    default_max = 4096;
    meta_fallback = true;
    default_cap = 46 * 46;
    break;
  case PROJECTOR_TYPE_SENSENOVA_U1:
    n_merge = 2;
    merge_key = kSpatial;
    merge_must_be = 2;
    default_min = 16;
    default_max = 4096;
    cap_default_patches = true;
    break;
  case PROJECTOR_TYPE_LFM3VL:
    merge_key = kSpatial;
    merge_required = true;
    merge_must_be = 2;
    default_cap = 46 * 46;
    break;
  case PROJECTOR_TYPE_MINIMAX_M3:
    n_merge = 2;
    merge_key = kSpatial;
    default_min = 8;
    default_max = 576;
    default_cap = 576;
    break;
  case PROJECTOR_TYPE_INKLING2V:
    merge_key = kSpatial;
    merge_required = true;
    default_min = 1;
    default_max = 4096;
    default_cap = 32 * 32;
    break;
  case PROJECTOR_TYPE_MUSE_GLIMMER:
  case PROJECTOR_TYPE_MUSE_GLIMMER_1_5:
    n_merge = 2;
    merge_key = kSpatial;
    default_min = 1;
    default_max = 4096;
    default_cap = 32 * 32;
    break;
  case PROJECTOR_TYPE_YOUTUVL:
    n_merge = 2;
    merge_key = kSpatial;
    default_min = 1;
    default_max = 62500;
    cap_default_patches = true;
    break;
  case PROJECTOR_TYPE_GLM4V:
    n_merge = 2;
    merge_key = kSpatial;
    default_min = 8;
    default_max = 4096;
    default_cap = 46 * 46;
    break;
  case PROJECTOR_TYPE_GLM5V:
    n_merge = 2;
    merge_key = kSpatial;
    meta_fallback = true;
    default_cap = 46 * 46;
    break;
  case PROJECTOR_TYPE_HUNYUANVL:
    // mtmd sets the limits with n_merge 2 before it reads the key.
    n_merge = 2;
    merge_key = kSpatial;
    merge_must_be = 2;
    default_min = 256;
    default_max = 16384;
    meta_fallback = true;
    meta_wins = true;
    cap_default_patches = true;
    break;
  case PROJECTOR_TYPE_HY_V4_FLASH:
    n_merge = 2;
    merge_key = kSpatial;
    default_min = 4;
    default_max = 4096;
    meta_fallback = true;
    meta_wins = true;
    default_cap = 46 * 46;
    break;
  default:
    return kUnsupported;
  }

  int64_t patch = 0;
  if (read_u32(meta, "clip.vision.patch_size", patch) != 1 || patch <= 0)
    return kUnsupported;
  const int merge_found = read_u32(meta, merge_key, n_merge);
  if (merge_found < 0 || (merge_required && merge_found == 0) || n_merge <= 0 ||
      (merge_must_be != 0 && n_merge != merge_must_be)) {
    return kUnsupported;
  }
  const int64_t side = patch * n_merge;
  // mtmd computes the patch area with signed 32-bit arithmetic.
  if (side > 46340)
    return kUnsupported;
  const int64_t area = side * side;

  int64_t meta_min = 0, meta_max = 0;
  const int has_min = read_u32(meta, "clip.vision.image_min_pixels", meta_min);
  const int has_max = read_u32(meta, "clip.vision.image_max_pixels", meta_max);
  if (has_min < 0 || has_max < 0)
    return kUnsupported;

  if ((type == PROJECTOR_TYPE_KIMIK25 || type == PROJECTOR_TYPE_KIMIK31) &&
      meta_min > 0 && meta_max > 0) {
    // When both metadata limits are positive, mtmd skips the custom bounds.
    return kUnsupported;
  }
  if (type == PROJECTOR_TYPE_PIXTRAL) {
    int64_t edge = 0;
    if (read_u32(meta, "clip.vision.preproc_image_size", edge) < 0)
      return kUnsupported;
    if (edge > 0) {
      const int64_t per_side = (edge + side - 1) / side;
      if (per_side * side > 46340)
        return kUnsupported;
      default_min = 0;
      default_max = per_side * per_side;
    }
  }
  if (type == PROJECTOR_TYPE_LFM3VL) {
    if (has_min != 1 || has_max != 1 || meta_min <= 0 || meta_max < meta_min)
      return kUnsupported;
    default_min = meta_min / area;
    default_max = std::min<int64_t>(4096, meta_max / area);
  }
  if (type == PROJECTOR_TYPE_GLM5V && (has_min != 1 || has_max != 1))
    return kUnsupported;

  if (deepseek && has_min != 1)
    return kUnsupported;
  if (type == PROJECTOR_TYPE_KIMIK31 && (meta_min <= 0 || meta_max <= 0))
    default_cap = 46 * 46;
  if (cap_default_patches) {
    default_cap = (46 * 46 * 4) / (n_merge * n_merge);
    if (default_cap == 0)
      return kUnsupported;
  }
  if (default_cap * area > kIntMax)
    return kUnsupported;

  const int64_t want_min = min_tokens > 0 ? min_tokens : 0;
  const int64_t want_max = max_tokens > 0 ? max_tokens : 0;
  if (want_min * area > kIntMax || want_max * area > kIntMax)
    return kOutOfRange;

  if (deepseek) {
    if (want_max > 0 && want_max < 16)
      return kOutOfRange; // mtmd raises it to 16
    const int64_t effective_max =
        want_max > 0 ? want_max : std::min(default_max, default_cap);
    if (effective_max * area > kIntMax)
      return kUnsupported;
    // mtmd lowers a minimum above the maximum instead of rejecting it
    return want_min > effective_max ? kOutOfRange : kSupported;
  }
  if (gemma4 && (want_max > 1120 || (want_min == 0 && want_max < 70)))
    return kOutOfRange; // Preserve the legacy maximum-only range.

  const auto unset = [&](int has, int64_t meta_pixels,
                         int64_t tokens) -> int64_t {
    if (meta_fallback && has == 1)
      return meta_pixels;
    return tokens < 0 ? -1 : tokens * area;
  };
  const bool meta_overrides_min = meta_wins && has_min == 1;
  const bool meta_overrides_max = meta_wins && has_max == 1;
  int64_t min_pixels = want_min > 0 && !meta_overrides_min
                           ? want_min * area : unset(has_min, meta_min, default_min);
  int64_t max_pixels = want_max > 0 && !meta_overrides_max
                           ? want_max * area : unset(has_max, meta_max, default_max);
  // MTMD caps the default allocation and clamps the minimum to the effective
  // maximum. A clamped caller minimum still returns OUT_OF_RANGE.
  if (want_max == 0 && default_cap > 0 &&
      (max_pixels <= 0 || max_pixels > default_cap * area)) {
    max_pixels = default_cap * area;
  }
  if (default_cap > 0)
    min_pixels = std::min(min_pixels, max_pixels);
  if (min_pixels > kIntMax || max_pixels > kIntMax)
    return kUnsupported;
  if ((meta_overrides_min && want_min > 0 && min_pixels != want_min * area) ||
      (meta_overrides_max && want_max > 0 && max_pixels != want_max * area))
    return kUnsupported;
  return max_pixels < min_pixels || (want_min > 0 && min_pixels != want_min * area)
             ? kOutOfRange : kSupported;
}
#else
int32_t llama_dart_image_token_budget_status(const char *, int32_t, int32_t) {
  return LLAMA_DART_IMAGE_TOKEN_BUDGET_UNSUPPORTED;
}
#endif
