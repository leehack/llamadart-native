# Image-token budgets

`llama_dart_mtmd_supports_image_token_budget` reads the projector GGUF metadata
without loading tensors or initializing a GPU. Pass a positive minimum,
maximum, or both. A bound of zero or less uses the projector's effective
default. The probe checks whether mtmd honors each requested bound and
accepts the resulting range.

| Status | Meaning |
| --- | --- |
| `SUPPORTED` (1) | mtmd accepts the resulting range and applies each requested bound unchanged. |
| `UNSUPPORTED` (0) | The type ignores a requested bound, metadata overrides it, or the probe lacks valid metadata for the calculation. |
| `OUT_OF_RANGE` (2) | The requested or effective range is out of bounds, or mtmd would clamp a requested value. |
| `ERROR` (-1) | Invalid arguments or unreadable GGUF metadata. `llama_dart_last_error` describes the failure. |

The legacy `llama_dart_mtmd_supports_image_token_limit` retains its Gemma 4
maximum-only behavior and accepts 70 through 1120. The new probe also caps the
Gemma 4 maximum at 1120. llama.cpp itself permits larger maxima.

`llama_dart_image_token_budget_api_version() >= 1` identifies the rebuild
where both probes open only regular files and refuse pipes without waiting
for data. Errors and log callbacks omit the filename argument when a file is
missing, unreadable or invalid.

After a supported result, set the requested fields of `mtmd_context_params`
and leave the other fields at their defaults. The probe checks the image
hyperparameters only. Projector initialization still requires valid weights
and dependencies. Resizing can exceed the budget because of patch alignment
and minimum image size. Consumers that enforce an image-token ceiling must
check the produced chunks.

## Defaults at llama.cpp v1.1.1 (1579b025)

Pixel metadata is measured in pixels. The patch area is
`(patch_size * n_merge)^2` pixels per token.

| Type string(s) | Enum(s) | `n_merge` (default; key) | Unset side defaults to | Family rule |
| --- | --- | --- | --- | --- |
| `idefics3` | `IDEFICS3` | 1; `clip.vision.projector.scale_factor` | nothing (pixels stay -1) | A minimum alone is rejected (max -1 < min); a maximum alone, or both, works |
| `lightonocr` | `LIGHTONOCR` | 1; `clip.vision.spatial_merge_size` | nothing | same as `idefics3` |
| `lfm2`, `d1omni_v` | `LFM2`, `D1OMNI_V` | 1; scale_factor | 64 / 256 tokens | |
| `pixtral` | `PIXTRAL` | 1; spatial_merge_size | 8 / 1024 tokens; with `clip.vision.preproc_image_size` > 0: 0 / `ceil(size / (patch_size * n_merge))^2` | |
| `kimivl` | `KIMIVL` | 1; scale_factor | 8 / 1024 | |
| `kimik25`, `kimik31` | `KIMIK25`, `KIMIK31` | 1; scale_factor | 2 / 4096 | Ignored when both `clip.vision.image_min_pixels` and `image_max_pixels` are > 0 |
| `deepseek4v` | `DEEPSEEK4V` | required scale_factor | min: required `image_min_pixels`; max: 384 | A maximum below 16 is raised to 16; a minimum above the maximum is lowered to it. Both are refused |
| `deepseek41v` | `DEEPSEEK41V` | required scale_factor | min: required `image_min_pixels`; max: 1024 | same as `deepseek4v` |
| `gemma4v`, `gemma4uv` | `GEMMA4V`, `GEMMA4UV` | 3; scale_factor | 70 / 1120 | llamadart keeps the legacy probe's cap: maximum <= 1120 |
| `qwen2vl_merger`, `qwen2.5vl_merger`, `qwen2.5o`, `qwen3vl_merger`, `ling3vl` | `QWEN2VL`, `QWEN25VL`, `QWEN3VL`, `LING3VL` | 2; spatial_merge_size, must be 2 | the metadata pixel key of that side if present, else 8 / 4096 | |
| `sensenova_u1` | `SENSENOVA_U1` | 2; spatial_merge_size, must be 2 | 16 / 4096 (the metadata it reads first is overwritten) | |
| `lfm3vl` | `LFM3VL` | required spatial_merge_size, must be 2 | `image_min_pixels / area` / `min(4096, image_max_pixels / area)`, both keys required | |
| `minimax_m3` | `MINIMAX_M3` | 2; spatial_merge_size | 8 / 576 | |
| `inkling2v` | `INKLING2V` | required spatial_merge_size | 1 / 4096 | |
| `muse-glimmer` (hyphen) | `MUSE_GLIMMER` | 2; spatial_merge_size | 1 / 4096 | |
| `youtuvl` | `YOUTUVL` | 2; spatial_merge_size | 1 / 62500 | |
| `glm4v` | `GLM4V` | 2; spatial_merge_size | 8 / 4096 | |
| `glm5v` | `GLM5V` | 2; spatial_merge_size | the required metadata pixel keys | |
| `hunyuanvl` | `HUNYUANVL` | 2, fixed when the limits are set | the metadata pixel key of that side if present, else 256 / 16384 | A requested side whose metadata key exists is ignored (the key is read after the custom value). The probe also refuses `spatial_merge_size != 2`, which upstream reads only after it set the limits |
| `hy_v4_flash` | `HY_V4_FLASH` | 2; spatial_merge_size | the metadata pixel key of that side if present, else 4 / 4096 | A requested side whose metadata key exists is ignored |
| every other type | | | | never reads the custom fields |

The native test compares the probe with mtmd's hyperparameter loader using
metadata-only GGUFs. It also walks the upstream projector catalog so a pin
change that adds or drops an observable budget-aware type triggers a review.
