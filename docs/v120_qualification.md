# llama.cpp v1.2.0 native qualification

[Native #351](https://github.com/leehack/llamadart-native/issues/351)
tracks the exact stable candidate,
`7b923e60af99239b876f33c192b736623ab573cf`, 391 upstream commits after
`1579b02545274244eb159d204218d8dfab37baf0` (v1.1.1).

## ABI and compatibility

| Surface | Change from v1.1.1 |
| --- | --- |
| MTMD | `mtmd_helper_video_init_params` 40 → 48 bytes, with `no_pixel_aspect` at 40. `mtmd_helper_init_opt` 40 → 56 bytes, with `audio_resample_sinc` at 48. `mtmd_helper_video_stream_info` 20 → 28 bytes, with the stored dimensions at 20 and 24. The by-value helpers need regenerated consumer bindings and exact-source runtime admission before the first struct call. |
| llama / ggml | Adds `llama_model_n_layer_swa`, `GGML_TYPE_PTQ1_0` (143), `GGML_FTYPE_MOSTLY_PTQ1_0` (129) and `LLAMA_FTYPE_MOSTLY_PTQ1_0` (143). The range of `ggml_type` grows to 144. The legacy `llama_batch` remains 56 bytes, with unchanged offsets. Token evaluation still uses `llama_process`, with upstream's deprecated calls retained for embedding batches. |
| Media | Wuffs replaces stb_image for PNG, JPEG, GIF, BMP, TGA and PNM. The existing buffer-decoding test checks pixels through the linked MTMD library. `MTMD_GEN_AUDIO_TYPE_REVERB` is 15. Model-specific validation remains in the linked issues in #351. |
| RPC | Protocol 12.0.0 replaces 11.0.0. Use matching peers where RPC is built. |
| OpenVINO | Refreshed the abort inventory. The three new sites are the rejected compile-memory-spill override, Windows-only restoration of decommitted weights, and restoration after a GPU weight eviction hint. The sidecar admits Linux CPU and NPU. |
| Hexagon | The PR builds the host and all five DSP skeletons and pairs the eight-file sidecar with its own Android Vulkan core. Host startup rollback remains covered with stubbed FastRPC. |

## Vulkan

The Vulkan-Hpp and C headers use the existing submodule with commit
`e3b1eec08173d6b825cd3ac88c885a63b621504a` (v1.4.357). Its GitHub
commit archive has SHA-256
`f492279345cbc10708b64fcd432b3ff6c8246a5837c4db2b649abba00cf82208`.
The previous pin lacks the mixed float-dot and microscaling structures used
by this upstream. Android uses its existing NDK 28c API-28 loader stub,
Linux uses the system loader, and Windows uses the existing SDK loader
import library. Vulkan initialization and extension discovery retain the
upstream 1.2 minimum. The Android carry disables integer-dot negotiation
and pipeline registration. Its arm64 ELF imports only
`vkCmdCopyBuffer`, `vkGetDeviceProcAddr`, `vkGetInstanceProcAddr` and
`vkGetPhysicalDeviceFeatures2` from the existing loader. The Linux x64
artifact lane starts the extracted Vulkan module on Ubuntu 24.04 Mesa
with the system loader.

llama.cpp's nested Shaderc build uses FetchContent and checks SHA-256 for
its Shaderc v2026.4 commit `b64fd42c4a2a9d501c47aca5d3571f7673a5e9cc`
and the three exact dependencies in
`ggml/src/ggml-vulkan/cmake/shaderc/sources.json`. Shaderc stays static
inside the Vulkan module.

## Carries

Carry 0008 needed a context rebase at the matmul result store after
upstream added BF16 destinations. Planning, activation packing and the
matmul chunk still agree on the F16 path, and upstream keeps ownership of
the BF16 result conversion. The other eight existing entries apply strictly.
Carry 0013 preserves the Android Vulkan guard from #244. No carry retired.

## Android arm64 ISA

The v1.2.0 ARM repack changes compile Q5_K × Q8_K kernels only with SVE
and DOTPROD, and the compute route also requires SVE I8MM. KleidiAI
remains v1.32.0. Its changed dispatch condition requires F32 output for
quantized × F32 matmul and leaves ISA admission unchanged.

The NDK 28c, API-28 `android_armv8.2_2` module
(SHA-256 `5fd5413acebe75ea7d5e2c36673b90671bf12b4de1e7867fd284414be34d20b0`)
contained 276,209 instructions and 3,130 SVE/SME instructions, all in the
same 22 previously reviewed ELF function ranges. The hosted compiled
dispatch gate additionally checks non-SVE and SVE256 CPU profiles.

## Pending qualification

Use exact candidate bundles for device correctness and cold and warm
startup comparisons. Android Vulkan, CPU Flash Attention on ARM, Metal,
CUDA, OpenVINO NPU and Hexagon device results require their own controls.
Inspect package checksums, manifests, sidecar pairs, and Apple SwiftPM and
privacy assets before publishing. Dart bindings and Web adoption have
separate qualification.
