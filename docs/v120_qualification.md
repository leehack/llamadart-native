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

## Android Vulkan device qualification

**Native Vulkan is unsupported on the tested proprietary Qualcomm and
Imagination drivers. llamadart refuses them.** The published v1.1.1-6 bundle
reproduces both failures on the same devices and driver builds. The v1.2.0
Vulkan smoke passed on Mali-G715.

DDP session `session-2015aaeb-abf6-40d0-a927-836e1bfa2c9c` ran once per
device on 2026-12-19 UTC. The runtime was built from owner commit
`de3dde7a737f2729708b4d7206504285779a2563` with Android NDK r28c, API 28.

| DDP device and job | GPU and driver | Vulkan correctness |
| --- | --- | --- |
| Galaxy S24 `sc-51e-36`, `job-000` | Adreno 750, Vulkan 1.3.128, `0x802fa027`, build `c81b28e1a5` | **Fail.** stories15M matched all 16 CPU tokens. Qwen loaded its context and offloaded 29/29 layers, then prefill failed with `mul_mat_vec_q4_k_f32_f32: vk::Device::createComputePipeline: ErrorUnknown` in both probe processes. CPU produced 12 tokens beginning with “Paris.” |
| Pixel 9 Pro `caiman-35`, `job-001` | Mali-G715, Vulkan 1.3.283, `0x0cc00000`, `v1.r51p0-00eac0.4f946ec15fb242f57c674e5b8dda1435` | **Pass by raw receipts.** GPU offload was 7/7 layers for stories15M and 29/29 for Qwen. All 16 and 12 greedy tokens matched CPU. Scoring under the CPU token history also matched all 28 token positions. |
| Pixel 10 `frankel-36`, `job-002` | PowerVR D-Series DXT-48-1536 MC1, Vulkan 1.4.303, `0x0067ab5a`, `25.1@6794074` | **Fail.** Both models loaded and generated with full offload. Under the CPU token history, stories15M differed at 16/16 positions and Qwen at 11/12. Qwen emitted unrelated multilingual fragments where the CPU emitted “Paris.” |

The DDP shell reported a false missing-offload assertion on all three jobs.
Each raw Vulkan log contains the full layer count, the patch 0013 marker
`Android Vulkan integer-dot disabled`, and `int dot: 0`. Regrading those
logs and the token receipts on the host confirms the Mali pass and both
driver failures. No device lost or validation errors appear in the logs.
The stock device loader exposed no validation layer on any of the three rows.

| Driver extension / feature | Adreno 750 | Mali-G715 | PowerVR DXT |
| --- | --- | --- | --- |
| `VK_KHR_shader_integer_dot_product` | Reports feature, disabled by runtime | Reports feature, disabled by runtime | Reports feature, disabled by runtime |
| `VK_KHR_cooperative_matrix` | Absent | Reports feature and runtime selected `KHR_coopmat` | Absent |
| `VK_KHR_shader_bfloat16`, `VK_NV_cooperative_matrix2`, `VK_EXT_shader_ocp_microscaling_types` | Absent | Absent | Absent |
| `VK_VALVE_shader_mixed_float_dot_product`, `VK_EXT_shader_float8` | Absent | Absent | Absent |

The local `lane355-v120-android-vulkan` evidence directory retains the DDP receipt,
build and submission commands, complete `caps.log` extension lists (132, 147,
and 148 entries), device logcat, wrapper logs, generated text, and per-token
CPU and Vulkan receipts. Each device's runtime library digests matched the
local build. The runtime tarball SHA-256 was
`4eb9ced3829f7e5373ca928e5833d6d532ce5c2130f5f0a98235faa30c6ca347`.

Reproduce the build with `python3 tools/build.py android --abi arm64-v8a
--backend vulkan --jobs 4` and run `lane355-submit.sh` from the evidence directory.
Its probe uses separate CPU and Vulkan processes, automatic flash attention,
four CPU threads, context 512, and greedy sampling (temperature 0). The
stories15M F32 prompt was `Once upon a time` for 16 tokens. The Qwen3-0.6B
Q4_K_M prompt was `The capital of France is` for 12 tokens. The model digests are SHA-256.

- stories15M: `61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a`
- Qwen3-0.6B Q4_K_M: `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`

### Published baseline

DDP session `session-b277858e-608e-4a49-9b55-d6ee4fc6b692` reran the same
fixtures and prompts on the same device IDs and driver builds. It used the
published v1.1.1-6 Android arm64 archive with SHA-256
`f50473d83ec00d90841e2ee3ea14e9c06dbb43800ce284d50362ad3ea6c86fe4`.
Each loaded library matched the published bytes. The probe omitted OpenCL
from its Vulkan test directory and used the baseline API headers.

| Device | v1.1.1-6 (glslc 2023.8) | v1.2.0 (Shaderc v2026.4) |
| --- | --- | --- |
| Galaxy S24 `sc-51e-36` | Stories 16/16 match. Qwen fails at `mul_mat_vec_q4_k_f32_f32` pipeline creation with `ErrorUnknown`. | Same result on both fixtures. |
| Pixel 10 `frankel-36` | Both models fully offload and emit incorrect text. Teacher-forced mismatches are 16/16 for Stories and 12/12 for Qwen. | The same correctness failures, with mismatches at 16/16 and 11/12. |

### Hosted v1.2.0 Android arm64

The [published arm64 archive](https://github.com/leehack/llamadart-native/releases/tag/v1.2.0)
reproduced the local-build Mali pass and both proprietary driver failures
on 2026-12-19 UTC. The archive SHA-256 matched `assets.json` and `SHA256SUMS`
before staging:
`ec50a9d36f7f172c6a88f718b53c9c07618f700471d21857ef65b3d7e19f4e3d`.
Every device reported matching input and library digests. The SHA-256 of
`libggml-vulkan.so` was
`39a01e4c9ead64850dcff2600b3a0c810c3bf2dde9160ee5d50b3d7af2124a1a`.

| DDP device and job | GPU and driver | Hosted Vulkan result |
| --- | --- | --- |
| Pixel 9 Pro `caiman-35`, `job-000` | Mali-G715, Vulkan 1.3.283, `0x0cc00000`, `v1.r51p0-00eac0.4f946ec15fb242f57c674e5b8dda1435` | Stories and Qwen matched CPU for all 16 and 12 greedy tokens and all 28 positions scored under CPU history. Offload was 7/7 and 29/29 layers. |
| Galaxy S24 `sc-51e-36`, `job-000` | Adreno 750, Vulkan 1.3.128, `0x802fa027`, build `c81b28e1a5` | Stories matched CPU at 16/16 positions. Qwen offloaded 29/29 layers and failed before prefill completed in both probes with `mul_mat_vec_q4_k_f32_f32: vk::Device::createComputePipeline: ErrorUnknown`. |
| Pixel 10 `frankel-36`, `job-001` | PowerVR D-Series DXT-48-1536 MC1, Vulkan 1.4.303, `0x0067ab5a`, `25.1@6794074` | Both models fully offloaded and emitted incorrect text. Under CPU history, Stories differed at 16/16 positions and Qwen at 10/12 (11/12 in the local build). Qwen emitted invalid UTF-8. |

Each device ran once with the same probe binaries, prompts and GGUF
digests as the local-build run above. The Vulkan probe selected `Vulkan0`
and the CPU-only process used the hosted libraries with Vulkan and OpenCL
modules omitted from its library directory. On the Pixel 9 Pro the loader
selected `libggml-cpu-android_armv9.0_1.so` (SHA-256
`3190d158d558bd5bf339e10d9ab5e7d7bbb7ad35c00047d42526d2660c35bafb`).
Stories generated a readable continuation and Qwen began with “Paris.”
Both matched the earlier CPU token receipts. Each Vulkan startup logged
`Android Vulkan integer-dot disabled` and `int dot: 0`. The Mali job's DDP
failure came from the wrapper's false missing-offload assertion. The raw
logs show full offload, all six probe processes exited zero, and both token
comparisons passed.

From the local evidence directory `lane355h-hosted-smoke.FCq5XD`, download
the three release assets with
`GH_HOST=github.com gh release download v1.2.0 -R leehack/llamadart-native -p llamadart-native-android-arm64-v1.2.0.tar.gz -p assets.json -p SHA256SUMS`
and check the archive with
`grep '  llamadart-native-android-arm64-v1.2.0.tar.gz$' SHA256SUMS | shasum -a 256 -c`,
cross-checking the digest against `assets.json`. The submission receipts are:

| Command | DDP session |
| --- | --- |
| `bash lane355h-submit.sh mali caiman-35` | `session-c97b9ab3-b941-4045-bd2a-c3452bba2a43` |
| `bash lane355h-submit.sh other sc-51e-36,frankel-36` | `session-be777053-0679-4aef-810d-95dd756b520f` |

The submission script uses Device Run's `android-executable` with
`--location=global --executable-timeout=12m --flaky-test-attempts=1`.
`lane355h-collect.sh` retrieves each session's logs and token receipts.
`lane355h-grade.py` compares device hashes, token IDs and driver logs.

### Two-thread rerun

DDP session `session-fcdc60b0-f09f-465a-9d9c-010b9d2c7683` repeated the
published v1.2.0 Android arm64 run on 2026-12-20 with two decode threads and
two batch threads. It used the same archive, fixtures, prompts, context
size and driver builds as the hosted run above. Device-reported hashes
matched the staged inputs and extracted libraries. The CPU and Vulkan
processes generated greedily.
A separate Vulkan process checked the next token at each step while feeding
the CPU's tokens. Both successful and failing Vulkan runs logged full layer
offload. DDP billed 180 physical-device seconds across the three jobs.

| Device and job | Stories15M F32 | Qwen3-0.6B Q4_K_M |
| --- | --- | --- |
| Galaxy S24 `sc-51e-36`, `job-000` | All 16 tokens match, including under CPU history. | Prefill fails in both Vulkan processes at `mul_mat_vec_q4_k_f32_f32` with `vk::Device::createComputePipeline: ErrorUnknown`. CPU emits all 12 tokens. |
| Pixel 9 Pro `caiman-35`, `job-001` | All 16 tokens match, including under CPU history. | All 12 tokens match, including under CPU history. |
| Pixel 10 `frankel-36`, `job-002` | Greedy and CPU-history output differ at all 16 positions. | Greedy output differs at all 12 positions. CPU-history predictions differ at 10 of 12 positions. |

Retain both proprietary-driver refusals in llamadart. The S24 reproduces
the Q4_K pipeline failure. Its F32 pass covers one fixture, and
[llamadart #2348](https://github.com/leehack/llamadart/issues/2348) documents
the wider Qualcomm failure history. PowerVR diverges on both all-F32
weights and the Q4_K_M fixture with mixed F32, Q4_K and Q6_K tensors. These
PowerVR receipts establish incorrect output without isolating a kernel.

All three drivers reported integer dot, and the Android runtime disabled
it. Mali again selected KHR cooperative matrices. Bfloat16, cooperative
matrix 2, OCP microscaling, mixed float dot and float8 remain open in
[#355](https://github.com/leehack/llamadart-native/issues/355). Each needs
a driver exposing the feature and a CPU-parity fixture that exercises its
shader path. The three tested driver builds expose none of those features.

### Adreno shader capture

Diagnostic DDP session `session-eb32bb62-0f8b-4df5-8231-f049853467e8`
reproduced the original S24 error with a logging-only Vulkan module. It
captured the shared-memory reduction variant of `mul_mat_vec_q4_k_f32_f32`,
entry point `main`, with specialization IDs `0=64`, `1=2`, `2=1`.
Grid divisors were `2,1,1`, with five bindings and 52 push-constant bytes.
The pipeline had no shader-stage flags or required subgroup size.

`spirv-dis` showed the same opcode set and capabilities in Shaderc v2026.4
output and the corresponding optimized Ubuntu glslc 2023.8 output:
`Shader`, `Int8`, `StorageBuffer16BitAccess`, and `StorageBuffer8BitAccess`.
Neither compiler output declares an extension. glslc 2023.8 produced identical
shared-memory shader bytes from both upstream commits. Those bytes are in the
published baseline ELF. Before submitting the v1.2.0 shader, ggml added
`SPV_KHR_float_controls`, capability `RoundingModeRTE`, and execution mode
`RoundingModeRTE 16` because the driver reports FP16 rounding support.
v1.1.1 already has that runtime insertion. The capture does not identify a
new Shaderc instruction or extension as the cause. The comparison compiled
the relevant v1.2.0 shaders with old glslc and did not rebuild or run the
complete v1.2.0 runtime with that compiler.

### llamadart driver admission

On llamadart `main` at `4d5f1affaa0bc75de15c27cd65872ed5f552da3e`, the
Android GPU admission check matches Qualcomm vendor `0x5143` with the
`Adreno (TM) ` prefix and Imagination vendor `0x1010` with the `PowerVR`
prefix. Both tested devices match regardless of driver build. Explicit GPU
requests throw and automatic requests exclude all GPUs and fall back to CPU.
A selected non-Vulkan GPU can still serve an explicit non-Vulkan load.
The policy depends on available, matching Vulkan probe facts and does not
govern direct native callers or Mesa Turnip.
[Driver predicates](https://github.com/leehack/llamadart/blob/4d5f1affaa0bc75de15c27cd65872ed5f552da3e/lib/src/backends/llama_cpp/vulkan_device_probe.dart#L57-L70),
[device admission](https://github.com/leehack/llamadart/blob/4d5f1affaa0bc75de15c27cd65872ed5f552da3e/lib/src/backends/llama_cpp/load_device_selection.dart#L309-L347),
[load fallback](https://github.com/leehack/llamadart/blob/4d5f1affaa0bc75de15c27cd65872ed5f552da3e/lib/src/backends/llama_cpp/llama_cpp_service.dart#L2147-L2167).

## Automatic Flash Attention fallback

See [the patch 0014 hardware qualification](v120_1_wrapper_rebuild.md#hardware-qualification)
for the published `v1.2.0` vs `v1.2.0-2` device results, including
greedy parity, cache allocation, throughput and state compatibility.

## Pending qualification

Use exact candidate bundles for device correctness and cold and warm
startup comparisons. CPU Flash Attention on ARM, Metal, CUDA, OpenVINO NPU
and Hexagon device results require their own controls.
Inspect package checksums, manifests, sidecar pairs, and Apple SwiftPM and
privacy assets before publishing. Dart bindings and Web adoption have
separate qualification.
