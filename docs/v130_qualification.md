# llama.cpp v1.3.0 native qualification

[Native #391](https://github.com/leehack/llamadart-native/issues/391)
tracks the exact stable candidate,
`f1abd29bce8675f9c57a8d970e8a520b37f87b2a`, 497 upstream commits after
`7b923e60af99239b876f33c192b736623ab573cf` (v1.2.0).

## ABI and compatibility

| Surface | Change from v1.2.0 |
| --- | --- |
| llama | `llama_context_params` 176 → 200 bytes. `type_act` (112), `moe_cache_host_size` (136) and `kv_offload_dir` (144) are new and default to F32, 0 and null. `moe_cache_size` moves to 120, `moe_cache_cpu_share` to 128, `abort_callback` to 152, `samplers` to 176 and `ctx_other` to 192. It is passed by value, so consumers need regenerated bindings and exact-source admission before the first struct call. `llama_model_quantize_params` 136 → 144 bytes. `llama_model_params` and `llama_batch` are unchanged. Adds `llama_model_n_embd_nextn`. |
| MTMD | Existing by-value structs are unchanged. Adds `mtmd_batch_clear`, `mtmd_batch_transfer_output`, `mtmd_helper_decode_batch_chunk` and `MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER` (4). |
| Image budgets | `muse-glimmer-1.5` honors custom limits with the defaults of `muse-glimmer`. `granite_docling_v2` and `minicpmo5_5` ignore them. |
| ggml / RPC | `ggml_type` range (144), op count (101) and RPC protocol 12.0.0 are unchanged. |
| State | The session (11) and sequence (4) versions are unchanged, but the build identity differs, so consumers must refuse state saved by another build. |
| OpenVINO | All 29 abort sites map one to one to v1.2.0 sites with the same reachability. The setting types are unchanged. |
| Hexagon | Upstream requires NDK major 29. |

## Carried patches

0013 is rebased. 0014 is removed: upstream
[#26460](https://github.com/ggml-org/llama.cpp/pull/26460) recreates the KV
cache when automatic Flash Attention is declined, and
`llamadart_auto_fa_kv_layout_test` passes without the patch. 0020 and 0021 are
new, see below. The others apply unchanged.

## Vulkan

Since [#27183](https://github.com/ggml-org/llama.cpp/pull/27183) a wait on a
lost device returns normally, and the caller could read stale logits. With
0020 and 0021 all 49 cases of `tests/test_vulkan_device_lost.py` pass on
lavapipe, and removing any one of their three checks fails at least one case. Details are in the
[patch notes](../patches/llama.cpp/README.md#reporting-a-vulkan-device-loss-to-callers).

Vulkan-Headers, Shaderc and its dependencies keep their v1.2.0 pins. Android
still excludes integer-dot pipelines, and the driver restrictions of the
[v1.2.0 qualification](v120_qualification.md#android-vulkan-device-qualification)
stay until the devices are tested again.

## Android arm64 ISA

KleidiAI (v1.32.0), its ggml callers, CPU feature detection and the repack
selection are unchanged. The new SVE code (Q8_0 dot product, Q4_K 8x8
matrix-vector kernel and soft-max) is compiled only where the target enables
SVE, so the non-SVE modules keep the 22 reviewed function ranges.

## Local checks

All 243 CTest cases pass on macOS arm64 with Metal. In a Linux arm64 container
257 of 261 pass and one is skipped. The locale case and the two build identity
cases need a German locale and a git checkout, which the container lacks.

## Packaged release qualification

All rows ran the prepared bytes of native release run
[53149571987](https://github.com/leehack/llamadart-native/actions/runs/53149571987)
against published `v1.2.0-8` on the same host or device model. "Same tokens"
means identical greedy token IDs in both releases.

### Desktop

| Check | Apple M4 Max, CPU and Metal | Linux x64, NVIDIA L4 (driver 580.196.11), CPU, CUDA and Vulkan |
| --- | --- | --- |
| Qwen3 0.6B and Qwen3.5 0.8B | Same tokens, all layers offloaded on Metal | Same tokens with Flash Attention auto, off and on, all layers offloaded |
| State save and restore | Continuation matched on both backends | Vulkan width-36 fallback restored between auto and off |
| MTP (Qwen3.5 4B) | 4/4 drafts accepted, as before | 4/4 drafts accepted on all three backends |
| Media and decisions | Gemma 4 image, Qwen3-TTS and the decision API matched | Not run |
| MoE (OLMoE) | Not run | Same tokens per backend |
| Exit during a decode | Exited zero | Exited zero on CUDA and Vulkan |
| Injected Vulkan device loss | N/A | 49/49 cases on lavapipe, 6/6 on the L4 |

The XCFramework slices, minimum OS versions and privacy manifests were also
checked. Windows, Linux arm64, HIP, OpenVINO and a physical iOS device were not
run on hardware.

### Android

| Device | Result | Decode tok/s, v1.2.0-8 → v1.3.0 |
| --- | --- | --- |
| Pixel 9 Pro, CPU | Same tokens | Stories15M 66.2 → 54.6 (varied between runs), Qwen3 37.8 → 41.1 |
| Pixel 9 Pro, Mali-G715 Vulkan r51p0 | Same tokens, **slower**, see below | Stories15M 61.7 → 23.6, Qwen3 21.7 → 11.3 (12 to 16 tokens) |
| Galaxy Tab S9, Adreno 740 OpenCL, Flash Attention auto | Same tokens, state restored | Qwen3 20.0 → 19.0, Qwen3.5 29.6 → 26.5 |
| Galaxy S24 (SM8650), Hexagon v75 | Same tokens, all layers on HTP0 | Qwen3.5 73.1 → 74.2 |
| Galaxy S25 (SM8750), Hexagon v79 | Same tokens, all layers on HTP0 | Qwen3.5 86.3 → 87.3 |

With Flash Attention on, the Tab S9 decoded Qwen3 at 2.9 → 19.0 tok/s and
Qwen3.5 at 13.2 → 26.7 tok/s. The Adreno 750 OpenCL and Vulkan refusals still
hold on the S24. Pixel 11 was not run.

## Known slowdown: Mali-G715 Vulkan

The maintainer accepted this on 2027-01-01 instead of carrying a patch: Vulkan
on Android is opt-in and experimental, and the CPU was faster in the same test.

| Qwen3 0.6B Q4_K_M, Pixel 9 Pro | v1.2.0-8 | v1.3.0 |
| --- | ---: | ---: |
| First token | 1.4 s | 2.4 s |
| Second token | 0.14 s | 0.60 s |
| Each later token | 57 ms | 63 ms |

Two upstream changes cause it. The carried patches and NDK r29 do not.

- [#33412](https://github.com/ggml-org/llama.cpp/pull/33412) compiles fused
  shaders while the model runs. The cost returns with every process start and
  can recur when a prompt needs a new shader.
- [#35859](https://github.com/ggml-org/llama.cpp/pull/35859) changed the
  matrix-vector shaders. It slows every Qwen3 token.

`GGML_VK_DISABLE_CODEGEN=1`, set before the Vulkan backend loads, removed the
compile pause. Warm Qwen3 tokens took about 2 ms longer with it. Any value turns
it on, including `0`, and it applies to every Vulkan device in the process.
Other Mali devices were not measured. Repeat both measurements at the next
llama.cpp update.
