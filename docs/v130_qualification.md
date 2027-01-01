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
lost device returns normally, and the caller could read stale logits. Without
0020 and 0021, 22 of 34 cases of `tests/test_vulkan_device_lost.py` fail on
lavapipe. With them all 46 pass, and removing any one of their three checks
fails at least one case. Details are in the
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

## Pending qualification

Before publication: packaged bundles from the prepared release, CPU, CUDA and
Vulkan on an NVIDIA L4, Android CPU and Vulkan on Mali, OpenCL on Adreno 740,
and Hexagon v75 and v79. Dart bindings and the Web bridge are qualified in
their own repositories.
