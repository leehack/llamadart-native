# llama.cpp v1.1.1 native qualification

Tracks [native #270](https://github.com/leehack/llamadart-native/issues/270).
The candidate uses the dereferenced upstream v1.1.1 tag
(`1579b02545274244eb159d204218d8dfab37baf0`). Its predecessor is v1.1.0
(`171527522610996f5f0acf12334e185156ca8f44`), shipped as native v1.1.0-6.
The device and consumer results below cover the published native rebuild
[`v1.1.1-4`](https://github.com/leehack/llamadart-native/releases/tag/v1.1.1-4).

## ABI and sidecars

| Surface | Candidate contract |
| --- | --- |
| llama and MTMD | `llama.h`, `mtmd.h` and `mtmd-helper.h` are byte-identical. The by-value size and offset canaries still pass. The ABI test admits only the candidate for these layouts and rejects the predecessor before calling either defaults function. |
| ggml 1.2.0 | Adds `ggml_needs_scale`, `ggml_mul_mat_ext`, `ggml_mul_mat_id_ext`, `ggml_flash_attn_ext_set_sinks`, `ggml_flash_attn_ext_set_bias`, the graph preprocess function-pointer typedef and `GGML_INTERNAL_OP_PARAMS`. The three legacy flash-attention helpers stay exported with deprecations. `GGML_OP_COUNT` stays 101 and the internal backend interface layouts are unchanged. |
| Optional RPC | Wire protocol moves from 10.0.2 to 11.0.0. Match peer versions before use. |
| C++ decision API | Upstream replaces the order/group setters with pool span, per-span type, per-span embeddings and attention scope. These methods are outside the owner wrapper and consumer's generated bindings. The consumer constructs its Laya head with the existing ggml graph APIs. See [llama.cpp #33305](https://github.com/ggml-org/llama.cpp/pull/33305). |
| OpenVINO | The [Linux x64 sidecar](openvino_sidecar.md) uses SDK 2026.5 with the same flat layout. The 26-site abort inventory covers the moved checks and two newly introduced checks. The owner refuses the KV slice override. Host-weight restoration can abort only after GPU-only weight release, outside the admitted CPU and NPU routes. |
| Hexagon | The [prepared Android arm64 sidecar](android_hexagon.md) rebuilds the host and all five DSP targets from the new source. Its paired archive contains eight files and binds the Vulkan core's identity and SHA-256. The host startup tests use stubbed FastRPC. |

## Carried patch review

All seven entries in [the series](../patches/llama.cpp/series.json) apply
strictly. Retain the Vulkan buffer-address guard (0002), FP16 accumulation
fixes (0005 and 0006), fit log scope (0007) and Hexagon startup rollback
(0010). The upstream Hexagon release path still aborts on a failing
`htp_iface_stop` or `dspqueue_close`. The four startup controls pass on
macOS arm64 with the refreshed host source.

**0008.** The graph planner, activation packer and blocked matmul chunk still
agree on F16 for eligible F16 weights and F32 activations on ARM FP16 targets.
The original-input llamafile path cannot bypass the conversion. The
packed-input llamafile and generic chunk paths consume the same F16 layout.
The tiled path restricts itself to quantized types. F32 activations pass the
new packing assertion, while BF16 activations retain upstream conversion and
convolution helper calls retain their original F32 path. Extended matmul
scaling consumes the F32 result after the tiled, llamafile or fallback work.
The unscaled path exits the scaling helper before synchronizing.

**0009.** The one-chunk flash attention path selects the F16 Q converter and
F16 K×Q kernel together. The conversion still precedes the key-row loop,
including the new indexed-row path. The row selection and attention bias
change which key rows and logits are used without changing their packing. The
tiled attention path and non-F16 keys use their upstream paths.

The FP16 dot and residual-kernel tests pass, including rows for extended
matmul scaling on both 0008 routes, BF16 queries and the indexed flash
attention bias on the 0009 route. Published `v1.1.1-1` met the [#192 throughput
gate](native192_arm_fp16_f16_route.md#published-throughput-gate) on both t2a
hosts, c4a and the c3 x64 control.

## Known Vulkan issue

Upstream reports a 10–19% prompt-processing loss on the Radeon 780M
(RDNA3 iGPU, RADV) after the cooperative-matrix MMQ shader change. Token
generation in the reported runs was stable. The candidate ships the upstream
shaders. The maintainer accepted the known issue for v1.1.1 on 2026-12-04.
No local RDNA3 device result is available. See [the upstream
report](https://github.com/ggml-org/llama.cpp/issues/33625) and [the proposed
fix](https://github.com/ggml-org/llama.cpp/pull/33651).

## Validation and release gates

The macOS arm64 CPU build passed 123 CTests, including ABI admission, FP16
kernels, strict grammar, startup rollback, exit teardown, TTS, state and
speculative fixture controls. Export validation found all 126 required
symbols with no `__cxa_atexit` import. The [Android ISA
audit](v111_android_isa_qualification.md) covers the compiled non-SVE module.

The Android Vulkan integer-dot guard from
[#244](https://github.com/leehack/llamadart-native/issues/244) still applies:
v1.1.1 disables Qualcomm subgroup arithmetic but not integer dot product, and
[ggml-org/llama.cpp#30821](https://github.com/ggml-org/llama.cpp/pull/30821)
is still open. Android Vulkan builds use Ubuntu 24.04 `glslc` 2023.8, which
must report `GL_KHR_cooperative_matrix` and not `GL_EXT_integer_dot_product`;
`tools/validate_android_artifacts.py` rejects a `libggml-vulkan.so` that
contains integer-dot pipelines. The release, wrapper and Hexagon PR lanes all
run both checks.

## Published v1.1.1-4 results

The 2026-12-12 runs used published archives with matching SHA-256s. The
desktop consumer was llamadart `9616b36a7`. The pack scores below are case
results. Their reports flagged incomplete portable-bundle provenance.

| Host | Row | Result |
| --- | --- | --- |
| macOS M4 Max | Laya F16 on CPU and Metal | PASS. Real-model parity and decision packs, 8/8 each. |
| macOS M4 Max | Metal chat and Gemma 4 | PASS. Qwen3.5-0.8B Q4_0 and Gemma 4 E2B Q4_K_S, 20/20 each. |
| macOS M4 Max | Default consumer AOT | PASS with Qwen2.5-1.5B Q4_K_M. |
| macOS M4 Max | Qwen4-35B-A3B Q4_K_M logits | PASS. Metal was bit-identical to unpatched upstream. CPU was bit-identical to upstream with the carried patches and release flags. Unpatched CPU diverged. |
| Linux NVIDIA L4 | CUDA decision, chat and Gemma 4 packs | PASS. 8/8, 20/20 and 20/20 with full offload. NVML peaks were 1188, 1284 and 2164 MiB. |
| Linux NVIDIA L4 | Vulkan A/B, Qwen3.5 and Gemma 4 | PASS. Logits bit-identical to v1.1.0-6, throughput within 2%, and the same 32 tokens as CUDA. |
| Linux x64 | OpenVINO 2026.5 sidecar | PASS. CPU contract 14/14 and NPU probe returned `NO_DEVICE` without an abort on a host without an NPU. |
| Linux ARM64 c4a and t2a | Load and parity, Qwen2.5-0.5B Q6_K and Qwen3.5-0.8B Q4_0 | PASS. Baseline and optimized logits each matched their v1.1.0-6 control bit for bit. |
| Linux ARM64 c4a and t2a, macOS M4 Max CPU and Metal | Clef-Flash Q4_K_M load and prompt decode | PASS. v1.1.0-6 aborted on Linux ARM64. |
| Linux ARM64 c4a and t2a, macOS M4 Max | Clef-Flash Q4_K_M one-token batch | FAIL. Decode aborts upstream and on the release build. `LlamaEngine.embed("a")` also aborts on macOS. [llamadart #3148](https://github.com/leehack/llamadart/issues/3148) tracks the consumer guard. |
| Windows Server 2022, NVIDIA L4 | Default consumer AOT and CUDA12 chat | PASS. The 12 distributed AOT DLLs matched the archive. Qwen3.5 CUDA chat passed 20/20 with 25/25 layers offloaded and matching loaded DLL hashes. |
| Android Galaxy S24 (Adreno 750) and S25 (Adreno 830), API 36 | Qwen3.5-0.8B Q4_K_M Vulkan and Q4_K matmul | FAIL. Both devices abort with pipeline `ErrorUnknown`. CPU references passed. |
| Android Galaxy S25 (Adreno 830), API 36 | Qwen3.5-0.8B Q4_0 Vulkan | FAIL. Silent wrong output, 0/32 and 0/288 teacher-forced matches. Q4_0 and Q8_0 matmul also failed. F16 matmul passed 401/401. Keep the Qualcomm Vulkan refusal. [Native #79](https://github.com/leehack/llamadart-native/issues/79). |
| Android Galaxy S24 (HTP v75) and S25 (HTP v79), API 36 | Hexagon shell smoke, Qwen3.5-0.8B Q4_0 | PASS. Both offloaded 25/25 layers and decoded 16 tokens, with 14–15/16 matches against CPU and no token-exact criterion. Missing DSP skeletons produced a typed load failure and a fresh process recovered on both devices. |

### Android PowerVR experiment

The [#250](https://github.com/leehack/llamadart-native/issues/250) rows used
experimental binaries at upstream `1579b025` with flash attention off. The
PowerVR consumer refusal stays in effect.

| Device | Result |
| --- | --- |
| Pixel 11 (Tensor G6) | FAIL lift gate. A real-submit fence plus subgroup size 32 or disabled cooperative matrix gave Qwen 29/32 matches against CPU (31 required) and Gemma 32/32. Gemma decoded at about 2.0 tok/s on GPU versus 3.4 on CPU. |
| Pixel 11 (Tensor G6) | FAIL CPU reference on 37 F16 matmul cases. KleidiAI's SME2 F16 path leaves later fourth-dimension batches unwritten. A CPU-only M4 Max reproduction clears with SME disabled. [Native #331](https://github.com/leehack/llamadart-native/issues/331). |
| Pixel 10 (Tensor G5) | FAIL lift gate. The older firmware failed matmul and add checks even with workarounds. On newer firmware, Qwen reached 31/32 with the fence but decoded at 6.5 tok/s on GPU versus 18.35 on CPU. Op results apply to the firmware tested. |

### NOT_RUN

| Row | Reason |
| --- | --- |
| Linux ARM64 SVE128 Q6_K × Q8_K GEMV | The released bundle ships ARMv8.0 and ARMv8.2 with DOTPROD and FP16. Neither module compiles the new SVE GEMV route. |
| Physical SVE256, Radeon 780M/RDNA3 RADV prefill and physical Intel NPU | No matching hardware in the run. NVIDIA Vulkan and the OpenVINO `NO_DEVICE` probe are controls. |
| Android Hexagon APK and patch 0010 queue-export rollback | Shell smoke only. The rollback trigger was unavailable. |
| Adreno 750 Q4_0 Qwen and F16/Q4_0/Q8_0 matmul | Outside the Qualcomm run plan. |
| Pixel 10 newer-firmware PowerVR ops and Gemma | The single ops session used older firmware. The model run covered Qwen. |
| PowerVR round 2 Mali control, Dart path and flash-attention abort | Conditional on clearing the earlier correctness gates. |
| iOS Metal and Android Mali/Adreno CPU | Prior results were not rerun in this session. |
| MiniCPM5 MoE and Amazon Ergo 8-GPU | Tracked in [#257](https://github.com/leehack/llamadart-native/issues/257) and [#268](https://github.com/leehack/llamadart-native/issues/268). |
