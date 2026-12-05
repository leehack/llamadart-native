# llama.cpp v1.1.1 native candidate

Tracks [native #270](https://github.com/leehack/llamadart-native/issues/270).
The candidate uses the dereferenced upstream v1.1.1 tag
(`1579b02545274244eb159d204218d8dfab37baf0`). Its predecessor is v1.1.0
(`171527522610996f5f0acf12334e185156ca8f44`), shipped as native v1.1.0-6.
The native stable tag will be v1.1.1 after artifact qualification.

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
attention bias on the 0009 route. The [#192 throughput
qualification](native192_arm_fp16_f16_route.md) remains on t2a and c4a for
pp512 and tg128 with flash attention on and off, plus the x64 control.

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

Remaining qualification includes hosted CI at the draft head, Adreno and Mali
execution with release glslc, ARM throughput, CUDA/NVML parity, Metal parity,
the Windows consumer on prepared bytes, affected-family model parity, Intel NPU
and Hexagon device testing. Intel NPU and Android Hexagon remain experimental.
Record the model files, native bytes and device identities for each run.

The Android Vulkan integer-dot guard from
[#244](https://github.com/leehack/llamadart-native/issues/244) still applies:
v1.1.1 disables Qualcomm subgroup arithmetic but not integer dot product, and
[ggml-org/llama.cpp#30821](https://github.com/ggml-org/llama.cpp/pull/30821)
is still open. Android Vulkan builds use Ubuntu 24.04 `glslc` 2023.8, which
must report `GL_KHR_cooperative_matrix` and not `GL_EXT_integer_dot_product`;
`tools/validate_android_artifacts.py` rejects a `libggml-vulkan.so` that
contains integer-dot pipelines. The release, wrapper and Hexagon PR lanes all
run both checks.

After independent review and merge, prepare the release with
`publish_release=false` and `smoke_policy=required` so the run includes the
OpenVINO and Hexagon pair jobs. Qualify those exact bytes before invoking the
[prepared publication workflow](release_version_policy.md#publishing-a-qualified-preparation-without-rebuilding).
