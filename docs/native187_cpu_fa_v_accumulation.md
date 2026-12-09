# CPU Flash Attention F16 V accumulation

## Shipped fix

The CPU one-chunk kernel accumulated the unnormalized weighted sum of F16 V
in binary16. Long contexts could overflow before normalization or lose small
increments while the sum stayed finite. Rescaling an infinite sum when the
running maximum changed could produce NaN. Upstream
[#29810](https://github.com/ggml-org/llama.cpp/pull/29810)
(`7f24aacde32af15559747050b7073e7dc34fe02e`) widens F16 V to F32 before
accumulating. The tiled kernel and split-KV reduction also use F32. The fix
shipped in owner releases from [v1.0.0](https://github.com/leehack/llamadart-native/releases/tag/v1.0.0)
through [v1.1.0-6](https://github.com/leehack/llamadart-native/releases/tag/v1.1.0-6).

In both tested releases, `llama-graph.cpp` casts F32 K and V to F16 when
constructing the Flash Attention op. The direct GGML F32 V graph tests a
different input type to the kernel. Disabling Flash Attention bypasses the
kernel at the model level.

## Published binary receipts

| Owner release | Owner commit | llama.cpp commit | Patch digest |
| --- | --- | --- | --- |
| v0.9.0 | `a604639131105c42a25a3e7384ca10314d385f80` | `cd959bae99ff4bed22bef2604f45241c09bbb8c8` | `a8d1888ef6c17dd9` |
| v1.1.0-6 | `819794494939a6d45ce545a4fec61eb6cad3d2b2` | `171527522610996f5f0acf12334e185156ca8f44` | `10290e6801b6f3a9` |

Disassembly of the one-chunk kernel in the published archives:

| Release and target | Archive SHA-256 | V accumulation instructions |
| --- | --- | --- |
| v0.9.0 macOS arm64 | `7ec293c79fc4a1ba74e367b31567a6eed616ce2d37b4d3eedc4fd67b998182e8` | `fmul.8h` and `fmla.8h` in `libllamadart.dylib` |
| v1.1.0-6 macOS arm64 | `5819e8679629a93cceaf757e3dcfb6531bdde0469db1a709c3d4a798fdb6d262` | `fcvtl`/`fcvtl2` and `fmla.4s` in `libllamadart.dylib` |
| v1.1.0-6 macOS x86_64 | `4618a6d8d4715eab9cf34ac3d3fbd718eb3ab3d9164a1bb156c4b0a3edcc7d1c` | `vcvtph2ps` and `vfmadd213ps` in `libllamadart.dylib` |
| v1.1.0-6 Linux arm64 | `562c9bf03a1f2547e13896e3262aa539f4e6207106d9a5d4cfd1f1ab19723025` | F16-to-F32 conversion and `fmla.4s` in the baseline, armv8.2 and armv8.6 CPU modules |

On an Apple M4 Max, the direct GGML harness tested the native macOS arm64 and
Rosetta 2 macOS x86_64 archives. Both v0.9.0 builds failed all 13 F16 V
regression cases and passed all five controls. Both v1.1.0-6 builds passed all
18 cases with zero maximum absolute error. Observed v0.9.0 failures included
positive and negative infinity, a four-query batch returning 4 instead of 16,
and a sum returning 1 instead of 1.499755859375. The late-score case returned
NaN on arm64 and infinity under Rosetta.

## Original model trigger

The native macOS arm64 reproduction ran
[`Nemotron-3-Nano-4B-Q8_0.gguf`](https://huggingface.co/ggml-org/Nemotron-3-Nano-4B-GGUF)
(SHA-256 `ca243f216a23f91731ab2a9ba218fcd666db3dbb48c90cfbc16a87706b3e5a2f`)
on the M4 Max, using AppleClang 21.0.0 release binaries. The CPU-only prompt
from the [upstream report](https://github.com/ggml-org/llama.cpp/issues/29774)
used `" prosthesis"` 8,195 times plus BOS with `n_ctx=8704`,
`n_batch=8704` and `n_ubatch=512`. The final four-token batch exercised the
one-chunk path. The short control used 64 tokens and `n_ubatch=32`.

| Release and case | Nonfinite FA nodes | Nonfinite final logits | Greedy argmax | Nonfinite decode steps |
| --- | ---: | ---: | ---: | ---: |
| v0.9.0 long, FA on, F16 KV | 1 / 68 | 131072 / 131072 | none | 4 / 4 |
| v0.9.0 long, FA off, F16 KV | 0 / 0 | 0 / 131072 | 107546 | 0 / 4 |
| v0.9.0 short, FA on, F16 KV | 0 / 8 | 0 / 131072 | 107546 | 0 / 4 |
| v1.1.0-6 long, FA on, F16 KV | 0 / 68 | 0 / 131072 | 107546 | 0 / 4 |
| v1.1.0-6 long, FA auto, F16 KV | 0 / 68 | 0 / 131072 | 107546 | 0 / 4 |
| v1.1.0-6 long, FA on, F32 KV | 0 / 68 | 0 / 131072 | 107546 | 0 / 4 |
| v1.1.0-6 short, FA on, F16 KV | 0 / 8 | 0 / 131072 | 107546 | 0 / 4 |

In v0.9.0 the first nonfinite attention node was `node_1013` with shape
`{128,40,4,1}` and a first invalid value of `-inf`. On v1.1.0-6 the long
F16 KV FA-on logits were identical to FA auto and to the F32 KV FA-on
control. Compared with the v0.9.0 FA-off control, the fixed long FA-on run
matched top-1 and top-5, with maximum absolute logit difference 0.130962
and RMSE 0.024243 across the two release builds.

## Regression coverage and scope

- `llamadart_f16_dot_accumulation_test` covers signed overflow, a stalled
  accumulator, late-score rescaling, split-KV, absorption, V dimensions
  that require a scalar tail, and cancelling K.Q with large V sums. It
  includes direct F32 V, FA-off and tiled controls. The Windows x64 MSVC
  lane runs this test alongside Linux x64, macOS arm64 and Windows arm64.
- The Linux arm64 bundle smoke checks overflow and absorption on the selected
  CPU module under QEMU. Its CPU matrix exercises the baseline,
  `linux_armv8.2_2` and `linux_armv8.6_1` modules.
- On macOS arm64, rounding the one-chunk accumulator to F16 after each V
  update failed all 13 CTest regression cases and left all three controls
  passing. Removing the scalar tail failed the six odd-width cases and
  the combined carry case. The bundle smoke's two graphs both failed against
  the published v0.9.0 macOS arm64 library and passed against v1.1.0-6.
- The cancelling K.Q case exercises carries 0005 and 0009 on ARM FP16.
  Remaining throughput qualification is tracked in
  [#192](https://github.com/leehack/llamadart-native/issues/192).
- KV restore keeps the `1e-5` NMSE bound against an in-place reference on the
  same physical layout. At fixed placement and chunking, changing foreign
  sequence content must leave target logits bit-identical. Changing one
  target token must produce NMSE above `1e-3` on the synthetic fixture.
  The `llamadart_kv_isolation` CTests cover both FA settings and both KV types.
  Default FA-on attention gathers only the sequence's own rows. The dense
  run disables row gathering to exercise the sequence mask directly.

With FA off, moving cells along the padded KV axis changes the summation
order. Quantized weight matmuls amplify the rounding into placement drift
that reproduced identically on `v0.9.0`. The `1e-5` restore bound therefore
applies only to matching placement and chunking. With row gathering enabled,
FA-on results were placement-invariant at fixed chunking.
See [#190](https://github.com/leehack/llamadart-native/issues/190).

| Run | Status |
| --- | --- |
| Nemotron on a native x86_64 host | Unrun, hardware-gated. Rosetta evidence is synthetic only. |
| Nemotron on a physical Linux arm64 host | Unrun, hardware-gated. QEMU exercises synthetic graphs. |
| Nemotron on a physical Android arm64 device | Unrun, hardware-gated. |
| Dart CPU Flash Attention via `ModelParams` | Unrun. The reproduction calls the native model API. |
