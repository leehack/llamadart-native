# v1.2.0-1 wrapper rebuild

Wrapper rebuild for llama.cpp v1.2.0 at
`7b923e60af99239b876f33c192b736623ab573cf`. The upstream pin is unchanged, the
required export inventory stays at 133, and no struct, signature, or ABI
changes.

## Changes since v1.2.0

- Adds carried patch `0014-auto-fa-recreate-kv-cache.patch` for
  [#362](https://github.com/leehack/llamadart-native/issues/362), adapting
  [upstream #26460](https://github.com/ggml-org/llama.cpp/pull/26460)
  (`8f3abefc738d5bd2a69160ec861281716094ece5`, first published in nightly
  `b13516`) to `src/llama-context.cpp` alone without modifying headers.
- When `LLAMA_FLASH_ATTN_TYPE_AUTO` resolves to disabled during the initial
  constructor `sched_reserve()`, the empty memory module is recreated with
  `v_trans = 1` and logs
  `flash attention disabled, recreating the memory with transposed V`, avoiding
  the per-layer `ggml_cont(ggml_transpose(v))` fallback cost.
- `LLAMA_FLASH_ATTN_TYPE_AUTO` with a quantized V cache (for example `Q8_0`) is
  unchanged: `llama_init_from_model` promotes `flash_attn_type` to
  `LLAMA_FLASH_ATTN_TYPE_ENABLED` before constructing `llama_context`, so
  `resolve_fused_ops()` does not run the auto-disable path and no recreation
  occurs. `DISABLED` with quantized V still returns `nullptr`.

## State compatibility and side effects

- Serialized state/session/prompt-cache files written before this rebuild by an
  affected `AUTO`-fallback context store `v_trans = 0` and are rejected on
  restore with `incompatible V transposition`. State interoperability between
  explicit `DISABLED` and `AUTO`-fallback contexts is restored.
- For models with variable V head dimensions across layers, the transposed V
  layout pads V to the largest layer, matching explicit `DISABLED`.
- On the fallback path, the KV cache is allocated once for the probe graph and
  recreated once for inference, so the KV buffer size log lines appear twice.

## Hardware qualification

On 2026-12-21 UTC the published `v1.2.0` and `v1.2.0-2` archives were
compared on Google Device Run and Compute Engine for
[#362](https://github.com/leehack/llamadart-native/issues/362). Both use
llama.cpp `7b923e60af99239b876f33c192b736623ab573cf`. The candidate adds
patches 0014 and 0015; 0015 changes only CPU KleidiAI dispatch on Tensor
G6. The OpenCL and Vulkan backend module bytes match across releases on
each platform.

| Platform and library | `v1.2.0` SHA-256 | `v1.2.0-2` SHA-256 |
| --- | --- | --- |
| Android arm64 archive | `ec50a9d36f7f172c6a88f718b53c9c07618f700471d21857ef65b3d7e19f4e3d` | `6c1f79fbfb4708c9cdf918052b22adc8a3106d6050bda091e0bcbf8cebfb7a1c` |
| Android `libllama.so` | `2dbe47c123f5f2aec0fdd31857c70f955d7cffcf88d7a1456cfc1a9f1fe12e71` | `3521ca7216f26b7d2f1b28df2a64edd66a2d3a2b336f0b3db69d0cc0b666427c` |
| Android `libllamadart.so` | `d7172c311967d000d5c90aaabd47de67108802009f27171ae3d9ec289f6b87a1` | `24fd6c01452f9ebb2b9a2157cde7b3f3606639129f44ffa751e5682d09e4f519` |
| Android `libggml-opencl.so` | `4bb58d8cf932dfd3fb429a051455a3f23cea6671560a5b412355be145102cdfa` | Same |
| Android `libggml-vulkan.so` | `39a01e4c9ead64850dcff2600b3a0c810c3bf2dde9160ee5d50b3d7af2124a1a` | Same |
| Linux x64 archive | `685d71d5f7c276ff88a646f37df1627f7f0d6b7226d3defa00f19fcfb07ddc16` | `a627d132f46af17e8111cf94f419fe6384f598f34513545d183f406c8dd0a451` |
| Linux `libllama.so` | `238c37b5685217e2e4f56c43e77bbf932e4f1eac2836249a12b4ab9383582ae1` | `8aca6d21ec9fe07a3c5352708313759304ccd5111f7cf4bda18a61a44dca0f75` |
| Linux `libllamadart.so` | `9c84382d6a51644b93aa9e62334c789c734a3dc8cc070f333d0d27271c05a5aa` | `b4040eaf79948901c276ce33dadb73e6c89368b1365d814bc0c4d7dc51d27afd` |
| Linux `libggml-vulkan.so` | `35d0c5ae506eb465b761a0b16c35f29fef4eaf084b950db67f10acecac8f8f2f` | Same |

The archive digests match both `assets.json` and `SHA256SUMS`. The
`native-362-fa-fallback/runs` evidence directory contains device-reported
library and model hashes, per-process logs, token IDs, provider receipts
and the probe source.

| GGUF fixture | SHA-256 |
| --- | --- |
| Qwen3.5-0.8B Q4_0 | `57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf` |
| Qwen3-0.6B Q4_K_M | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| Gemma 4 E2B Q4_K_S | `0a2fac16f388b4839f075dedb681357aec3e73a96bd66b413e462b6853550c99` |
| Synthetic Llama F32, head dimension 36 | `3377461024694bbface3815bdfbe19fd28a40a888534da78f1a0b9f8b2f5805b` |

Each throughput row uses three rotated rounds with a 1,536-token prefill,
64 greedy decode steps, context 2,048, F16 K and V, two decode threads and
two batch threads. KV size is the final allocation. RSS is peak process RSS
after decode. State tests save the same 1,535-token prefix and compare 12
continuation token IDs after restore. The synthetic F32 Llama fixture
has head dimension 36, which Vulkan rejects for Flash Attention at the
shared upstream revision.

On the Galaxy Tab S9, the Gemma 4 E2B candidate auto context
recreated the cache once per run and matched both baseline auto and
candidate off for all 64 greedy steps. The initial allocation was
36.00 MiB (12.00 MiB non-SWA plus 24.00 MiB SWA). Recreating the cache
raised only the SWA V allocation by 12.00 MiB, for a 48.00 MiB final
cache matching explicit off. Candidate auto decoded at 7.50 median
tok/s versus 7.38 with candidate off and 6.38 with baseline auto.
The same Tab S9's Qwen3-0.6B improved from 6.96 to 19.50 median tok/s
with automatic fallback and preserved all 64 tokens.

On the Galaxy S24, every OpenCL Qwen3-0.6B Q4_K_M run on both
releases diverged from the on-device CPU reference at the first
generated token, so this row does not show greedy correctness. That
pre-existing OpenCL output is outside #362. The OpenCL streams split by
V layout. Candidate auto matched explicit off on both releases token
for token. `v1.2.0` auto and explicit `on`, which keep V
non-transposed, flipped a 0.20-margin argmax at token 15 (1-based),
choosing 21 instead of 9865. They matched candidate auto at 14 of 64
positions. Candidate auto emitted one recreation log per context and
rose from 7.43 to 24.25 median tok/s. Both candidate off/auto state
restores matched 12/12 continuation IDs.

On the Galaxy S25, auto resolved to enabled for both releases. Both
had zero recreation logs, all 64 token IDs matched, and the KV cache
stayed at 24.00 MiB. The driver reported `OpenCL 3.0 QUALCOMM build:
0800.40.1 Compiler E031.47.18.36`. The
`GGML_OPENCL_ADRENO_E17_QUIRKS` forced-decline case was not run because
this driver does not report E17.

The consumer instrumentation used llamadart
`ef08faad8` with the published `v1.2.0-2` libraries. The package
matched the archive library bytes. On Galaxy S24 and Pixel 10,
explicit Vulkan GPU loads raised the driver-family
`LlamaUnsupportedException` and auto selected CPU. Explicit OpenCL
loaded on the S24.

On the Pixel 9 Pro, Qwen3-0.6B auto enabled Flash Attention, logged
zero recreations, and matched all 64 tokens across both releases,
explicit off, and the CPU reference. The median auto rate was 18.92
versus 19.06 tok/s, candidate peak RSS increased by 0.34 MiB, and
each auto context used 224.00 MiB of KV. The CPU reference ran in a
dedicated session after the benchmark's original 120-second per-process limit expired
during prefill.

On NVIDIA L4 with driver `580.196.07`, the Qwen3.5 control had
zero recreation logs and identical 64-token output across both
releases. Candidate auto measured 255.44 median tok/s versus 255.36,
with a 24.00 MiB KV cache in each build. The 36-wide fixture recreated
once per candidate auto context, matched explicit off at all 64 steps,
and restored state in both directions with identical continuation.
Old auto state failed with `incompatible V transposition`.

The L4 benchmark ran on Spot `g2-standard-4` in `us-central1-c` after
capacity failures and a preemption. It used image
`llamadart-validation-linux-x64-nvidia580-20261219`
(ID `5501030850617847095`), VM ID `1861041527477053160` and boot disk ID
`1298510019834488552`. All VMs and boot disks created for the
qualification were deleted.
The receipt directory retains the create and cleanup records.

### Device Run sessions

| Device / fixture | Session ID | Billed physical seconds |
| --- | --- | ---: |
| Tab S9 / Qwen3.5-0.8B | `session-207863ec-80ca-47b6-a310-ceb5c3e4095c` | 445 |
| Tab S9 / Qwen3-0.6B | `session-d720f57d-72d0-447c-b8c7-3a203cfa8c0b` | 570 |
| Tab S9 / Gemma 4 E2B | `session-d78a807d-b057-4805-aa92-2ae0280434c2` | 1036 |
| S24 / native OpenCL | `session-8fb175e9-c07a-4878-a64f-15f6f5264cec` | 579 |
| S25 / OpenCL control | `session-f47b95ba-b87b-4740-a8a6-f986d0c38758` | 87 |
| Pixel 9 Pro / Vulkan 36-wide fixture | `session-78a436ad-6da3-4bf0-80c2-09e3921d018a` | 61 |
| Pixel 9 Pro / Vulkan Qwen3-0.6B | `session-7018e927-dc51-45ab-8228-4c4927b49b16` | 890 |
| Pixel 9 Pro / CPU Qwen3-0.6B reference | `session-8d3da57e-7b5d-4d3c-965c-f6336806edad` | 68 |
| S24 and Pixel 10 / Dart driver guards | `session-2335a930-0416-4c02-838f-aa98ad9fb490` | 130 |

The Tab S9 and S24 OpenCL compiler versions were `E031.41.03.44`
and `E031.42.23.12`, respectively. The original combined Pixel 9 Pro
job `session-43444461-2e63-4c11-a707-694d27539221` was canceled once
the dedicated Vulkan jobs had returned. Device Run billed zero
seconds and published no artifacts for the canceled job.

### Runtime measurements

Decode throughput, peak RSS and init time show median/minimum/maximum.
Greedy match counts compare each mode with candidate auto on the same
device and model. Recreation counts list the three rounds in order.
The 36-wide Vulkan measurements on Android use the dedicated fixture session.
The single Pixel 9 Pro CPU reference measured 15.49 tok/s, 224.00 MiB
KV, 1,078.0 MiB peak RSS and 52.5 ms init.

| Device / model | Release / FA | Recreates | Greedy ID matches | Decode tok/s | KV MiB | Peak RSS MiB | Init ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L1 Tab S9 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0` / auto | 0/0/0 | 64/64 | 25.97/23.67/26.20 | 24.00 | 657.2/656.8/666.3 | 95.3/67.7/111.7 |
| L1 Tab S9 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0` / off | 0/0/0 | 64/64 | 29.00/22.02/29.24 | 24.00 | 657.1/656.9/657.2 | 110.1/106.1/119.9 |
| L1 Tab S9 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0` / on | 0/0/0 | 64/64 | 13.18/10.38/13.57 | 24.00 | 657.1/656.9/657.3 | 80.1/68.9/98.6 |
| L1 Tab S9 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0-2` / auto | 1/1/1 | 64/64 | 28.60/17.11/29.08 | 24.00 | 658.0/657.9/658.2 | 106.9/97.0/134.7 |
| L1 Tab S9 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0-2` / off | 0/0/0 | 64/64 | 29.50/26.23/31.51 | 24.00 | 657.9/657.8/658.1 | 122.4/91.5/131.9 |
| L1 Tab S9 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0-2` / on | 0/0/0 | 64/64 | 12.80/8.82/13.98 | 24.00 | 658.0/658.0/658.1 | 93.1/92.9/121.3 |
| L1 Tab S9 OpenCL / Qwen3-0.6B Q4_K_M | `v1.2.0` / auto | 0/0/0 | 64/64 | 6.96/6.94/6.97 | 224.00 | 533.1/533.0/541.2 | 102.2/92.2/117.9 |
| L1 Tab S9 OpenCL / Qwen3-0.6B Q4_K_M | `v1.2.0` / off | 0/0/0 | 64/64 | 19.91/19.60/20.07 | 224.00 | 533.1/532.9/533.3 | 97.7/87.8/101.1 |
| L1 Tab S9 OpenCL / Qwen3-0.6B Q4_K_M | `v1.2.0` / on | 0/0/0 | 64/64 | 4.31/4.07/4.44 | 224.00 | 597.4/597.4/597.5 | 78.4/74.0/94.1 |
| L1 Tab S9 OpenCL / Qwen3-0.6B Q4_K_M | `v1.2.0-2` / auto | 1/1/1 | 64/64 | 19.50/19.45/20.16 | 224.00 | 534.0/533.5/534.0 | 185.1/147.9/201.5 |
| L1 Tab S9 OpenCL / Qwen3-0.6B Q4_K_M | `v1.2.0-2` / off | 0/0/0 | 64/64 | 19.50/19.36/19.59 | 224.00 | 533.9/533.8/534.0 | 113.6/88.5/122.2 |
| L1 Tab S9 OpenCL / Qwen3-0.6B Q4_K_M | `v1.2.0-2` / on | 0/0/0 | 64/64 | 3.96/3.67/4.29 | 224.00 | 598.3/597.9/598.3 | 87.8/87.7/94.2 |
| L1 Tab S9 OpenCL / Gemma 4 E2B Q4_K_S | `v1.2.0` / auto | 0/0/0 | 64/64 | 6.38/6.31/7.86 | 36.00 | 2280.7/2258.9/2280.7 | 48.2/42.3/133.6 |
| L1 Tab S9 OpenCL / Gemma 4 E2B Q4_K_S | `v1.2.0` / off | 0/0/0 | 64/64 | 7.01/4.79/7.08 | 48.00 | 2284.6/2284.4/2284.7 | 55.5/51.8/60.9 |
| L1 Tab S9 OpenCL / Gemma 4 E2B Q4_K_S | `v1.2.0` / on | 0/0/0 | 64/64 | 3.04/2.98/3.08 | 36.00 | 2311.6/2311.5/2311.6 | 54.0/47.3/55.5 |
| L1 Tab S9 OpenCL / Gemma 4 E2B Q4_K_S | `v1.2.0-2` / auto | 1/1/1 | 64/64 | 7.50/7.40/8.73 | 48.00 | 2284.8/2284.6/2284.9 | 58.8/55.5/80.2 |
| L1 Tab S9 OpenCL / Gemma 4 E2B Q4_K_S | `v1.2.0-2` / off | 0/0/0 | 64/64 | 7.38/6.89/8.83 | 48.00 | 2284.4/2284.4/2284.4 | 58.3/49.8/64.8 |
| L1 Tab S9 OpenCL / Gemma 4 E2B Q4_K_S | `v1.2.0-2` / on | 0/0/0 | 64/64 | 3.27/3.11/3.46 | 36.00 | 2311.7/2311.5/2311.7 | 46.3/43.8/55.4 |
| L2 S24 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0` / auto | 0/0/0 | 64/64 | 33.76/33.30/35.34 | 24.00 | 689.9/689.8/712.4 | 92.0/91.7/118.9 |
| L2 S24 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0` / off | 0/0/0 | 64/64 | 36.55/35.54/36.65 | 24.00 | 689.8/689.8/690.0 | 94.6/84.3/109.5 |
| L2 S24 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0` / on | 0/0/0 | 64/64 | 17.17/16.77/19.93 | 24.00 | 689.9/689.8/689.9 | 88.9/88.0/98.0 |
| L2 S24 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0-2` / auto | 1/1/1 | 64/64 | 37.36/36.14/38.89 | 24.00 | 690.1/689.7/690.2 | 114.4/111.2/115.0 |
| L2 S24 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0-2` / off | 0/0/0 | 64/64 | 38.30/35.55/48.92 | 24.00 | 690.2/689.8/693.4 | 98.7/93.1/118.2 |
| L2 S24 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0-2` / on | 0/0/0 | 64/64 | 17.01/16.88/20.33 | 24.00 | 690.2/690.1/693.2 | 95.3/94.4/136.1 |
| L2 S24 OpenCL / Qwen3-0.6B Q4_K_M | `v1.2.0` / auto | 0/0/0 | 14/64 | 7.43/7.40/7.44 | 224.00 | 562.0/561.8/562.2 | 84.2/82.9/89.7 |
| L2 S24 OpenCL / Qwen3-0.6B Q4_K_M | `v1.2.0` / off | 0/0/0 | 64/64 | 24.26/24.02/24.37 | 224.00 | 561.9/561.9/562.4 | 82.3/81.3/82.6 |
| L2 S24 OpenCL / Qwen3-0.6B Q4_K_M | `v1.2.0` / on | 0/0/0 | 14/64 | 4.14/4.11/4.21 | 224.00 | 620.1/618.0/622.0 | 77.1/76.7/77.9 |
| L2 S24 OpenCL / Qwen3-0.6B Q4_K_M | `v1.2.0-2` / auto | 1/1/1 | 64/64 | 24.25/23.97/24.37 | 224.00 | 562.2/562.2/562.2 | 152.4/150.6/156.5 |
| L2 S24 OpenCL / Qwen3-0.6B Q4_K_M | `v1.2.0-2` / off | 0/0/0 | 64/64 | 24.32/24.14/24.45 | 224.00 | 562.2/562.1/562.2 | 86.0/84.6/88.1 |
| L2 S24 OpenCL / Qwen3-0.6B Q4_K_M | `v1.2.0-2` / on | 0/0/0 | 14/64 | 4.10/3.88/4.12 | 224.00 | 620.1/618.0/620.2 | 74.2/73.9/76.6 |
| L3 S25 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0` / auto | 0/0/0 | 64/64 | 52.46/48.04/52.50 | 24.00 | 699.1/698.4/716.9 | 125.3/117.8/129.6 |
| L3 S25 OpenCL / Qwen3.5-0.8B Q4_0 | `v1.2.0-2` / auto | 0/0/0 | 64/64 | 53.28/52.75/53.96 | 24.00 | 699.9/699.5/700.0 | 108.4/92.8/129.0 |
| L4 Pixel 9 Pro Vulkan / F32 head dim 36 | `v1.2.0` / auto | 0/0/0 | 64/64 | 645.00/576.02/722.11 | 1.12 | 295.2/293.9/295.3 | 2.5/2.1/2.8 |
| L4 Pixel 9 Pro Vulkan / F32 head dim 36 | `v1.2.0` / off | 0/0/0 | 64/64 | 851.64/755.01/885.72 | 1.12 | 292.9/291.9/292.9 | 3.0/2.0/5.4 |
| L4 Pixel 9 Pro Vulkan / F32 head dim 36 | `v1.2.0` / on | 0/0/0 | 64/64 | 52.37/50.23/54.47 | 1.12 | 261.1/260.6/261.1 | 4.0/4.0/4.5 |
| L4 Pixel 9 Pro Vulkan / F32 head dim 36 | `v1.2.0-2` / auto | 1/1/1 | 64/64 | 868.75/779.36/925.42 | 1.12 | 293.1/292.4/293.9 | 2.5/2.3/6.6 |
| L4 Pixel 9 Pro Vulkan / F32 head dim 36 | `v1.2.0-2` / off | 0/0/0 | 64/64 | 868.92/834.58/892.10 | 1.12 | 292.0/291.4/292.1 | 4.8/3.8/5.1 |
| L4 Pixel 9 Pro Vulkan / F32 head dim 36 | `v1.2.0-2` / on | 0/0/0 | 64/64 | 51.38/49.71/52.94 | 1.12 | 260.9/260.8/261.2 | 3.7/3.2/4.4 |
| L4 Pixel 9 Pro Vulkan / Qwen3-0.6B Q4_K_M | `v1.2.0` / auto | 0/0/0 | 64/64 | 18.92/18.79/18.99 | 224.00 | 1622.2/1621.8/1623.0 | 195.6/112.6/200.0 |
| L4 Pixel 9 Pro Vulkan / Qwen3-0.6B Q4_K_M | `v1.2.0` / off | 0/0/0 | 64/64 | 23.64/23.54/24.41 | 224.00 | 1689.0/1688.3/1727.5 | 177.2/160.7/202.0 |
| L4 Pixel 9 Pro Vulkan / Qwen3-0.6B Q4_K_M | `v1.2.0-2` / auto | 0/0/0 | 64/64 | 19.06/18.95/19.19 | 224.00 | 1622.5/1622.4/1622.8 | 159.3/157.9/194.7 |
| L4 Pixel 9 Pro Vulkan / Qwen3-0.6B Q4_K_M | `v1.2.0-2` / off | 0/0/0 | 64/64 | 24.13/24.11/24.46 | 224.00 | 1727.8/1688.4/1728.1 | 162.6/159.6/199.5 |
| L5 NVIDIA L4 Vulkan / Qwen3.5-0.8B Q4_0 | `v1.2.0` / auto | 0/0/0 | 64/64 | 255.36/129.07/255.61 | 24.00 | 789.3/789.1/962.6 | 45.1/44.3/48.1 |
| L5 NVIDIA L4 Vulkan / Qwen3.5-0.8B Q4_0 | `v1.2.0` / off | 0/0/0 | 64/64 | 252.32/251.67/252.34 | 24.00 | 789.2/789.1/789.2 | 42.3/42.2/43.1 |
| L5 NVIDIA L4 Vulkan / Qwen3.5-0.8B Q4_0 | `v1.2.0` / on | 0/0/0 | 64/64 | 255.12/255.08/255.53 | 24.00 | 789.0/789.0/789.1 | 40.9/40.9/41.6 |
| L5 NVIDIA L4 Vulkan / Qwen3.5-0.8B Q4_0 | `v1.2.0-2` / auto | 0/0/0 | 64/64 | 255.44/254.72/255.79 | 24.00 | 789.0/788.9/789.1 | 44.6/44.5/44.7 |
| L5 NVIDIA L4 Vulkan / Qwen3.5-0.8B Q4_0 | `v1.2.0-2` / off | 0/0/0 | 64/64 | 252.70/252.30/252.89 | 24.00 | 789.0/789.0/789.1 | 42.9/42.7/42.9 |
| L5 NVIDIA L4 Vulkan / Qwen3.5-0.8B Q4_0 | `v1.2.0-2` / on | 0/0/0 | 64/64 | 253.17/253.14/255.34 | 24.00 | 789.2/789.0/789.3 | 40.8/40.6/40.9 |
| L5 NVIDIA L4 Vulkan / F32 head dim 36 | `v1.2.0` / auto | 0/0/0 | 64/64 | 3830.18/1475.81/3888.53 | 1.12 | 213.3/213.2/265.0 | 6.3/6.2/6.7 |
| L5 NVIDIA L4 Vulkan / F32 head dim 36 | `v1.2.0` / off | 0/0/0 | 64/64 | 4071.65/3977.33/4129.20 | 1.12 | 213.5/213.5/213.5 | 6.1/6.0/6.2 |
| L5 NVIDIA L4 Vulkan / F32 head dim 36 | `v1.2.0` / on | 0/0/0 | 64/64 | 1216.34/1128.54/1225.10 | 1.12 | 213.1/213.0/213.2 | 5.2/5.2/5.4 |
| L5 NVIDIA L4 Vulkan / F32 head dim 36 | `v1.2.0-2` / auto | 1/1/1 | 64/64 | 4119.65/4080.27/4145.80 | 1.12 | 213.4/213.4/213.5 | 6.9/6.8/7.0 |
| L5 NVIDIA L4 Vulkan / F32 head dim 36 | `v1.2.0-2` / off | 0/0/0 | 64/64 | 4115.39/4076.18/4119.29 | 1.12 | 213.5/213.4/213.5 | 6.1/6.0/6.2 |
| L5 NVIDIA L4 Vulkan / F32 head dim 36 | `v1.2.0-2` / on | 0/0/0 | 64/64 | 1097.87/1082.38/1234.21 | 1.12 | 213.0/213.0/213.1 | 5.1/5.1/5.1 |

### Direct native state compatibility

Compatible state rows compare all 12 continuation token IDs. V-layout
refusals logged `incompatible V transposition`. Explicit off with
quantized Q8_0 V returned a null context in each OpenCL fixture.

| Device / model | Old auto → new auto | New off → new auto | New auto → new off | New CPU auto → new GPU auto | Off with Q8_0 V |
| --- | --- | --- | --- | --- | --- |
| L1 Tab S9 OpenCL / Qwen3.5-0.8B Q4_0 | Refused (V layout) | 12/12 match | 12/12 match | Refused (V layout) | Refused |
| L1 Tab S9 OpenCL / Qwen3-0.6B Q4_K_M | Refused (V layout) | 12/12 match | 12/12 match | Refused (V layout) | Refused |
| L1 Tab S9 OpenCL / Gemma 4 E2B Q4_K_S | Refused (V layout) | 12/12 match | 12/12 match | Refused (V layout) | Refused |
| L2 S24 OpenCL / Qwen3.5-0.8B Q4_0 | Refused (V layout) | 12/12 match | 12/12 match | Refused (V layout) | Refused |
| L2 S24 OpenCL / Qwen3-0.6B Q4_K_M | Refused (V layout) | 12/12 match | 12/12 match | Refused (V layout) | Refused |
| L4 Pixel 9 Pro Vulkan / F32 head dim 36 | Refused (V layout) | 12/12 match | 12/12 match | Refused (V layout) | — |
| L5 NVIDIA L4 Vulkan / F32 head dim 36 | Refused (V layout) | 12/12 match | 12/12 match | Refused (V layout) | — |

## Retirement

`0014-auto-fa-recreate-kv-cache.patch` carries `upstream_fix`
`bool llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs)`
in `patches/llama.cpp/series.json`. It was removed with the move to `v1.3.0`,
which contains #26460.

- [Carried patch 0014](https://github.com/leehack/llamadart-native/blob/v1.2.0-8/patches/llama.cpp/README.md#exception-for-native-362)
- [v1.2.0 qualification](v120_qualification.md)
