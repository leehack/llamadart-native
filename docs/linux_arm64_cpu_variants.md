# Linux arm64 CPU variants

Linux arm64 bundles ship the ARMv8.0 CPU backend plus an ARMv8.2 variant that
ggml selects at run time. The original `libggml-cpu.so` was built for
ARMv8.0 and had no FP16 vector arithmetic, so F16 matmuls on Neoverse-N1 ran
about 37x slower than on Apple CPUs (#126, leehack/llamadart#675).

| File | `-march` | Scored features | Selected on, for example |
|---|---|---|---|
| `libggml-cpu.so` | compiler default (`armv8-a`) | none, unscored | Cortex-A53/A72 (Raspberry Pi 4), or when no variant scores |
| `libggml-cpu-linux_armv8.2_2.so` | `armv8.2-a+dotprod+fp16` | DOTPROD, FP16 | Cortex-A76 (Raspberry Pi 5), Neoverse-N1 (Graviton2, Ampere Altra, GCE T2A), Neoverse-V1/N2/V2/N3 |

The feature set matches Android's `android_armv8.2_2`. `tools/build.py` uses
a separate CMake configure so each KleidiAI target uses its own `-march`.
The `full`, `cpu`, and `vulkan` lanes ship both modules. The optimized
module adds about 1.2 MB uncompressed.

SVE variants are not shipped. ggml's SVE paths and the KleidiAI kernels they
reach need their own audit and measurement on 128-bit and 256-bit SVE parts.

## Compiler-emitted instructions beyond the scored features

The scored features are not the only instructions a `-march` base version
enables. The compiler also uses these where they apply:

- `linux_armv8.2_2` (`armv8.2-a`) uses inline LSE atomics, which ARMv8.1
  made mandatory. Every CPU that scores this variant has them.
- `libggml-cpu.so` (ARMv8.0) contains LSE only inside libgcc's outline-atomic
  helpers, each of which tests `__aarch64_have_lse_atomics` before reaching the
  LSE instruction. It contains no LRCPC, LRCPC2 or CRC.

## Measured performance

Neoverse-N1 (GCE `t2a-standard-8`, 2026-10-27), where auto selection picks
`libggml-cpu-linux_armv8.2_2.so`
([PR 127 comment](https://github.com/leehack/llamadart-native/pull/127#issuecomment-6440106818)):

| | v0.7.0-2 baseline | `linux_armv8.2_2` |
|---|---:|---:|
| Qwen2.5-0.5B F16 pp512 | 198.5 t/s | 328.9 t/s (1.66x) |
| Qwen2.5-0.5B F16 tg128 | 35.7 t/s | 70.2 t/s (1.97x) |
| Qwen2.5-0.5B Q8_0 pp512 / tg128 | 1143 / 126.3 t/s | 1144 / 126.6 t/s (unchanged) |
| Qwen3-TTS in-flight cancel, worst of 9 (500 ms budget) | 697 ms, fails | 180 ms, passes |
| Qwen3-TTS longest code2wav chunk | about 1300 ms | about 203 ms |
| Qwen3-TTS cancelled synthesis, total | about 11.3 s | about 4.8 s |

The TTS rows force the variant by replacing `libggml-cpu.so` with it.

### ARMv8.6 module retirement

SmolLM2-360M-Instruct on the published `v1.1.1-2` bundle, eight threads,
15 repetitions per variant. The table gives the throughput change when
using `linux_armv8.6_1` instead of `linux_armv8.2_2`.
[Issue #137](https://github.com/leehack/llamadart-native/issues/137).

| Workload | GCE c4a (Neoverse-V2) | GCE n4a (Neoverse-N3) |
|---|---:|---:|
| F16 pp512 | −41.6% | −37.4% |
| F32 pp512 | −39.8% | −29.5% |
| Q4_K_M pp512 | +1.2% | +0.9% |
| Q4_0 pp512 | +4.4% | +3.6% |
| Q8_0 pp512 | +0.0% | −0.3% |
| tg128 across all five formats | −0.2% to +0.7% | −1.2% to +1.3% |

The Linux ARMv8.6 module is retired because its small quantized prefill
gains came with substantially slower F16 and F32 prefill. Upstream compiles
out llamafile SGEMM when `__ARM_FEATURE_MATMUL_INT8` is defined. The ARMv8.2
module keeps llamafile and lets KleidiAI select I8MM kernels from runtime
HWCAP. Android keeps `android_armv8.6_1`. Its builds already disable
llamafile, and these measurements cover Linux. The benchmark measured one
360M-parameter model, leaving Q5_K and Q4_1 prefill, the Q4_0 and Q4_K repack
fallback when KleidiAI declines a tensor, and models with at least 1B
parameters unmeasured on I8MM CPUs.

## Selection and the consumer contract

- `ggml_backend_load_all_from_path()` (llamadart's `GpuBackend.auto`) opens
  every `libggml-cpu-*.so`, calls its `ggml_backend_score` and loads the
  highest positive score. The ARMv8.2 module scores on CPUs with DOTPROD
  and FP16, including ARMv8.6 CPUs. When the module is absent or scores zero,
  ggml loads `libggml-cpu.so`.
- llamadart's explicit modes rank modules found in their module directory and
  apply the same score check. An explicit native
  `ggml_backend_load("libggml-cpu.so")` still loads the baseline.
- llamadart's hook infers backend `cpu` from every `libggml-cpu*` file and
  bundles them all for `linux-arm64`; it filters CPU variants only for
  `android-arm64`.

The hook contract stays at version 2 and uses the same unsuffixed baseline.

## ISA containment

`tools/check_linux_arm64_cpu_variants.sh <bundle-dir>` checks carried CPU
patch markers and the exact CPU module inventory, then runs the ISA and QEMU
checks below.
`linux-artifact-contract (arm64, *)` in `validate_wrapper.yml` runs it on every
qualified upstream, and the release's Linux arm64 core lane runs it before
upload.

`tools/validate_linux_arm64_cpu_isa.py` audits each module. Outside sized
`kai_*` functions, FP16 arithmetic, FP16FML, DOTPROD, I8MM, BF16, RDM,
LSE, CRC, LRCPC and LRCPC2 instructions may appear only when the variant's
`-march` enables them. `linux_armv8.2_2` may contain LSE. The baseline
may contain none of them, except LSE inside
libgcc's outline-atomic helpers, which the validator recognizes by their
`adrp x16`, `ldrb w16`, `cbz w16` guard. objdump does not name the flag in
the guard, so the validator compares its address with
`__aarch64_have_lse_atomics` from `.symtab` when the library keeps one, and
requires all guards in a library to test the same address. KleidiAI kernels
may contain them because KleidiAI picks kernels from the runtime HWCAP probe,
not from compile flags. SVE and SME stay in the exact audited functions and pinned source pairs
of `tools/validate_android_cpu_isa.py`. Each variant must also contain its
declared families outside KleidiAI and export `ggml_backend_score`.

The family lists are a denylist. An instruction of an ARMv8.3+ extension the
validator does not list (for example FCMA or JSCVT) passes it in the baseline
and `linux_armv8.2_2`; only the QEMU run below catches it.

The script then runs `tools/linux_cpu_variant_smoke.c` under QEMU, which raises
SIGILL for any instruction the emulated CPU lacks. Selection loads every
variant and calls its score function, so a passing run also shows that the
higher variants load safely on lower CPUs.

| `qemu-aarch64 -cpu` | Selected | F16 x F32 matmul |
|---|---|---|
| `cortex-a53`, `cortex-a72` | `libggml-cpu.so` | passes |
| `neoverse-n1` | `libggml-cpu-linux_armv8.2_2.so` | passes |
| `neoverse-v1`, `neoverse-n2` | `libggml-cpu-linux_armv8.2_2.so` | passes |
| `neoverse-n2` with only the baseline module available | `libggml-cpu.so` | passes |

QEMU verifies CPU compatibility. The performance results above come from
real Neoverse hardware.
