# v1.1.1 Android arm64 source and ISA audit

Compare llama.cpp v1.1.1 (`1579b02545274244eb159d204218d8dfab37baf0`)
with v1.1.0 (`171527522610996f5f0acf12334e185156ca8f44`). The complete
unpatched source pair is:

| Tree | SHA-256 |
| --- | --- |
| `ggml/src` | `551bc4bbfb58b9c587a2e573179709b2a52cb7a4b665db5687e7d7987e441c5a` |
| KleidiAI v1.32.0 `kai` | `fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d` |

## ARM-reachable changes

- CPU CMake, the KleidiAI integration (feature probes, tables and selectors)
  and ARM sources other than `arch/arm/repack.cpp` are byte-identical.
- [llama.cpp #29256](https://github.com/ggml-org/llama.cpp/pull/29256)
  adds Q6_K × Q8_K GEMV for the eight-column repack route. The helper
  definitions are guarded by `__ARM_FEATURE_SVE`. The GEMV entry compiles the
  new block only with AArch64, SVE and DOTPROD enabled, and its `svcntb()`
  switch handles 128- and 256-bit vectors. Other lengths fall through to the
  existing NEON route. The non-SVE Android module never compiles those
  intrinsics.
- Shared CPU code adds BF16 conversion, matmul scale application, regular
  operator kernels and internal-op dispatch. The tiled support change stays
  in its existing quantized-type switch. The architecture-specific changes
  in `ggml-cpu-impl.h` and `llamafile/sgemm.cpp` are in the s390 route.
  None extends the set of KleidiAI callers or the allowed instruction ranges.

## Built control

The production `android_armv8.2_2` variant was built on macOS arm64 with Android
NDK 28.2.13676358, API 28 and `armv8.2-a+dotprod+fp16`. The validator first
refused the compiled module's unaudited source pair. With only that pair
admitted, it checked 272,015 instructions and found 3,130 SVE/SME instructions
inside the same 22 exact audited functions. Module SHA-256
`2259a944db75536438cd9d71fe3c11d43eeede6d2e2a0b21b7264164c625d486`.

The hosted `kleidiai-dispatch-emulated` job checks compiled selectors and
non-SVE QEMU profiles. It also runs QEMU with
`-cpu max,sve-default-vector-length=32,sme=off`. With `GGML_KLEIDIAI_SME` unset
and set to `1`, `--require-sve256-i8mm` checks the production initialization
logs via `ggml_log_set` for SVE selection on Q4 and Q8 with SME disabled.
The test also requires selector mask 69 for Q4_0, Q8_0 and Q6_K and checks GEMV
and GEMM against a scalar reference.

Windows ARM64, Android release disassembly, Android device execution and
SME-enabled execution have separate controls. The shipped v1.1.1-4 Linux
ARM64 bundle has ARMv8.0 and ARMv8.2 DOTPROD/FP16 modules. Neither compiles
the new ggml SVE GEMV route, so the planned SVE128 Q6_K × Q8_K row was
`NOT_RUN`. Physical SVE256 was unavailable. Numerical and performance
qualification on either vector length needs an SVE-enabled build and
matching hardware. See the [published results](v111_qualification.md#not_run).
