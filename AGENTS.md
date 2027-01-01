# AGENTS.md

Guidance for coding agents working in `llamadart-native`.

## Scope and Ownership

- This repository owns native build, packaging, and release artifacts consumed by `llamadart`.
- Upstream source is vendored as submodules under `third_party/`.
- `llamadart` repository consumes published release bundles from this repo.

## Related Repositories

Common maintainer sibling layout:

```text
../llamadart
../llamadart-native
../llama-web-bridge
../llama-web-bridge-assets
```

This layout is a convention only. Verify paths before use.

## Build Commands

```bash
git submodule update --init --recursive
python3 tools/build.py list
python3 tools/build.py apple --target macos-arm64
python3 tools/build.py linux --arch x64
python3 tools/build.py android --abi all
python3 tools/build.py windows --arch x64
```

Optional Linux container build:

```bash
./tools/docker_build_linux.sh --arch x64 --jobs 8
```

## Release Workflows

For ARM64 upstream upgrades, run the candidate Windows/Android and compiled
dispatch gates in `validate_wrapper.yml` before merging. Keep exactly one
`LLAMADART_UPSTREAMS` row for the pinned upstream shipped by the current
`llamadart` core minor. Replace the row in the pull request that moves the
pin. `tools/ci_scope.py` checks that the row matches the submodule. Native
fixes go to the current core minor only. See
`docs/platform_backend_strategy.md` for the ISA audit contract. Never refresh
audited source fingerprints merely to silence a failed check.
See `docs/linux_arm64_cpu_variants.md` for the Linux arm64 CPU variants, how
ggml and llamadart select them, and their ISA and QEMU checks.
See `docs/post_v040_qualification.md` for the exact nonpublishing correctness
candidate, its separate pinned lanes, and remaining artifact/hardware gates.
See `docs/v060_qualification.md` for the v0.6.0 wrapper adapters, candidate lanes
and the Android ISA evidence required before publication or downstream adoption.
See `docs/v070_android_isa_qualification.md` for the v0.7.0/KleidiAI v1.31.0
source pair, version-specific function ranges and candidate qualification gates.
See `docs/v080_qualification.md` for the v0.8.0 candidate, its wrapper gate,
carried-patch status and consumer ABI delta.
See `docs/v080_android_isa_qualification.md` for the v0.8.0/KleidiAI v1.32.0
source pair, its SVE I8MM-gated Q8 kernels and remaining gates.
See `docs/v100_qualification.md` for the fixed v1.0.0 candidate, retained
carry decisions, ABI/audio adapters and pending original-trigger gates.
See `docs/v110_qualification.md` for the v1.1.0 candidate, the 0001 retirement
and its required S24 gate, wrapper adapters, ABI delta and remaining hardware
gates, and `docs/v110_android_isa_qualification.md` for its source pair.
See `docs/v110_2_wrapper_rebuild.md` for the persistent CPU threadpool export
`llama_dart_context_attach_threadpool`, its lifetime rules and the Android
device gate of the `v1.1.0-2` rebuild.
See `docs/v090_qualification.md` for the v0.9.0 candidate and consumer ABI
delta, and `docs/v090_android_isa_qualification.md` for its source pair and
ggml SVE256 repack paths.
See `docs/v130_qualification.md` for the v1.3.0 ABI, carry audit, Vulkan loss
reporting, device results and the known Mali Vulkan slowdown.
See `docs/v120_qualification.md` for the v1.2.0 ABI, carry audit, runtime
Shaderc and sidecar gates.
See `docs/v120_1_wrapper_rebuild.md` for patch 0014 (auto flash-attention fallback
KV layout recreation), retired with v1.3.0, and its state-compatibility impact.
See `docs/v111_qualification.md` for the v1.1.1 source, ABI, carry audit and sidecar gates.
See `docs/v111_1_wrapper_rebuild.md` for the additive exports of the
`v1.1.1-1` rebuild and their consumer ABI delta.
See `docs/v111_2_wrapper_rebuild.md` for the opt-in TTS types in the
`v1.1.1-2` rebuild and their consumer ABI delta.
See `docs/v111_3_wrapper_rebuild.md` for the control-vector and image-budget
exports in the `v1.1.1-3` wrapper rebuild.
See `docs/v111_4_wrapper_rebuild.md` for the filename handling and
API-version exports in the `v1.1.1-4` wrapper rebuild.
See `docs/v120_2_wrapper_rebuild.md` for the Tensor G6 KleidiAI SME default
and its Android device gate in `v1.2.0-2`.
See `docs/v120_4_wrapper_rebuild.md` for the Linux GPU exit wait,
driver gates and guarded GPU device queries.
See `docs/v120_5_wrapper_rebuild.md` for CPU TTS chunking, reference
cancellation and ownership of the prompt abort callback.
See `docs/v111_5_wrapper_rebuild.md` for load-log path redaction and carried
patch 0011 in the `v1.1.1-5` wrapper rebuild.
See `docs/v080_1_wrapper_rebuild.md` for the `v0.8.0-1` Metal kernel patch and
the OS floor check `metal_os_floor.yml`, which runs on `macos-15`, `macos-26`
and the oldest iOS simulator because ggml compiles Metal source on the user's
device, and for what it does not cover (macOS 13 and 14, iOS 16 and 17).
See `docs/lfm3_support.md` for which LFM3 variants need wrapper surface, the
opt-in LFM3-Audio speech exports and what stays unwrapped.
See `docs/asr_stream.md` for the live ASR session (`llama_dart_asr_stream_*`),
its bounded step, modes and local smoke.
See `docs/diffusion_generation.md` for the diffusion language model session
(`llama_dart_diffusion_*`) and `docs/v120_6_wrapper_rebuild.md` for its ABI
delta.
See `docs/v120_7_wrapper_rebuild.md` for carried patches 0016 to 0018 (cleanup
after a Vulkan device loss) and `llama_dart_gpu_device_lost`. Patch 0019 (state
save and restore on a lost device) is described in `patches/llama.cpp/README.md`.
See `docs/legacy_batch_retirement.md` for how `llama_dart_decode` and
`llama_dart_encode` use the extended-batch API and the plan to drop upstream's
deprecated one.
See `docs/native339_ngram_cache_log_redaction.md` for patch 0012, which keeps
n-gram cache paths out of common logger output.
See `docs/image_token_budget.md` for image-budget defaults and projector support.
See `docs/control_vectors.md` for control-vector replacement and failure states.
See `docs/fit_params.md` for the opt-in GPU memory fit exports, their
contract and the ABI delta for the Dart bindings.
See `docs/tts_voices.md` for the opt-in Chatterbox and Pocket TTS types, the
predefined-voice exports and their ABI delta for the Dart bindings.
See `docs/tts_kokoro.md` for opt-in Kokoro synthesis and the native template and voice contract.
See `docs/tts_voxcpm2.md` for opt-in VoxCPM2 synthesis and speaker reference.
See `docs/tts_streaming.md` for streamed TTS PCM, its per-model cadence and
the ABI delta for the Dart bindings.
See `docs/sampler_selection_guard.md` for the non-finite selection guard of
`llama_dart_sampler_sample` and `llama_dart_sampler_sample_and_accept_n`.
See `docs/video_input.md` for the desktop video ABI, subprocess requirements
and shutdown contract.
See `docs/v070_native_contracts.md` for draft expert-cache isolation, dynamic
export validation, ABI handoff and opt-in EmbeddingGemma-2 model qualification.
See `docs/native192_arm_fp16_f16_route.md` for the F16 matmul and flash-attention
route carried as patches 0008 and 0009 on ARM FP16 modules, its numerics and
remaining gates.
See `docs/native187_cpu_fa_v_accumulation.md` for the CPU Flash Attention F16 V regression and qualification.
See `docs/v060_1_wrapper_rebuild.md` for the `v0.6.0-1` header additions and
what each export returns after a caught exception.
See `docs/v060_2_wrapper_rebuild.md` for the carried llama.cpp patches of
`v0.6.0-2` and the device runs they still need.
See its Linux host shutdown section for what C `exit()` does from
`v0.6.0-2`, and why the llama.cpp libraries register no static destructors
there.

See [the decision wrapper ABI](docs/decision_wrapper_abi.md) for the scalar
pool-span invariant to recheck on llama.cpp upgrades.

- `.github/workflows/native_release.yml`
  - Exact native build + release workflow, used by manual dispatch and the
    automated stable dispatcher.
- `.github/workflows/auto_native_release.yml`
  - Manual detector for stable upstream `llama.cpp` tag advances.
    It dispatches `native_release.yml` for an exact unbuilt stable release and
    never publishes assets or mutates the repository itself.

See `docs/openvino_sidecar.md` for the Linux x64 OpenVINO sidecar contract,
packaged pair checks and Intel NPU qualification.

## CI Triage

- A cancelled job with no runner name and no steps never ran. Read
  `gh api repos/leehack/llamadart-native/check-runs/<job id>/annotations`:
  "not acquired by Runner" is a hosted-runner allocation failure, so
  `gh run rerun <run id> --failed`; do not file it as a test hang. A hung test
  fails its job with `***Timeout` and the test name (`ctest --timeout 300`).
- Hosted macOS runners are scarce, so a pull request that changes only
  Android, Linux or Windows inputs skips `macos-exit-teardown`. Add new
  platform-only tooling to `NON_APPLE` in `tools/ci_scope.py`; never list a
  compiled source or anything `tools/build.py` imports there.

## Change Boundaries

- Prefer updating submodule refs over patching vendored upstream code directly.
  Never edit `third_party/` in place. A fix that no upstream release has and
  that `src/` or the build configuration cannot provide is carried as a patch
  under `patches/llama.cpp/`; its `README.md` has the conditions and the
  procedure.
- Keep wrapper/runtime integration changes under `src/` and top-level build config.
- Keep release manifest logic in `scripts/`/`tools/`.

## Cross-Repo Handoff to `llamadart`

After publishing here:

1. Update `llamadart` native tag pin.
2. Sync header bundle + regenerate bindings:
   `tool/native/sync_native_headers_and_bindings.sh --tag <tag>`
3. Run `dart analyze` and tests in `llamadart` before merge.
