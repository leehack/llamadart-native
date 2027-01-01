# Experimental Android arm64 Hexagon sidecar

On 2026-12-01, the maintainer approved use of Qualcomm Hexagon SDK Community
Edition 6.7.0.0 in hosted CI and redistribution of the generated DSP skeletons
in [#260](https://github.com/leehack/llamadart-native/issues/260#issuecomment-7326932721).
On 2026-12-02, the maintainer approved publication of the Hexagon sidecar in
v1.1.0-6. On 2026-12-04, the maintainer approved including it in the v1.1.1
prepared release. Qualcomm hosts the click-through terms in Software Center.
The [Qualcomm catalog](https://softwarecenter.qualcomm.com/catalog/item/Hexagon_SDK?version=6.7.0.0)
links the vendor distribution. The [public SDK repack](https://github.com/snapdragon-toolchain/hexagon-sdk/releases/tag/v6.7.0.0)
contains third-party notices that refer Qualcomm terms to a separate agreement.

The pinned llama.cpp source uses Snapdragon toolchain images in the public
[Snapdragon build](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/.github/workflows/build-and-test-snapdragon.yml)
and [Android build](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/.github/workflows/build-android.yml)
workflows and describes the toolchain in its
[Snapdragon guide](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/docs/backend/snapdragon/README.md).
Upstream describes Hexagon as experimental.

## Build and layout

Select Linux Android NDK r29 (`29.0.14206865`) with `ANDROID_NDK_HOME`
and run `tools/build_android_hexagon_candidate.sh <native-tag>` on a Linux
Docker host with all submodules initialized. The helper selects the pinned
linux/amd64 Snapdragon toolchain image and passes r29 to CMake for Android
arm64/API 28, matching the Vulkan core. The image supplies QAIC, Hexagon SDK
CE 6.7.0.0 (SDK build 6.7.0.1), and Hexagon Tools 21.0.04 for the DSP
skeletons.

The helper invokes `tools/build.py android --abi arm64-v8a --backend hexagon`.
The v1.1.1 HTP build includes the split HMX F16, HMX W8A8 and HVX matmul
sources and the new depthwise convolution source through upstream CMake. The
host module and all five skeletons are rebuilt from that checkout.
Only the primary configure enables HTP. The secondary CPU variants use the
existing isolated configurations. The opt-in build outputs an independent
CPU + HTP bundle at `bin/android/arm64-hexagon`. Select the normal Android
build for Vulkan and OpenCL.

The arm64 dynamic module `libggml-hexagon.so` loads FastRPC from the device at
runtime. The tarball includes five DSP ELFs, named `libggml-htp-v{73,75,79,81,85}.so`
under `assets/hexagon/`. `hexagon-assets.json` binds each file to its SHA-256 and
records the toolchain identities. `HEXAGON-NOTICES.txt` copies the SDK notices
and Python component licenses byte for byte with source paths and SHA-256
values. The validator checks the archive and directory layout, shared-library
machines, supported Android API and NDK, 16 KiB host segment alignment, CPU ISA
and C++ runtime sharing, dynamic exports, and the host and DSP dependency sets.

## Prepared release

A native preparation with `publish_release=false` runs the standalone
candidate build and pairs it with the same run's Vulkan core. The pair checks
the build identity embedded in the Hexagon host against its standalone
wrapper, then matches source, patches, configuration, compiler and target
against the Vulkan core. Both builds must carry the API 28 and r29 ELF
note. The host's ggml imports must resolve against the core's
`libggml-base.so`, and the host and skeletons must pass artifact validation.

The Contract-2 archive `llamadart-native-android-arm64-hexagon-<tag>.tar.gz`
contains eight files: the host module, five DSP skeletons, the notices and the
manifest. The manifest records the identity and SHA-256 of the core archive's
`libllamadart.so`. The core's Android arm64 archive contains no Hexagon
payload. Consumers opt in to the sidecar and stage the verified skeletons as
app assets. The standalone candidate remains a CPU + HTP bundle for local
qualification and carries its own primary library.

After inspecting the same-run archives and obtaining the separate publication
decision, use `publish_prepared.yml` with `publish_approved=true`. See the
[release version policy](release_version_policy.md#publishing-a-qualified-preparation-without-rebuilding).
Direct release runs publish the existing inventory without Hexagon.

## App qualification

For a target SDK 31+ app, declare `libcdsprpc.so` as an optional
`<uses-native-library>` under `<application>`. Package the arm64 host module
as a native library. Copy the matching DSP asset to an app-private directory
after verifying its manifest hash. Set `ADSP_LIBRARY_PATH` before loading
FastRPC or registering the HTP backend. Use a fresh process if initialization
must be repeated with different assets.

Qualification needs signed stock-device APK evidence for both SM8650 (v75)
and SM8750 (v79), including CPU and HTP runs with the same pinned model. Grade
actual FastRPC session and DSP cycles together with completed decode. Check
that missing and stale assets refuse HTP. The presence of a skeleton in the
bundle does not qualify its DSP version. The Dart hook and runtime contract
are tracked in [llamadart#2553](https://github.com/leehack/llamadart/issues/2553).

## Session startup rollback

Pinned llama.cpp aborts the process when `dspqueue_close` or `htp_iface_stop`
fails in `ggml_hexagon_session::release()`. During session construction that
rollback ran after a failed `dspqueue_export` (or after a failed sibling of a
multi-session group), so a FastRPC cleanup error hid the startup error that
`llama_dart_ggml_backend_dev_init` should report
([#264](https://github.com/leehack/llamadart-native/issues/264)).

Patch `0010-hexagon-startup-rollback.patch` marks a session as started only
after its constructor succeeds. Before that, a failed `dspqueue_close` or
`htp_iface_stop` is logged as `startup rollback: ... failed` and the rollback
continues; a group rollback also demotes the sessions that had already started.
A fully constructed session keeps the upstream abort on its destructor path.
The maintainer approved the patch-eligibility exception for 0010
(`patches/llama.cpp/README.md`, "Exception for native #264").

`llamadart_hexagon_startup_test` links the pinned (patched) Hexagon host source
against stubbed FastRPC calls on Linux and macOS hosts. Its `cleanup-ok`,
`cleanup-fail` and `group-rollback` scenarios must return no backend, the
original `dspqueue export failed` error and a close of every queue and handle.
`constructed-abort` runs a successfully constructed session in a child process
with a failing `dspqueue_close` and requires the upstream `GGML_ABORT`. Without
the patch the `cleanup-fail` and `group-rollback` scenarios abort. The Android
candidate fails validation when `libggml-hexagon.so` lacks the patch marker.
Remove the patch when upstream stops aborting during startup rollback.

Device qualification of the candidate must cover the rollback path the host
test cannot: after a failed `htp_iface_stop` during startup rollback (a demoted
sibling or the group parent), teardown now unmaps and frees the session buffers
and closes the handle where upstream aborted. Confirm on a device that this
leaves no stuck DSP state or leaked mapping, and that the next session start
succeeds.
