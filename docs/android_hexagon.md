# Experimental Android arm64 Hexagon candidate

Publication is gated on maintainer confirmation of the Qualcomm Hexagon SDK
Community Edition 6.7.0.0 agreement for hosted CI and distribution of the
generated FastRPC stub and DSP skeletons. The maintainer approved the
qualification build in [#260](https://github.com/leehack/llamadart-native/issues/260#issuecomment-7326932721).
The [Qualcomm catalog](https://softwarecenter.qualcomm.com/catalog/item/Hexagon_SDK?version=6.7.0.0)
links the vendor distribution. The [public SDK repack](https://github.com/snapdragon-toolchain/hexagon-sdk/releases/tag/v6.7.0.0)
contains third-party notices that refer Qualcomm terms to a separate agreement.

The pinned llama.cpp source uses Snapdragon toolchain images in the public
[Snapdragon build](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/.github/workflows/build-and-test-snapdragon.yml)
and [Android build](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/.github/workflows/build-android.yml)
workflows and describes the toolchain in its
[Snapdragon guide](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/docs/backend/snapdragon/README.md).
Upstream describes Hexagon as experimental.

## Build and layout

Select Linux Android NDK r28c (`28.2.13676358`) with `ANDROID_NDK_HOME`
and run `tools/build_android_hexagon_candidate.sh <native-tag>` on a Linux
Docker host with all submodules initialized. The helper selects the pinned
linux/amd64 Snapdragon toolchain image and passes r28c to CMake for Android
arm64/API 28. The image supplies Hexagon SDK CE 6.7.0.0 and tools 21.0.04.

The helper invokes `tools/build.py android --abi arm64-v8a --backend hexagon`.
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

GitHub Actions stores a tag-coupled candidate and its SHA-256 separately from
the native release assets. The release workflow accepts `prepare_android_hexagon=true`
for qualification with `publish_release=false`. The prepared-release importer
refuses a source run that built a Hexagon candidate.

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
