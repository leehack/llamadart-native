#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
ndk_version="$(python3 -c 'import sys; sys.path.insert(0, "tools"); import android_hexagon as h; print(h.NDK_VERSION)')"
image="$(python3 -c 'import sys; sys.path.insert(0, "tools"); import android_hexagon as h; print(h.TOOLCHAIN_IMAGE)')"
ndk="${ANDROID_NDK_HOME:?Select the Linux Android NDK r28c directory}"
tag="${1:?Pass the version associated with the candidate archive}"
[[ "$tag" =~ ^(v[0-9]+\.[0-9]+\.[0-9]+|b[1-9][0-9]*)(-[1-9][0-9]*)?$ ]]
grep -Fx "Pkg.Revision = $ndk_version" "$ndk/source.properties"

docker run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PWD,dst=/workspace" \
  --mount "type=bind,src=$ndk,dst=/owner-ndk,readonly" \
  --workdir /workspace --entrypoint /bin/bash \
  --env HOME=/tmp --env ANDROID_NDK_HOME=/owner-ndk \
  --env ANDROID_NDK_ROOT=/owner-ndk --env ANDROID_NDK=/owner-ndk \
  --env "HEXAGON_CANDIDATE_TAG=$tag" --env "HEXAGON_BUILD_JOBS=${HEXAGON_BUILD_JOBS:-4}" \
  "$image" -c '
    set -euo pipefail
    python3 tools/build.py android --abi arm64-v8a --backend hexagon --jobs "$HEXAGON_BUILD_JOBS"
    llvm="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
    out="bin/android/arm64-hexagon"
    python3 tools/validate_android_artifacts.py --readelf "$llvm/llvm-readelf" --hexagon "$out"
    python3 tools/validate_exports.py --format readelf --tool "$llvm/llvm-readelf" "$out/libllamadart.so"
    python3 tools/validate_build_identity.py "$out/libllamadart.so"
    python3 tools/validate_android_cpu_isa.py --objdump "$llvm/llvm-objdump" --readelf "$llvm/llvm-readelf" \
      --llama-source third_party/llama.cpp \
      --kleidiai-source build/android-arm64-v8a-hexagon-android_armv8.2_2/_deps/kleidiai-src \
      "$out/libggml-cpu-android_armv8.2_2.so"
    disassembly="$(mktemp)"
    trap "rm -f -- \"$disassembly\"" EXIT
    "$llvm/llvm-objdump" -d "$out/libggml-cpu-android_armv8.0_1.so" > "$disassembly"
    if grep -Eiq "stlurh?|stlurb" "$disassembly"; then
      echo "Found unsupported armv8.4-a LRCPC2 STLUR instructions in the baseline CPU module" >&2
      exit 1
    fi

    archive="artifacts/hexagon-candidate/llamadart-native-android-arm64-hexagon-$HEXAGON_CANDIDATE_TAG.tar.gz"
    PYTHONPATH=tools python3 - "$out" "$archive" <<\PY
from pathlib import Path
import sys

import android_hexagon
import build

android_hexagon.pack_archive(Path(sys.argv[1]), Path(sys.argv[2]), build.android_arm64_cpu_variant_libs())
PY
    python3 tools/validate_android_artifacts.py --readelf "$llvm/llvm-readelf" --hexagon-archive "$archive"
    (
      cd "$(dirname "$archive")"
      sha256sum "$(basename "$archive")" > SHA256SUMS
    )
  '
