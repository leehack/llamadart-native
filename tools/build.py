#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
from fnmatch import fnmatch
from functools import lru_cache
from pathlib import Path
from typing import NoReturn

import android_hexagon
import expected_tts_model_types
import openvino_sdk
import windows_runtime

REPO_ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY_DIR = REPO_ROOT / "third_party"
OPENCL_HEADERS_DIR = THIRD_PARTY_DIR / "OpenCL-Headers"
OPENCL_LOADER_DIR = THIRD_PARTY_DIR / "OpenCL-ICD-Loader"
OPENCL_STUB_DIR = THIRD_PARTY_DIR / "opencl-stubs"
SPIRV_HEADERS_DIR = THIRD_PARTY_DIR / "SPIRV-Headers"
VULKAN_HEADERS_DIR = THIRD_PARTY_DIR / "Vulkan-Headers"
BIN_DIR = REPO_ROOT / "bin"
BUILD_ROOT = REPO_ROOT / "build"


APPLE_TARGETS = {
    "macos-arm64": ("macos-arm64", BIN_DIR / "macos/arm64"),
    "macos-x86_64": ("macos-x86_64", BIN_DIR / "macos/x86_64"),
    "macos-x64": ("macos-x86_64", BIN_DIR / "macos/x86_64"),
    "ios-device-arm64": ("ios-device-arm64", BIN_DIR / "ios/arm64"),
    "ios-sim-arm64": ("ios-sim-arm64", BIN_DIR / "ios/arm64-sim"),
    "ios-sim-x86_64": ("ios-sim-x86_64", BIN_DIR / "ios/x86_64-sim"),
    "ios-sim-x64": ("ios-sim-x86_64", BIN_DIR / "ios/x86_64-sim"),
}

ANDROID_ABI_ALIASES = {
    "arm64-v8a": "arm64-v8a",
    "arm64": "arm64-v8a",
    "x86_64": "x86_64",
    "x64": "x86_64",
}

ANDROID_OUT_ARCH = {"arm64-v8a": "arm64", "x86_64": "x64"}
ANDROID_ARCH_PATH = {"arm64-v8a": "aarch64-linux-android", "x86_64": "x86_64-linux-android"}
ANDROID_FLEXIBLE_PAGE_SIZES = "ON"
ANDROID_FLEXIBLE_PAGE_SIZES_ARG = f"-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES={ANDROID_FLEXIBLE_PAGE_SIZES}"
ANDROID_PRAGMA_WARN_SUPPRESS = "-Wno-#pragma-messages"
ANDROID_OPENCL_LOADER_WARN_SUPPRESS = "-Wno-#pragma-messages -Wno-typedef-redefinition"
ANDROID_ARM64_CPU_VARIANTS = (
    ("android_armv8.0_1", "armv8-a", ()),
    ("android_armv8.2_1", "armv8.2-a+dotprod", ("GGML_USE_DOTPROD",)),
    (
        "android_armv8.2_2",
        "armv8.2-a+dotprod+fp16",
        ("GGML_USE_DOTPROD", "GGML_USE_FP16_VECTOR_ARITHMETIC"),
    ),
    (
        "android_armv8.6_1",
        "armv8.6-a+dotprod+fp16+i8mm",
        ("GGML_USE_DOTPROD", "GGML_USE_FP16_VECTOR_ARITHMETIC", "GGML_USE_MATMUL_INT8"),
    ),
    (
        "android_armv9.0_1",
        "armv8.6-a+dotprod+fp16+i8mm+sve2",
        (
            "GGML_USE_DOTPROD",
            "GGML_USE_FP16_VECTOR_ARITHMETIC",
            "GGML_USE_MATMUL_INT8",
            "GGML_USE_SVE2",
        ),
    ),
    (
        "android_armv9.2_1",
        "armv9.2-a+dotprod+fp16+sve+i8mm+sme",
        (
            "GGML_USE_DOTPROD",
            "GGML_USE_FP16_VECTOR_ARITHMETIC",
            "GGML_USE_SVE",
            "GGML_USE_MATMUL_INT8",
            "GGML_USE_SME",
        ),
    ),
    (
        "android_armv9.2_2",
        "armv9.2-a+dotprod+fp16+sve+i8mm+sve2+sme",
        (
            "GGML_USE_DOTPROD",
            "GGML_USE_FP16_VECTOR_ARITHMETIC",
            "GGML_USE_SVE",
            "GGML_USE_MATMUL_INT8",
            "GGML_USE_SVE2",
            "GGML_USE_SME",
        ),
    ),
)


def android_arm64_cpu_variant_libs() -> tuple[str, ...]:
    return tuple(f"libggml-cpu-{variant_name}.so" for variant_name, _arch, _features in ANDROID_ARM64_CPU_VARIANTS)


# The armv8.0 baseline keeps the unsuffixed libggml-cpu.so name, which every
# llamadart loader path already opens. ggml_backend_load_all_from_path() picks
# the highest-scoring libggml-cpu-*.so the CPU supports and falls back to that
# baseline when none scores. SVE variants are left out until their ggml SVE
# paths and KleidiAI dispatch have their own audit.
# An I8MM build disables llamafile SGEMM, which regresses F16 and F32 prefill
# (#137). KleidiAI can still use I8MM kernels via its runtime feature probe.
LINUX_ARM64_CPU_VARIANTS = (
    (
        "linux_armv8.2_2",
        "armv8.2-a+dotprod+fp16",
        ("GGML_USE_DOTPROD", "GGML_USE_FP16_VECTOR_ARITHMETIC"),
    ),
)
# Lanes whose payload ships libggml-cpu.so; the others package one backend module.
LINUX_ARM64_CPU_VARIANT_BACKENDS = ("full", "cpu", "vulkan")


def linux_arm64_cpu_variant_libs() -> tuple[str, ...]:
    return tuple(f"libggml-cpu-{variant_name}.so" for variant_name, _arch, _features in LINUX_ARM64_CPU_VARIANTS)


WINDOWS_VCPKG_TRIPLETS = {"x64": "x64-windows", "arm64": "arm64-windows"}
ANDROID_BACKENDS = ("full", "vulkan", "opencl", "hexagon")
LINUX_BACKENDS = ("full", "cpu", "vulkan", "cuda", "hip", "blas", "openvino")
WINDOWS_BACKENDS = ("full", "vulkan", "cuda", "blas")

def fail(message: str) -> NoReturn:
    raise SystemExit(message)


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd))
    effective_env = (env.copy() if env is not None else os.environ.copy())
    effective_env.setdefault("CCACHE_DIR", str(REPO_ROOT / ".ccache"))
    subprocess.run(cmd, cwd=REPO_ROOT, env=effective_env, check=True)


@lru_cache(maxsize=1)
def load_cmake_presets() -> dict:
    presets_path = REPO_ROOT / "CMakePresets.json"
    try:
        return json.loads(presets_path.read_text(encoding="utf-8"))
    except Exception as exc:
        fail(f"Failed to read {presets_path}: {exc}")


def resolve_build_dir_for_preset(preset: str) -> Path:
    data = load_cmake_presets()
    for cfg in data.get("configurePresets", []):
        if cfg.get("name") != preset:
            continue
        binary_dir = cfg.get("binaryDir")
        if not binary_dir:
            return BUILD_ROOT / preset
        resolved = binary_dir.replace("${sourceDir}", str(REPO_ROOT)).replace("${presetName}", preset)
        return Path(resolved)
    return BUILD_ROOT / preset


def ensure_submodule(path: Path, error: str) -> None:
    if not path.is_file():
        fail(error)


def ensure_vulkan_header_submodules() -> None:
    ensure_submodule(
        VULKAN_HEADERS_DIR / "include/vulkan/vulkan.h",
        "Missing submodule: third_party/Vulkan-Headers. Run: git submodule update --init --recursive",
    )
    ensure_submodule(
        SPIRV_HEADERS_DIR / "include/spirv/unified1/spirv.hpp",
        "Missing submodule: third_party/SPIRV-Headers. Run: git submodule update --init --recursive",
    )



def clean_build_dir(preset: str, clean: bool) -> Path:
    build_dir = resolve_build_dir_for_preset(preset)
    if clean and build_dir.exists():
        shutil.rmtree(build_dir)
    return build_dir


def expected_tts_model_types_arg() -> str:
    mask = expected_tts_model_types.expected_model_types(
        THIRD_PARTY_DIR / "llama.cpp", REPO_ROOT / "src/llama_dart_wrapper.h", require_floor=True,
    )
    return f"-DLLAMADART_EXPECTED_TTS_MODEL_TYPES=0x{mask:x}"


def configure_and_build(
    preset: str,
    *,
    jobs: int | None,
    extra_cmake_args: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> Path:
    configure_cmd = ["cmake", "--preset", preset, expected_tts_model_types_arg()]
    if extra_cmake_args:
        configure_cmd.extend(extra_cmake_args)
    run(configure_cmd, env=env)

    build_cmd = ["cmake", "--build", "--preset", preset]
    if jobs and jobs > 0:
        build_cmd.extend(["--parallel", str(jobs)])
    run(build_cmd, env=env)
    return resolve_build_dir_for_preset(preset)


def configure_and_build_dir(
    build_dir: Path,
    *,
    jobs: int | None,
    cmake_args: list[str],
    build_target: str | None = None,
    env: dict[str, str] | None = None,
) -> Path:
    configure_cmd = ["cmake", "-S", str(REPO_ROOT), "-B", str(build_dir), "-G", "Ninja"]
    configure_cmd.extend([expected_tts_model_types_arg(), *cmake_args])
    run(configure_cmd, env=env)

    build_cmd = ["cmake", "--build", str(build_dir)]
    if build_target:
        build_cmd.extend(["--target", build_target])
    if jobs and jobs > 0:
        build_cmd.extend(["--parallel", str(jobs)])
    run(build_cmd, env=env)
    return build_dir


def detect_linux_arch() -> str:
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64", "x64"):
        return "x64"
    if machine in ("aarch64", "arm64"):
        return "arm64"
    fail(f"Unsupported host architecture '{machine}' for Linux builds")


def cmake_cache_args(cache_vars: dict[str, str]) -> list[str]:
    return [f"-D{key}={value}" for key, value in cache_vars.items()]


def linux_backend_cache_vars(arch: str, backend: str) -> dict[str, str]:
    if backend in ("cuda", "hip", "openvino") and arch != "x64":
        fail(f"Linux {backend} backend build is only available for x64")

    cache_vars: dict[str, str] = {
        "GGML_VULKAN": "OFF",
        "GGML_OPENCL": "OFF",
        "GGML_OPENVINO": "ON" if backend == "openvino" else "OFF",
        "GGML_CUDA": "OFF",
        "GGML_HIP": "OFF",
        "GGML_BLAS": "OFF",
        "GGML_ZENDNN": "OFF",
        "GGML_CPU_KLEIDIAI": "ON" if arch == "arm64" else "OFF",
    }

    if backend in ("full", "vulkan"):
        cache_vars["GGML_VULKAN"] = "ON"
    if (backend == "full" and arch == "x64") or backend == "cuda":
        cache_vars["GGML_CUDA"] = "ON"
    if backend == "hip":
        cache_vars["GGML_HIP"] = "ON"
    if backend in ("full", "blas"):
        cache_vars["GGML_BLAS"] = "ON"
        cache_vars["GGML_BLAS_VENDOR"] = "OpenBLAS"

    return cache_vars


def android_backend_cache_vars(abi: str, backend: str) -> dict[str, str]:
    cache_vars: dict[str, str] = {
        "GGML_VULKAN": "OFF",
        "GGML_OPENCL": "OFF",
        "GGML_CPU_ALL_VARIANTS": "OFF",
        "GGML_CPU_KLEIDIAI": "ON" if abi == "arm64-v8a" else "OFF",
    }

    if backend in ("full", "vulkan"):
        cache_vars["GGML_VULKAN"] = "ON"
    if backend in ("full", "opencl"):
        cache_vars["GGML_OPENCL"] = "ON"

    return cache_vars


def android_backend_enabled(backend: str, candidate: str) -> str:
    return "ON" if backend in ("full", candidate) else "OFF"


def android_base_cmake_args(abi: str, ndk: Path) -> list[str]:
    return [
        f"-DCMAKE_TOOLCHAIN_FILE={ndk / 'build/cmake/android.toolchain.cmake'}",
        f"-DANDROID_ABI={abi}",
        "-DANDROID_PLATFORM=android-28",
        # The NDK default, named so that it cannot change unnoticed. The
        # libraries share one copy of the C++ runtime because libggml-base.so
        # exports it and the others link against that library, which
        # validate_android_artifacts.py checks. c++_shared would add
        # libc++_shared.so to the bundle, where it clashes with the copy of
        # another plugin or NDK in the same app.
        "-DANDROID_STL=c++_static",
        ANDROID_FLEXIBLE_PAGE_SIZES_ARG,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=ON",
        "-DGGML_BACKEND_DL=ON",
        "-DGGML_HEXAGON=OFF",
        "-DGGML_NATIVE=OFF",
        "-DCMAKE_SHARED_LINKER_FLAGS=-s",
        "-DGGML_OPENMP=OFF",
        "-DGGML_LLAMAFILE=OFF",
        # v1.1.0 defaults this ON: the OpenCL backend would try to load a
        # libadreno-opencl-kernels.so that no bundle ships. v1.0.0 had no such path.
        "-DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF",
        f"-DCMAKE_C_FLAGS={ANDROID_PRAGMA_WARN_SUPPRESS}",
        f"-DCMAKE_CXX_FLAGS={ANDROID_PRAGMA_WARN_SUPPRESS}",
    ]


def android_vulkan_glslc(ndk: Path, env: dict[str, str]) -> Path | None:
    # The NDK's glslc (shaderc v2022.3 through r29) lacks GL_KHR_cooperative_matrix,
    # which llama.cpp v0.5.0 needs unconditionally (ggml-org/llama.cpp#29373).
    # Drop the release override once a pinned upstream gates those shaders.
    override = env.get("ANDROID_VULKAN_GLSLC")
    if override:
        glslc = Path(override)
        if not glslc.is_file():
            fail(f"ANDROID_VULKAN_GLSLC does not name a file: {glslc}")
        return glslc
    return find_file_with_suffix(ndk, "glslc") or find_file_with_suffix(ndk, "glslc.exe")


def android_configure_args(
    abi: str,
    *,
    build_dir: Path,
    ndk: Path,
    env: dict[str, str],
    cache_vars: dict[str, str],
    jobs: int | None,
) -> list[str]:
    cmake_args = android_base_cmake_args(abi, ndk)
    cmake_args.extend(cmake_cache_args(cache_vars))

    if cache_vars["GGML_VULKAN"] == "ON":
        ensure_vulkan_header_submodules()
        toolchain = build_dir / "android-host-toolchain.cmake"
        write_android_host_toolchain(toolchain)
        cmake_args.append(f"-DGGML_VULKAN_SHADERS_GEN_TOOLCHAIN={toolchain}")

        glslc = android_vulkan_glslc(ndk, env)
        if glslc:
            cmake_args.append(f"-DVulkan_GLSLC_EXECUTABLE={glslc}")

        arch_path = ANDROID_ARCH_PATH[abi]
        vulkan_lib = find_file_with_suffix(ndk, "libvulkan.so", contains=f"/{arch_path}/28/")
        if not vulkan_lib:
            vulkan_lib = find_file_with_suffix(ndk, "libvulkan.so", contains=f"/{arch_path}/")
        if not vulkan_lib:
            fail(f"Could not find libvulkan.so in NDK for ABI {abi}")

        cmake_args.extend(
            [
                f"-DVulkan_LIBRARY={vulkan_lib}",
                f"-DVulkan_INCLUDE_DIR={VULKAN_HEADERS_DIR / 'include'}",
            ]
        )

    if cache_vars["GGML_OPENCL"] == "ON":
        opencl_include, opencl_lib = resolve_android_opencl(abi, ndk, build_dir, env, jobs)
        cmake_args.extend(
            [
                f"-DOpenCL_INCLUDE_DIR={opencl_include}",
                f"-DOpenCL_LIBRARY={opencl_lib}",
            ]
        )

    return cmake_args


def build_android_arm64_cpu_variant(
    variant_name: str,
    arm_arch: str,
    required_features: tuple[str, ...],
    *,
    build_dir: Path,
    ndk: Path,
    env: dict[str, str],
    jobs: int | None,
) -> Path:
    cache_vars = {
        "GGML_VULKAN": "OFF",
        "GGML_OPENCL": "OFF",
        "GGML_CPU_ALL_VARIANTS": "OFF",
        "GGML_CPU_KLEIDIAI": "ON",
        "GGML_CPU_ARM_ARCH": arm_arch,
        "LLAMADART_CPU_REQUIRED_FEATURES": ";".join(required_features),
    }
    cmake_args = android_configure_args(
        "arm64-v8a",
        build_dir=build_dir,
        ndk=ndk,
        env=env,
        cache_vars=cache_vars,
        jobs=jobs,
    )
    built_dir = configure_and_build_dir(
        build_dir,
        jobs=jobs,
        cmake_args=cmake_args,
        build_target="ggml-cpu",
        env=env,
    )
    cpu_lib = built_dir / "bin/libggml-cpu.so"
    if not cpu_lib.is_file():
        fail(f"Missing rebuilt CPU variant for {variant_name}: {cpu_lib}")
    return cpu_lib


def build_android_arm64_abi(args: argparse.Namespace, env: dict[str, str]) -> None:
    abi = "arm64-v8a"
    backend = args.backend
    ndk = Path(env["ANDROID_NDK_HOME"])

    # Build Android arm64 CPU variants in isolated configurations so shared
    # Kleidi source files do not inherit the highest ISA flags across the
    # entire variant matrix in a single CMake configure.
    primary_build_dir = BUILD_ROOT / f"android-{abi}-{backend}-primary"
    if args.clean and primary_build_dir.exists():
        shutil.rmtree(primary_build_dir)

    primary_cache_vars = {
        "GGML_VULKAN": android_backend_enabled(backend, "vulkan"),
        "GGML_OPENCL": android_backend_enabled(backend, "opencl"),
        "GGML_CPU_ALL_VARIANTS": "OFF",
        "GGML_CPU_KLEIDIAI": "ON",
        "GGML_CPU_ARM_ARCH": ANDROID_ARM64_CPU_VARIANTS[0][1],
        "LLAMADART_CPU_REQUIRED_FEATURES": ";".join(ANDROID_ARM64_CPU_VARIANTS[0][2]),
    }
    if backend == "hexagon":
        try:
            primary_cache_vars.update(android_hexagon.cache_vars(ndk, env))
        except ValueError as error:
            fail(str(error))
    primary_args = android_configure_args(
        abi,
        build_dir=primary_build_dir,
        ndk=ndk,
        env=env,
        cache_vars=primary_cache_vars,
        jobs=args.jobs,
    )
    built_dir = configure_and_build_dir(
        primary_build_dir,
        jobs=args.jobs,
        cmake_args=primary_args,
        env=env,
    )

    out_dir = BIN_DIR / "android" / ("arm64-hexagon" if backend == "hexagon" else "arm64")
    copy_runtime_libraries(built_dir, out_dir, exclude_prefixes=("libggml-htp-",))

    variant_libs = android_arm64_cpu_variant_libs()

    baseline_cpu = out_dir / "libggml-cpu.so"
    if not baseline_cpu.is_file():
        fail(f"Missing baseline Android CPU backend after primary build: {baseline_cpu}")
    copy_output(baseline_cpu, out_dir / variant_libs[0])
    baseline_cpu.unlink()

    for (variant_name, arm_arch, required_features), variant_lib in zip(ANDROID_ARM64_CPU_VARIANTS[1:], variant_libs[1:]):
        variant_build_dir = BUILD_ROOT / f"android-{abi}-{backend}-{variant_name}"
        if args.clean and variant_build_dir.exists():
            shutil.rmtree(variant_build_dir)
        cpu_lib = build_android_arm64_cpu_variant(
            variant_name,
            arm_arch,
            required_features,
            build_dir=variant_build_dir,
            ndk=ndk,
            env=env,
            jobs=args.jobs,
        )
        copy_output(cpu_lib, out_dir / variant_lib)

    if backend == "hexagon":
        try:
            android_hexagon.stage_assets(built_dir, out_dir, Path(env["HEXAGON_SDK_ROOT"]))
        except ValueError as error:
            fail(str(error))


def windows_backend_cache_vars(arch: str, backend: str) -> dict[str, str]:
    if backend == "cuda" and arch != "x64":
        fail("Windows cuda backend build is only available for x64")

    cache_vars: dict[str, str] = {
        "GGML_VULKAN": "OFF",
        "GGML_OPENCL": "OFF",
        "GGML_CUDA": "OFF",
        "GGML_BLAS": "OFF",
        "GGML_CPU_KLEIDIAI": "ON" if arch == "arm64" else "OFF",
    }

    if backend in ("full", "vulkan"):
        cache_vars["GGML_VULKAN"] = "ON"
    if backend in ("full", "cuda"):
        cache_vars["GGML_CUDA"] = "ON"
    if backend in ("full", "blas"):
        cache_vars["GGML_BLAS"] = "ON"
        cache_vars["GGML_BLAS_VENDOR"] = "OpenBLAS"

    return cache_vars


def detect_android_ndk() -> Path | None:
    env_ndk = os.environ.get("ANDROID_NDK_HOME")
    if env_ndk:
        p = Path(env_ndk).expanduser()
        if p.exists():
            return p

    sdk_roots = []
    for key in ("ANDROID_SDK_ROOT", "ANDROID_HOME"):
        value = os.environ.get(key)
        if value:
            sdk_roots.append(Path(value).expanduser())
    sdk_roots.extend(
        [
            Path("~/Library/Android/sdk").expanduser(),
            Path("~/Android/Sdk").expanduser(),
            Path("/usr/local/lib/android/sdk"),
        ]
    )

    for root in sdk_roots:
        ndk_root = root / "ndk"
        if ndk_root.is_dir():
            versions = sorted([p for p in ndk_root.iterdir() if p.is_dir()], reverse=True)
            if versions:
                return versions[0]

    legacy = Path("/usr/local/lib/android/sdk/ndk-bundle")
    if legacy.is_dir():
        return legacy
    return None


def find_file_with_suffix(root: Path, suffix: str, *, contains: str | None = None) -> Path | None:
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if not str(p).endswith(suffix):
            continue
        if contains and contains not in str(p):
            continue
        return p
    return None


def infer_vulkan_sdk(path_hint: str | None) -> Path | None:
    if path_hint:
        p = Path(path_hint).expanduser()
        if p.exists():
            return p

    env_sdk = os.environ.get("VULKAN_SDK")
    if env_sdk:
        p = Path(env_sdk).expanduser()
        if p.exists():
            return p

    glslc = shutil.which("glslc") or shutil.which("glslc.exe")
    if glslc:
        glslc_path = Path(glslc).resolve()
        for parent in (glslc_path.parent, glslc_path.parent.parent):
            include_dir = parent / "Include" / "vulkan" / "vulkan.h"
            lib_dir = parent / "Lib"
            if include_dir.exists() or lib_dir.exists():
                return parent
    return None


def detect_vcpkg_root() -> Path | None:
    for key in ("VCPKG_ROOT", "VCPKG_INSTALLATION_ROOT"):
        value = os.environ.get(key)
        if not value:
            continue
        root = Path(value).expanduser()
        if root.is_dir():
            return root
    for candidate in (Path("C:/vcpkg"), Path("C:/tools/vcpkg")):
        if candidate.is_dir():
            return candidate
    return None


def abi_env_key(abi: str) -> str:
    return abi.upper().replace("-", "_")


def build_android_opencl_loader(abi: str, ndk: Path, build_dir: Path, env: dict[str, str], jobs: int | None) -> Path | None:
    if not OPENCL_LOADER_DIR.joinpath("CMakeLists.txt").is_file():
        return None
    if not OPENCL_HEADERS_DIR.joinpath("CL/cl.h").is_file():
        return None

    loader_build = build_dir / "opencl-loader"
    loader_build.mkdir(parents=True, exist_ok=True)

    toolchain_file = ndk / "build/cmake/android.toolchain.cmake"
    configure_cmd = [
        "cmake",
        "-S",
        str(OPENCL_LOADER_DIR),
        "-B",
        str(loader_build),
        "-G",
        "Ninja",
        f"-DCMAKE_TOOLCHAIN_FILE={toolchain_file}",
        f"-DANDROID_ABI={abi}",
        "-DANDROID_PLATFORM=android-28",
        ANDROID_FLEXIBLE_PAGE_SIZES_ARG,
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_C_FLAGS={ANDROID_OPENCL_LOADER_WARN_SUPPRESS}",
        "-DENABLE_OPENCL_LAYERS=OFF",
        "-DENABLE_OPENCL_LAYERINFO=OFF",
        f"-DOPENCL_ICD_LOADER_HEADERS_DIR={OPENCL_HEADERS_DIR}",
        "-DOPENCL_ICD_LOADER_BUILD_TESTING=OFF",
        "-DBUILD_TESTING=OFF",
    ]
    run(configure_cmd, env=env)

    build_cmd = ["cmake", "--build", str(loader_build), "--config", "Release"]
    if jobs and jobs > 0:
        build_cmd.extend(["--parallel", str(jobs)])
    run(build_cmd, env=env)

    return find_file_with_suffix(loader_build, "libOpenCL.so")


def resolve_android_opencl(abi: str, ndk: Path, build_dir: Path, env: dict[str, str], jobs: int | None) -> tuple[Path, Path]:
    env_key = abi_env_key(abi)
    include_env = os.environ.get("OPENCL_INCLUDE_DIR")
    lib_env = os.environ.get(f"OPENCL_LIBRARY_ANDROID_{env_key}")

    include_candidates: list[Path] = []
    if include_env:
        include_candidates.append(Path(include_env).expanduser())
    include_candidates.extend([OPENCL_HEADERS_DIR, OPENCL_STUB_DIR / "include"])

    opencl_include: Path | None = None
    for include_dir in include_candidates:
        if include_dir.joinpath("CL/cl.h").is_file():
            opencl_include = include_dir
            break

    if lib_env:
        opencl_lib = Path(lib_env).expanduser()
        if not opencl_lib.is_file():
            fail(f"OPENCL_LIBRARY_ANDROID_{env_key} is set but file does not exist: {opencl_lib}")
    else:
        arch_path = ANDROID_ARCH_PATH[abi]
        opencl_lib = find_file_with_suffix(ndk, "libOpenCL.so", contains=f"/{arch_path}/")
        if not opencl_lib:
            prebuilt = OPENCL_STUB_DIR / "android" / abi / "libOpenCL.so"
            if prebuilt.is_file():
                opencl_lib = prebuilt
        if not opencl_lib:
            opencl_lib = build_android_opencl_loader(abi, ndk, build_dir, env, jobs)

        if not opencl_lib:
            fail(
                "Could not resolve Android OpenCL library.\n"
                "Provide one of:\n"
                f"- env OPENCL_LIBRARY_ANDROID_{env_key}=/path/to/libOpenCL.so\n"
                "- repo path third_party/opencl-stubs/android/<abi>/libOpenCL.so\n"
                "- third_party/OpenCL-ICD-Loader + third_party/OpenCL-Headers submodules for auto-build"
            )

    if not opencl_include:
        fail(
            "Could not resolve OpenCL headers (missing CL/cl.h).\n"
            "Provide one of:\n"
            "- env OPENCL_INCLUDE_DIR=/path/to/opencl-headers\n"
            "- third_party/OpenCL-Headers submodule\n"
            "- third_party/opencl-stubs/include"
        )

    return opencl_include, opencl_lib


def is_runtime_library(path: Path) -> bool:
    name = path.name.lower()
    if not path.is_file():
        return False

    is_linux_shared_object = name.endswith(".so") or ".so." in name
    if not (name.endswith(".dll") or name.endswith(".dylib") or is_linux_shared_object):
        return False

    prefixes = (
        "llamadart",
        "llama",
        "ggml",
        "mtmd",
        "libllamadart",
        "libllama",
        "libggml",
        "libmtmd",
    )
    return any(name.startswith(p) for p in prefixes)


def collect_runtime_libraries(build_dir: Path, exclude_prefixes: tuple[str, ...] = ()) -> list[Path]:
    selected: dict[str, Path] = {}
    for p in sorted(build_dir.rglob("*")):
        if p.name.startswith(exclude_prefixes) or not is_runtime_library(p):
            continue
        selected[p.name] = p

    if not selected:
        fail(f"No runtime libraries found under {build_dir}")

    return [selected[k] for k in sorted(selected)]


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_output(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst, follow_symlinks=False)
    print(f"Built: {dst.relative_to(REPO_ROOT)}")


def copy_runtime_libraries(
    build_dir: Path, out_dir: Path, *, exclude_prefixes: tuple[str, ...] = ()
) -> None:
    libs = collect_runtime_libraries(build_dir, exclude_prefixes)
    libs.extend(collect_windows_runtime_dependencies(libs))
    unique: dict[str, Path] = {}
    for lib in libs:
        key = lib.name.lower()
        if key not in unique:
            unique[key] = lib
    libs = [unique[k] for k in sorted(unique)]

    reset_dir(out_dir)

    for src in libs:
        copy_output(src, out_dir / src.name)

    print(f"Copied {len(libs)} runtime libraries to {out_dir.relative_to(REPO_ROOT)}")


def collect_windows_runtime_dependencies(primary_libs: list[Path]) -> list[Path]:
    if platform.system().lower() != "windows":
        return []

    if not primary_libs:
        return []

    arch = windows_runtime.read_pe(primary_libs[0]).machine
    roots = build_windows_dependency_search_roots(primary_libs)
    resolved: dict[str, Path] = {}
    missing: set[str] = set()
    queue: list[Path] = list(primary_libs)
    visited_paths: set[str] = set()

    while queue:
        current = queue.pop(0)
        current_key = str(current).lower()
        if current_key in visited_paths:
            continue
        visited_paths.add(current_key)

        for dep in sorted(read_windows_dependents(current)):
            dep_key = dep.lower()
            if dep_key in resolved:
                continue
            candidate = resolve_windows_dependency(dep, roots, arch)
            if candidate is None:
                missing.add(dep)
                continue
            resolved[dep_key] = candidate
            queue.append(candidate)

    if missing:
        fail(
            "Missing Windows runtime dependencies required by backend modules: "
            + ", ".join(sorted(missing))
            + ". Visual C++ and OpenMP runtime DLLs come only from "
            + f"%VCToolsRedistDir%\\{arch}\\Microsoft.VC*.CRT or Microsoft.VC*.OpenMP, and debug runtimes "
            + "and the LLVM OpenMP runtime (libomp140) are never bundled; "
            + "add a library Windows provides to windows_runtime.OS_PROVIDED_DLLS."
            + unredistributable_copies(missing)
        )

    for dep_key in sorted(resolved):
        print(f"Windows runtime dependency {dep_key}: {resolved[dep_key]}")
    return [resolved[k] for k in sorted(resolved)]


def unredistributable_copies(names: set[str]) -> str:
    vs_dir = os.environ.get("VSINSTALLDIR")
    redist = [name for name in names if windows_runtime.is_vc_redistributable(name)]
    if not vs_dir or not redist:
        return ""
    copies = sorted(
        str(path)
        for name in redist
        for path in (Path(vs_dir) / "VC").rglob(name)
    )
    return " Copies outside the redistributable folders: " + (", ".join(copies) or "none") + "."


def read_windows_dependents(dll_path: Path) -> set[str]:
    return {
        name
        for name in windows_runtime.read_pe(dll_path).all_imports()
        if not windows_runtime.is_os_provided(name)
    }


def build_windows_dependency_search_roots(primary_libs: list[Path]) -> list[Path]:
    roots: list[Path] = []

    for lib in primary_libs:
        roots.append(lib.parent)

    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    for entry in path_entries:
        if not entry:
            continue
        roots.append(Path(entry))

    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        roots.append(Path(cuda_path) / "bin")

    cuda_root = Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA")
    if cuda_root.is_dir():
        versions = sorted(
            [p for p in cuda_root.iterdir() if p.is_dir()],
            key=lambda p: p.name,
            reverse=True,
        )
        for version in versions:
            roots.append(version / "bin")

    vcpkg_root = detect_vcpkg_root()
    if vcpkg_root:
        installed = vcpkg_root / "installed"
        if installed.is_dir():
            for triplet_bin in sorted(installed.glob("*/bin")):
                roots.append(triplet_bin)
            for tool_bin in sorted(installed.glob("*/tools/*/bin")):
                roots.append(tool_bin)
            for tool_nested_bin in sorted(installed.glob("*/tools/*/*/bin")):
                roots.append(tool_nested_bin)

    # A copy under the Windows directory is an operating system file or a
    # machine-wide install, never a redistributable input.
    windows_dir = Path(os.environ.get("SystemRoot", "C:/Windows")).resolve()
    unique_roots: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        resolved_root = root.resolve()
        if resolved_root == windows_dir or windows_dir in resolved_root.parents:
            continue
        key = str(root).lower()
        if key in seen:
            continue
        seen.add(key)
        unique_roots.append(root)

    return unique_roots


def resolve_windows_dependency(name: str, roots: list[Path], arch: str) -> Path | None:
    if windows_runtime.is_non_redistributable(name):
        return None
    if windows_runtime.is_vc_redistributable(name):
        redist_dir = os.environ.get("VCToolsRedistDir")
        if not redist_dir:
            fail(f"{name} needs VCToolsRedistDir; run the build from an MSVC developer environment")
        return windows_runtime.find_vc_redistributable(name, arch, Path(redist_dir))

    lowered = name.lower()
    for root in roots:
        direct = root / name
        if direct.is_file():
            return direct

        direct_lower = root / lowered
        if direct_lower.is_file():
            return direct_lower

    # Support versioned name variants if imported name is generic.
    if "*" not in name and name.endswith(".dll"):
        stem = lowered[:-4]
        wildcard = f"{stem}*.dll"
        for root in roots:
            matches = sorted(
                [
                    p
                    for p in root.glob("*.dll")
                    if fnmatch(p.name.lower(), wildcard)
                ],
                key=lambda p: p.name.lower(),
                reverse=True,
            )
            if matches:
                return matches[0]

    return None


def build_apple(args: argparse.Namespace) -> None:
    if platform.system().lower() != "darwin":
        fail("Apple builds must be run on macOS hosts")
    ensure_submodule(
        THIRD_PARTY_DIR / "llama.cpp/CMakeLists.txt",
        "Missing submodule: third_party/llama.cpp. Run: git submodule update --init --recursive",
    )

    normalized, out_dir = APPLE_TARGETS[args.target]
    preset = f"{normalized}-full"
    clean_build_dir(preset, args.clean)
    build_dir = configure_and_build(preset, jobs=args.jobs)
    copy_runtime_libraries(build_dir, out_dir)


def build_linux_openvino(args: argparse.Namespace, preset: str, cache_vars: dict[str, str]) -> None:
    if detect_linux_arch() != "x64":
        fail("OpenVINO requires a Linux x64 host")
    if args.openvino_sdk is None:
        fail("OpenVINO requires --openvino-sdk from tools/openvino_sdk.py")
    sdk = args.openvino_sdk.resolve()
    openvino_cmake = sdk / "runtime/cmake"
    opencl_cpp_headers = args.opencl_cpp_headers or sdk.parent
    for name in openvino_sdk.CLHPP_HEADERS:
        ensure_submodule(opencl_cpp_headers / "CL" / name, "Fetch OpenCL C++ headers with --with-opencl-headers")
        if openvino_sdk.sha256(opencl_cpp_headers / "CL" / name) != openvino_sdk.CLHPP_HEADERS[name]:
            fail(f"OpenCL C++ header does not match the pin: {name}")
    ensure_submodule(openvino_cmake / "OpenVINOConfig.cmake", "Missing OpenVINO SDK CMake configuration")
    ensure_submodule(OPENCL_LOADER_DIR / "CMakeLists.txt", "Missing OpenCL-ICD-Loader submodule")
    ensure_submodule(OPENCL_HEADERS_DIR / "CL/cl.h", "Missing OpenCL-Headers submodule")

    build_dir = BUILD_ROOT / "linux-x64-openvino"
    clean_build_dir(build_dir.name, args.clean)
    loader = build_dir / "opencl-icd-loader"
    jobs = ["--parallel", str(args.jobs)] if args.jobs else []
    run([
        "cmake", "-S", str(OPENCL_LOADER_DIR), "-B", str(loader), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DENABLE_OPENCL_LAYERS=OFF",
        "-DENABLE_OPENCL_LAYERINFO=OFF", "-DBUILD_TESTING=OFF",
        f"-DOPENCL_ICD_LOADER_HEADERS_DIR={OPENCL_HEADERS_DIR}",
    ])
    run(["cmake", "--build", str(loader), *jobs])
    opencl = loader / "libOpenCL.so"
    if not opencl.is_file():
        fail("OpenCL ICD Loader build did not produce libOpenCL.so")
    run([
        "cmake", "--preset", preset, "-B", str(build_dir), *cmake_cache_args(cache_vars),
        f"-DOpenVINO_DIR={openvino_cmake}", f"-DOpenCL_INCLUDE_DIR={OPENCL_HEADERS_DIR}",
        f"-DOpenCL_LIBRARY={opencl}", f"-DLLAMADART_OPENCL_CPP_HEADERS={opencl_cpp_headers.resolve()}",
        f"-DLLAMADART_OPENVINO_RUNTIME_BUILD={openvino_sdk.RUNTIME_BUILD}",
    ])
    run(["cmake", "--build", str(build_dir), "--target", "ggml-openvino", *jobs])
    output = BIN_DIR / "linux/x64-openvino"
    module = build_dir / "bin/libllamadart-openvino.so"
    copy_output(module, output / module.name)
    copy_output(opencl.resolve(), output / "libOpenCL.so.1")


def build_linux(args: argparse.Namespace) -> None:
    if platform.system().lower() != "linux":
        fail("Linux builds must be run on Linux hosts")
    ensure_submodule(
        THIRD_PARTY_DIR / "llama.cpp/CMakeLists.txt",
        "Missing submodule: third_party/llama.cpp. Run: git submodule update --init --recursive",
    )

    arch = args.arch or detect_linux_arch()
    backend = args.backend
    preset = f"linux-{arch}-full"
    cache_vars = linux_backend_cache_vars(arch, backend)
    if backend == "openvino":
        build_linux_openvino(args, preset, cache_vars)
        return
    clean_build_dir(preset, args.clean)

    if cache_vars["GGML_VULKAN"] == "ON":
        ensure_vulkan_header_submodules()

    toolchain_args: list[str] = []
    host_arch = detect_linux_arch()
    if arch == "arm64" and host_arch != "arm64":
        cc = shutil.which("aarch64-linux-gnu-gcc")
        cxx = shutil.which("aarch64-linux-gnu-g++")
        if not cc or not cxx:
            fail("Cross compiler not found. Install aarch64-linux-gnu-gcc and aarch64-linux-gnu-g++")
        toolchain_args = [
            f"-DCMAKE_C_COMPILER={cc}",
            f"-DCMAKE_CXX_COMPILER={cxx}",
            "-DCMAKE_SYSTEM_NAME=Linux",
            "-DCMAKE_SYSTEM_PROCESSOR=aarch64",
        ]
    extra_args = cmake_cache_args(cache_vars) + toolchain_args

    if cache_vars["GGML_CUDA"] == "ON" and not (shutil.which("nvcc") or shutil.which("nvcc.exe")):
        fail("Linux CUDA backend build requires CUDA (nvcc not found in PATH)")
    if cache_vars["GGML_HIP"] == "ON" and not shutil.which("hipcc"):
        fail("Linux HIP backend build requires HIP (hipcc not found in PATH)")

    build_dir = configure_and_build(preset, jobs=args.jobs, extra_cmake_args=extra_args)
    out_dir = BIN_DIR / f"linux/{arch}"
    copy_runtime_libraries(build_dir, out_dir)

    if arch != "arm64" or backend not in LINUX_ARM64_CPU_VARIANT_BACKENDS:
        return
    for (variant_name, arm_arch, required_features), variant_lib in zip(
        LINUX_ARM64_CPU_VARIANTS, linux_arm64_cpu_variant_libs()
    ):
        variant_build_dir = BUILD_ROOT / f"linux-arm64-cpu-{variant_name}"
        if args.clean and variant_build_dir.exists():
            shutil.rmtree(variant_build_dir)
        cpu_lib = build_linux_arm64_cpu_variant(
            variant_name,
            arm_arch,
            required_features,
            build_dir=variant_build_dir,
            toolchain_args=toolchain_args,
            jobs=args.jobs,
        )
        copy_output(cpu_lib, out_dir / variant_lib)


def build_linux_arm64_cpu_variant(
    variant_name: str,
    arm_arch: str,
    required_features: tuple[str, ...],
    *,
    build_dir: Path,
    toolchain_args: list[str],
    jobs: int | None,
) -> Path:
    # One configure per variant, as on Android, so the shared KleidiAI target
    # is never compiled with another variant's -march.
    cache_vars = linux_backend_cache_vars("arm64", "cpu")
    cache_vars["GGML_CPU_ARM_ARCH"] = arm_arch
    cache_vars["LLAMADART_CPU_REQUIRED_FEATURES"] = ";".join(required_features)
    run(["cmake", "--preset", "linux-arm64-full", "-B", str(build_dir), *cmake_cache_args(cache_vars), *toolchain_args])
    build_cmd = ["cmake", "--build", str(build_dir), "--target", "ggml-cpu"]
    if jobs and jobs > 0:
        build_cmd.extend(["--parallel", str(jobs)])
    run(build_cmd)
    cpu_lib = build_dir / "bin/libggml-cpu.so"
    if not cpu_lib.is_file():
        fail(f"Missing rebuilt Linux arm64 CPU variant for {variant_name}: {cpu_lib}")
    return cpu_lib


def write_android_host_toolchain(path: Path) -> None:
    make_program = shutil.which("ninja") or shutil.which("make")
    lines = []
    if make_program:
        lines.append(f'set(CMAKE_MAKE_PROGRAM "{make_program}" CACHE STRING "make program" FORCE)')
    lines.append(f'set(CMAKE_SYSTEM_NAME "{platform.system()}")')
    lines.append("set(Threads_FOUND TRUE)")
    lines.append('set(CMAKE_THREAD_LIBS_INIT "-pthread")')
    lines.append("set(CMAKE_USE_PTHREADS_INIT TRUE)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_android_abi(abi: str, args: argparse.Namespace, env: dict[str, str]) -> None:
    if abi == "arm64-v8a":
        build_android_arm64_abi(args, env)
        return

    preset = f"android-{abi}-full"
    build_dir = clean_build_dir(preset, args.clean)
    backend = args.backend

    ndk = Path(env["ANDROID_NDK_HOME"])
    cache_vars = android_backend_cache_vars(abi, backend)
    extra_args = android_configure_args(
        abi,
        build_dir=build_dir,
        ndk=ndk,
        env=env,
        cache_vars=cache_vars,
        jobs=args.jobs,
    )

    built_dir = configure_and_build(preset, jobs=args.jobs, extra_cmake_args=extra_args, env=env)
    out_arch = ANDROID_OUT_ARCH[abi]
    copy_runtime_libraries(built_dir, BIN_DIR / f"android/{out_arch}")


def build_android(args: argparse.Namespace) -> None:
    if args.backend == "hexagon" and ANDROID_ABI_ALIASES.get(args.abi) != "arm64-v8a":
        fail("The experimental Hexagon backend requires --abi arm64-v8a")
    ensure_submodule(
        THIRD_PARTY_DIR / "llama.cpp/CMakeLists.txt",
        "Missing submodule: third_party/llama.cpp. Run: git submodule update --init --recursive",
    )

    ndk = detect_android_ndk()
    if not ndk:
        fail("ANDROID_NDK_HOME is not set and no NDK installation was detected")

    env = os.environ.copy()
    env["ANDROID_NDK_HOME"] = str(ndk)
    print(f"Using NDK: {ndk}")

    if args.abi == "all":
        abis = ["arm64-v8a", "x86_64"]
    else:
        abis = [ANDROID_ABI_ALIASES[args.abi]]

    for abi in abis:
        print(f"Building Android ABI={abi} backend={args.backend}")
        build_android_abi(abi, args, env)


def build_windows(args: argparse.Namespace) -> None:
    if platform.system().lower() != "windows":
        fail("Windows builds must be run on Windows hosts")
    ensure_submodule(
        THIRD_PARTY_DIR / "llama.cpp/CMakeLists.txt",
        "Missing submodule: third_party/llama.cpp. Run: git submodule update --init --recursive",
    )

    arch = args.arch
    backend = args.backend
    cache_vars = windows_backend_cache_vars(arch, backend)
    if cache_vars["GGML_VULKAN"] == "ON":
        ensure_vulkan_header_submodules()

    if cache_vars["GGML_CUDA"] == "ON" and not (shutil.which("nvcc") or shutil.which("nvcc.exe")):
        fail("Windows CUDA backend build requires CUDA (nvcc not found in PATH)")

    preset = f"windows-{arch}-full"
    clean_build_dir(preset, args.clean)

    extra_args = cmake_cache_args(cache_vars)
    vcpkg_root = detect_vcpkg_root()
    if vcpkg_root and cache_vars["GGML_BLAS"] == "ON":
        toolchain = vcpkg_root / "scripts/buildsystems/vcpkg.cmake"
        if toolchain.is_file():
            extra_args.extend(
                [
                    f"-DCMAKE_TOOLCHAIN_FILE={toolchain.as_posix()}",
                    f"-DVCPKG_TARGET_TRIPLET={WINDOWS_VCPKG_TRIPLETS[arch]}",
                ]
            )

    sdk = infer_vulkan_sdk(args.vulkan_sdk) if cache_vars["GGML_VULKAN"] == "ON" else None
    if sdk:
        if arch == "x64":
            extra_args.extend(
                [
                    f"-DVulkan_ROOT={sdk.as_posix()}",
                    f"-DVulkan_INCLUDE_DIR={(sdk / 'Include').as_posix()}",
                ]
            )
            vulkan_lib = find_file_with_suffix(sdk, "vulkan-1.lib")
            if vulkan_lib:
                extra_args.append(f"-DVulkan_LIBRARY={vulkan_lib.as_posix()}")
        glslc = find_file_with_suffix(sdk, "glslc.exe")
        if glslc:
            extra_args.append(f"-DVulkan_GLSLC_EXECUTABLE={glslc.as_posix()}")

    build_dir = configure_and_build(preset, jobs=args.jobs, extra_cmake_args=extra_args)
    copy_runtime_libraries(build_dir, BIN_DIR / f"windows/{arch}")


def print_presets() -> None:
    presets = [
        "apple: target=macos-arm64|macos-x86_64|ios-device-arm64|ios-sim-arm64|ios-sim-x86_64 (consolidated: metal+cpu in one dylib)",
        "linux: arch=x64|arm64 backend=full|cpu|vulkan|cuda|hip|blas|openvino (x64 full=vulkan+cuda+blas+cpu, arm64 full=vulkan+blas+kleidi+cpu, arm64 full|cpu|vulkan add runtime-selected CPU variants, hip/openvino=x64 only)",
        "android: abi=arm64-v8a|x86_64|all backend=full|vulkan|opencl|hexagon (Hexagon is opt-in on arm64; arm64 builds isolated CPU variants so Kleidi stays enabled where safe; x86_64 full=vulkan+opencl+cpu)",
        "windows: arch=x64|arm64 backend=full|vulkan|cuda|blas (x64 full=vulkan+cuda+blas+cpu, arm64 full=vulkan+blas+kleidi+cpu)",
    ]
    for p in presets:
        print(p)


def run_list(args: argparse.Namespace) -> None:
    if args.android_arm64_cpu_variant_libs:
        for lib in android_arm64_cpu_variant_libs():
            print(lib)
        return
    if args.linux_arm64_cpu_variant_libs:
        for lib in linux_arm64_cpu_variant_libs():
            print(lib)
        return
    print_presets()


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--clean", action="store_true", help="Delete preset build directory before configure")
    parser.add_argument("--jobs", type=int, default=None, help="Parallel job count passed to cmake --build")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build native llamadart binaries via CMake presets")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List supported platform/target combinations")
    list_parser.add_argument(
        "--android-arm64-cpu-variant-libs",
        action="store_true",
        help="Print the libggml-cpu-<variant>.so filenames produced by an Android arm64-v8a build, one per line",
    )
    list_parser.add_argument(
        "--linux-arm64-cpu-variant-libs",
        action="store_true",
        help="Print the libggml-cpu-<variant>.so filenames a Linux arm64 core build adds beside libggml-cpu.so, one per line",
    )
    list_parser.set_defaults(func=run_list)

    apple = subparsers.add_parser("apple", help="Build Apple targets")
    apple.add_argument("--target", required=True, choices=sorted(APPLE_TARGETS.keys()))
    add_common_args(apple)
    apple.set_defaults(func=build_apple)

    linux = subparsers.add_parser("linux", help="Build Linux shared libraries")
    linux.add_argument("--arch", choices=["x64", "arm64"], default=None)
    linux.add_argument("--backend", choices=LINUX_BACKENDS, default="full")
    linux.add_argument("--openvino-sdk", type=Path)
    linux.add_argument("--opencl-cpp-headers", type=Path)
    add_common_args(linux)
    linux.set_defaults(func=build_linux)

    android = subparsers.add_parser("android", help="Build Android shared libraries")
    android.add_argument("--abi", default="arm64-v8a", choices=["arm64-v8a", "arm64", "x86_64", "x64", "all"])
    android.add_argument("--backend", choices=ANDROID_BACKENDS, default="full")
    add_common_args(android)
    android.set_defaults(func=build_android)

    windows = subparsers.add_parser("windows", help="Build Windows shared libraries")
    windows.add_argument("--arch", choices=["x64", "arm64"], default="x64")
    windows.add_argument("--backend", choices=WINDOWS_BACKENDS, default="full")
    windows.add_argument("--vulkan-sdk", default=None, help="Optional explicit Vulkan SDK root")
    add_common_args(windows)
    windows.set_defaults(func=build_windows)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        fail(f"Command failed with exit code {exc.returncode}")
