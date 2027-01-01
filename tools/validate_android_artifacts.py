#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import tarfile
import tempfile
from pathlib import Path

import android_hexagon
import build
import llama_cpp_patches

# Integer-dot matvec and matmul pipeline names. The cooperative-matrix route
# still uses matmul_q4_0_q8_1, so Q2_K distinguishes the integer-dot matmul.
FORBIDDEN_ANDROID_VULKAN_SHADERS = ("mul_mat_vec_q4_0_q8_1_f32", "matmul_q2_k_q8_1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--readelf", required=True, type=Path)
    parser.add_argument("--backend-only", action="store_true",
                        help="skip CPU packaging checks for a backend-only payload")
    parser.add_argument("--min-load-align", type=lambda value: int(value, 0), default=0x4000)
    hexagon = parser.add_mutually_exclusive_group()
    hexagon.add_argument("--hexagon", action="store_true", help="validate the opt-in Android arm64 bundle")
    hexagon.add_argument("--hexagon-archive", action="store_true",
                         help="validate an opt-in standalone Android arm64 candidate archive")
    hexagon.add_argument("--hexagon-sidecar", action="store_true",
                         help="validate a Hexagon sidecar directory against --core-dir")
    hexagon.add_argument("--hexagon-sidecar-archive", action="store_true",
                         help="validate a Hexagon sidecar archive against --core-dir")
    hexagon.add_argument("--package-hexagon-sidecar", type=Path, metavar="ARCHIVE",
                         help="pair the input candidate archive with --core-dir and write the sidecar")
    parser.add_argument("--core-dir", type=Path, help="the paired Android arm64 Vulkan core")
    args = parser.parse_args()
    sidecar = args.hexagon_sidecar or args.hexagon_sidecar_archive or args.package_hexagon_sidecar
    if bool(sidecar) != bool(args.core_dir):
        parser.error("--core-dir is required exactly for Hexagon sidecar validation and packaging")
    if args.backend_only and (args.hexagon or args.hexagon_archive or sidecar):
        parser.error("Hexagon validation requires the complete Android arm64 bundle")
    return args


def read_load_segments(readelf: Path, library: Path) -> list[tuple[int, int, int]]:
    result = subprocess.run(
        [str(readelf), "-lW", str(library)],
        capture_output=True,
        text=True,
        check=True,
    )
    segments = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if fields and fields[0] == "LOAD":
            segments.append((int(fields[1], 16), int(fields[4], 16), int(fields[-1], 16)))
    return segments


def read_load_alignments(readelf: Path, library: Path) -> list[int]:
    return [alignment for _, _, alignment in read_load_segments(readelf, library)]


# The C++ exception runtime that a throw in one library and a typed catch in
# another must share. The NDK links it statically (ANDROID_STL=c++_static), so
# it works only while exactly one library of the bundle defines these and the
# others import them from it.
EXCEPTION_RUNTIME_SYMBOLS = (
    "__cxa_throw",
    "__cxa_begin_catch",
    "_ZTISt9exception",
    "_ZTISt13runtime_error",
)
# What the two ends of the exception barrier use: llama.cpp throws
# std::runtime_error, and libllamadart catches std::exception. Patches 0017 and
# 0018 catch in libllama what libggml-vulkan throws. A library with a private
# copy of the runtime would import neither.
REQUIRED_EXCEPTION_RUNTIME_IMPORTS = {
    "libllama.so": ("__cxa_throw", "_ZTISt13runtime_error", "__cxa_begin_catch", "_ZTISt9exception"),
    "libllamadart.so": ("__cxa_begin_catch", "_ZTISt9exception"),
}


def read_dynamic_symbols(readelf: Path, library: Path) -> tuple[set[str], set[str]]:
    """Returns the names that library defines and those it imports."""
    result = subprocess.run(
        [str(readelf), "--dyn-syms", "-W", str(library)],
        capture_output=True,
        text=True,
        check=True,
    )
    defined: set[str] = set()
    imported: set[str] = set()
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) < 8 or not fields[0].rstrip(":").isdigit():
            continue
        name = fields[7].split("@", 1)[0]
        (imported if fields[6] == "UND" else defined).add(name)
    return defined, imported


def exception_runtime_errors(symbols: dict[str, tuple[set[str], set[str]]]) -> list[str]:
    errors: list[str] = []
    for symbol in EXCEPTION_RUNTIME_SYMBOLS:
        definers = sorted(name for name, (defined, _) in symbols.items() if symbol in defined)
        importers = sorted(name for name, (_, imported) in symbols.items() if symbol in imported)
        if len(definers) > 1:
            errors.append(
                f"{symbol}: defined by {', '.join(definers)}; an exception thrown "
                "with one copy of the C++ runtime is not caught by type with another"
            )
        elif not definers and importers:
            errors.append(
                f"{symbol}: imported by {', '.join(importers)} but defined by no library of the bundle"
            )
    for library, required in REQUIRED_EXCEPTION_RUNTIME_IMPORTS.items():
        if library not in symbols:
            continue
        _, imported = symbols[library]
        for symbol in required:
            if symbol not in imported:
                errors.append(
                    f"{library}: does not import {symbol}, so it does not share "
                    "the C++ exception runtime of the bundle"
                )
    return errors


def android_cpu_arch(libraries: list[Path]) -> str:
    # The arm64 package uses named CPU variants, including its baseline.
    return "arm64" if any(lib.name.startswith("libggml-cpu-android_") for lib in libraries) else "x86_64"


def cpu_variant_errors(libraries: list[Path]) -> list[str]:
    names = {library.name for library in libraries}
    if android_cpu_arch(libraries) != "arm64":
        return [] if llama_cpp_patches.CPU_LIBRARY in names else [
            f"{llama_cpp_patches.CPU_LIBRARY}: not in the bundle"
        ]
    return [
        f"{name}: not in the bundle"
        for name in build.android_arm64_cpu_variant_libs()
        if name not in names
    ]


def validate_directory(args: argparse.Namespace) -> None:
    if not args.out_dir.is_dir():
        raise SystemExit(f"Missing Android artifact directory: {args.out_dir}")

    libraries = sorted(args.out_dir.glob("*.so"))
    if not libraries:
        raise SystemExit(f"No shared libraries found under {args.out_dir}")

    errors: list[str] = []
    symbols = {library.name: read_dynamic_symbols(args.readelf, library) for library in libraries}
    if args.hexagon or args.hexagon_archive:
        android_hexagon.validate(args.out_dir, args.readelf, build.android_arm64_cpu_variant_libs(),
                                 symbols, read_dynamic_symbols)
    else:
        android_hexagon.validate_core_layout(args.out_dir)
        for library in libraries:
            android_hexagon.check_android_note(args.readelf, library)
            android_hexagon.read_dynamic_table(args.readelf, library)
    errors.extend(exception_runtime_errors(symbols))
    errors.extend(llama_cpp_patches.android_marker_errors(
        args.out_dir, include_cpu=not args.backend_only, cpu_arch=android_cpu_arch(libraries)))
    if not args.backend_only:
        errors.extend(cpu_variant_errors(libraries))
    for symbol in EXCEPTION_RUNTIME_SYMBOLS:
        for name, (defined, _) in sorted(symbols.items()):
            if symbol in defined:
                print(f"{symbol}: defined by {name}")
    for library in libraries:
        segments = read_load_segments(args.readelf, library)
        if library.name == "libggml-vulkan.so":
            contents = library.read_bytes()
            # Unused shader variant names can survive in non-loadable DWARF.
            for shader in FORBIDDEN_ANDROID_VULKAN_SHADERS:
                if any(contents.find(shader.encode(), offset, offset + size) >= 0
                       for offset, size, _ in segments):
                    errors.append(
                        f"{library.name}: contains an integer-dot shader ({shader}). "
                        "The Android integer-dot guard is required for Qualcomm Adreno."
                    )
        if not segments:
            errors.append(f"{library.name}: no LOAD program headers found")
            continue

        formatted = ", ".join(f"0x{alignment:x}" for _, _, alignment in segments)
        print(f"{library.name}: LOAD alignments {formatted}")
        if any(alignment < args.min_load_align for _, _, alignment in segments):
            errors.append(
                f"{library.name}: expected all LOAD alignments >= 0x{args.min_load_align:x}, got {formatted}"
            )

    if errors:
        raise SystemExit("\n".join(errors))


def main() -> None:
    args = parse_args()
    if not args.readelf.is_file():
        raise SystemExit(f"Missing llvm-readelf binary: {args.readelf}")
    try:
        if args.package_hexagon_sidecar:
            with tempfile.TemporaryDirectory() as temp:
                candidate = Path(temp) / "candidate"
                android_hexagon.unpack_archive(args.out_dir, candidate, build.android_arm64_cpu_variant_libs())
                android_hexagon.package_sidecar(
                    candidate, args.core_dir, Path(temp) / "sidecar", args.package_hexagon_sidecar,
                    args.readelf, read_symbols=read_dynamic_symbols, read_load_alignments=read_load_alignments,
                )
        elif args.hexagon_sidecar or args.hexagon_sidecar_archive:
            with tempfile.TemporaryDirectory() as temp:
                sidecar = args.out_dir
                if args.hexagon_sidecar_archive:
                    sidecar = Path(temp) / "sidecar"
                    android_hexagon.unpack_sidecar_archive(args.out_dir, sidecar)
                android_hexagon.validate_sidecar(
                    sidecar, args.core_dir, args.readelf, read_symbols=read_dynamic_symbols,
                    read_load_alignments=read_load_alignments, min_load_align=args.min_load_align,
                )
        elif args.hexagon_archive:
            with tempfile.TemporaryDirectory() as temp:
                archive = args.out_dir
                args.out_dir = Path(temp) / "candidate"
                android_hexagon.unpack_archive(archive, args.out_dir, build.android_arm64_cpu_variant_libs())
                validate_directory(args)
        else:
            validate_directory(args)
    except (OSError, ValueError, tarfile.TarError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
