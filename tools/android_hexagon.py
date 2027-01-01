from __future__ import annotations

import gzip
import hashlib
import json
import re
import shutil
import struct
import subprocess
import tarfile
from pathlib import Path

import llama_cpp_patches
import validate_build_identity
from mutate_embedded_identity import read_identity

TOOLCHAIN_IMAGE = (
    "ghcr.io/snapdragon-toolchain/arm64-android@"
    "sha256:89a351c93efff825c0a4fb3c34dc037339eb80e11b63f8fd21f02b419dc65418"
)
NDK_VERSION = "29.0.14206865"
SDK_VERSION = "6.7.0.0"
TOOLS_VERSION = "21.0.04"
SDK_REPACK_SHA256 = "00725fc449916d7b9af2c2a3c6b54d61f3c872d5dbc1d3ca3fd2f839b1d5dc70"

HOST_LIBRARY = "libggml-hexagon.so"
PRIMARY_LIBRARY = Path("libllamadart.so")
GGML_BASE = "libggml-base.so"
ASSET_DIR = Path("assets/hexagon")
SKELETONS = {f"libggml-htp-v{version}.so": int(version, 16) for version in ("73", "75", "79", "81", "85")}
NOTICES = Path("HEXAGON-NOTICES.txt")
MANIFEST = Path("hexagon-assets.json")
SIDECAR_PAYLOAD = {Path(HOST_LIBRARY), NOTICES, *(ASSET_DIR / name for name in SKELETONS)}
SIDECAR_FILES = SIDECAR_PAYLOAD | {MANIFEST}
CORE_LIBRARIES = {
    "libggml-base.so", "libggml.so", "libllama-common.so", "libllama.so",
    "libllamadart.so", "libmtmd.so", HOST_LIBRARY,
}
ANDROID_LIBRARIES = {"libc.so", "libdl.so", "libm.so", "liblog.so", "libandroid.so"}
DSP_LIBRARIES = {"libc.so", "libgcc.so"}

TOOLS_DIR = Path("tools/HEXAGON_Tools") / TOOLS_VERSION
PYTHON_DIR = TOOLS_DIR / "Tools/lib/python3.11"
NOTICE_FILES = {
    TOOLS_DIR / "NOTICE.txt":
        "ef4827e1b322af42d37ba3a269582a8af86c65da75dded66b62de0380c362664",
    PYTHON_DIR / "LICENSE.txt":
        "3b2f81fe21d181c499c59a256c8e1968455d6689d269aa85373bfb6af41da3bf",
    PYTHON_DIR / "site-packages/PyYAML-6.0.1.dist-info/LICENSE":
        "8d3928f9dc4490fd635707cb88eb26bd764102a7282954307d3e5167a577e8a4",
    PYTHON_DIR / "site-packages/click-8.1.6.dist-info/LICENSE.rst":
        "9a8ad106a394e853bfe21f42f4e72d592819a22805d991b5f3275029292b658d",
    PYTHON_DIR / "site-packages/csv_diff-1.1.dist-info/LICENSE":
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    PYTHON_DIR / "site-packages/dictdiffer-0.9.0.dist-info/LICENSE":
        "1f9e05b3b9a6fad24cc67455578bcdfd3e89b09a25c45369a5254203bbe2bdd3",
    PYTHON_DIR / "site-packages/pip-23.1.2.dist-info/LICENSE.txt":
        "634300a669d49aeae65b12c6c48c924c51a4cdf3d1ff086dc3456dc8bcaa2104",
    PYTHON_DIR / "site-packages/pyelftools-0.29.dist-info/LICENSE":
        "ae18bf4cb82f92af7547259177bc28bc48e4fc732518bcedfe690226288d3445",
    PYTHON_DIR / "site-packages/setuptools-65.5.0.dist-info/LICENSE":
        "db3f0246b1f9278f15845b99fec478b8b506eb76487993722f8c6e254285faf8",
}
NOTICE_HEADER = (
    f"Hexagon SDK Community Edition {SDK_VERSION} / Hexagon Tools {TOOLS_VERSION}\n"
    f"Toolchain image: {TOOLCHAIN_IMAGE}\n"
    f"SDK repack: https://github.com/snapdragon-toolchain/hexagon-sdk/releases/tag/v{SDK_VERSION}\n"
    f"Linux amd64 SDK repack SHA-256: {SDK_REPACK_SHA256}\n"
    f"Qualcomm catalog: https://softwarecenter.qualcomm.com/catalog/item/Hexagon_SDK?version={SDK_VERSION}\n"
    "On 2026-12-01, the maintainer approved SDK use in hosted CI and redistribution of the generated DSP skeletons.\n"
    "SDK approval: https://github.com/leehack/llamadart-native/issues/260#issuecomment-7326932721\n"
    "On 2026-12-02, the maintainer approved publication of the Hexagon sidecar in v1.1.0-6.\n"
    "On 2026-12-04, the maintainer approved publication of the Hexagon sidecar in v1.1.1 through the prepared release.\n"
).encode()


def cache_vars(ndk: Path, env: dict[str, str]) -> dict[str, str]:
    properties = ndk / "source.properties"
    if not properties.is_file():
        raise ValueError(f"Missing Android NDK version file: {properties}")
    revisions = [
        value.strip()
        for key, _, value in (line.partition("=") for line in properties.read_text().splitlines())
        if key.strip() == "Pkg.Revision"
    ]
    if revisions != [NDK_VERSION]:
        raise ValueError(f"Hexagon requires Android NDK r29 ({NDK_VERSION})")
    if not env.get("HEXAGON_SDK_ROOT") or not env.get("HEXAGON_TOOLS_ROOT"):
        raise ValueError("Hexagon requires HEXAGON_SDK_ROOT and HEXAGON_TOOLS_ROOT from the pinned image")
    sdk = Path(env["HEXAGON_SDK_ROOT"])
    tools = Path(env["HEXAGON_TOOLS_ROOT"])
    if sdk.name != SDK_VERSION or tools.resolve() != (sdk / TOOLS_DIR).resolve():
        raise ValueError(f"Hexagon requires SDK {SDK_VERSION} and tools {TOOLS_VERSION}")
    if not (sdk / "ipc/fastrpc/qaic/bin/qaic").is_file() or not (tools / "Tools/bin/hexagon-clang").is_file():
        raise ValueError("Hexagon QAIC or Hexagon clang is missing from the pinned toolchain")
    return {
        "GGML_HEXAGON": "ON",
        "CMAKE_MODULE_LINKER_FLAGS": "-s",
        "HEXAGON_SDK_ROOT": str(sdk),
        "HEXAGON_TOOLS_ROOT": str(tools),
        "PREBUILT_LIB_DIR": "android_aarch64",
    }


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def notice_marker(path: Path, sha256: str) -> bytes:
    return f"\n--- {path.as_posix()} (SHA-256 {sha256}) ---\n".encode()


def notices_bytes(sdk: Path) -> bytes:
    output = bytearray(NOTICE_HEADER)
    for path, sha256 in NOTICE_FILES.items():
        data = (sdk / path).read_bytes()
        if digest(data) != sha256:
            raise ValueError(f"Hexagon SDK notice differs from the pinned image: {path}")
        output.extend(notice_marker(path, sha256))
        output.extend(data)
    return bytes(output)


def validate_notices(data: bytes) -> None:
    parts = data.split(b"\n--- ")
    if parts[0] != NOTICE_HEADER or len(parts) != len(NOTICE_FILES) + 1:
        raise ValueError("Hexagon notice provenance or inventory differs")
    for part, (path, sha256) in zip(parts[1:], NOTICE_FILES.items()):
        marker = notice_marker(path, sha256)[5:]
        if not part.startswith(marker) or digest(part[len(marker):]) != sha256:
            raise ValueError(f"Hexagon SDK notice bytes differ: {path}")


def manifest_for(files: dict[Path, Path]) -> dict:
    return {
        "owner_build_identity": sorted(validate_build_identity.identities(files[PRIMARY_LIBRARY])),
        "toolchain_image": TOOLCHAIN_IMAGE,
        "android_ndk": NDK_VERSION,
        "hexagon_sdk": SDK_VERSION,
        "files": {path.as_posix(): digest(files[path].read_bytes()) for path in sorted(files)},
    }


def asset_manifest(out_dir: Path) -> dict:
    files = SIDECAR_PAYLOAD | {path.relative_to(out_dir) for path in out_dir.glob("*.so")}
    return manifest_for({path: out_dir / path for path in files})


def sidecar_manifest(sidecar_dir: Path, core_dir: Path) -> dict:
    files = {path: sidecar_dir / path for path in SIDECAR_PAYLOAD}
    files[PRIMARY_LIBRARY] = core_dir / PRIMARY_LIBRARY
    return manifest_for(files)


def stage_assets(build_dir: Path, out_dir: Path, sdk: Path) -> None:
    output = build_dir / "third_party/llama.cpp/ggml/src/ggml-hexagon"
    if {path.name for path in output.glob("libggml-htp-*.so")} != SKELETONS.keys():
        raise ValueError(f"Unexpected Hexagon skeleton set in {output}")
    assets = out_dir / ASSET_DIR
    assets.mkdir(parents=True, exist_ok=True)
    for name in SKELETONS:
        shutil.copyfile(output / name, assets / name)
    (out_dir / NOTICES).write_bytes(notices_bytes(sdk))
    (out_dir / MANIFEST).write_text(json.dumps(asset_manifest(out_dir), indent=2) + "\n")


def elf_header(path: Path) -> tuple[int, int, int]:
    with path.open("rb") as file:
        header = file.read(64)
    if len(header) < 52 or header[:4] != b"\x7fELF" or header[5] != 1:
        raise ValueError(f"{path.name}: expected a little-endian ELF")
    elf_type, machine = struct.unpack_from("<HH", header, 16)
    if elf_type != 3 or header[4] not in (1, 2):
        raise ValueError(f"{path.name}: expected an ELF shared library")
    flags, = struct.unpack_from("<I", header, 36 if header[4] == 1 else 48)
    return header[4], machine, flags


RELR_TAGS = {
    35: "RELRSZ",
    36: "RELR",
    37: "RELRENT",
    0x6FFFE000: "ANDROID_RELR",
    0x6FFFE001: "ANDROID_RELRSZ",
    0x6FFFE003: "ANDROID_RELRENT",
}


def read_dynamic_table(readelf: Path, path: Path) -> str:
    output = subprocess.run([str(readelf), "-dW", str(path)], check=True,
                            capture_output=True, text=True).stdout
    for tag in re.findall(r"^[ \t]*0x([0-9a-fA-F]+)\s", output, re.M):
        if name := RELR_TAGS.get(int(tag, 16)):
            raise ValueError(f"{path.name}: unsupported dynamic relocation tag {name}")
    return output


def dynamic_tags(readelf: Path, path: Path) -> tuple[set[str], str | None]:
    output = read_dynamic_table(readelf, path)
    needed = set(re.findall(r"\(NEEDED\)[^\n]*\[([^\]]+)\]", output))
    soname = re.search(r"\(SONAME\)[^\n]*\[([^\]]+)\]", output)
    return needed, soname[1] if soname else None


def check_android_note(readelf: Path, path: Path) -> None:
    output = subprocess.run([str(readelf), "-x", ".note.android.ident", str(path)],
                            check=True, capture_output=True, text=True).stdout
    # Read a trailing partial word too, so an overlong note cannot pass.
    words = "".join(
        "".join(words_on_line)
        for words_on_line in re.findall(r"^[ \t]*0x[0-9a-fA-F]+((?: [0-9a-fA-F]{2,8}){1,4})(?= |$)", output, re.M)
    )
    note = bytes.fromhex(words)
    expected = struct.pack(
        "<III8sI64s64s", 8, 132, 1, b"Android", 28, b"r29", NDK_VERSION.rsplit(".", 1)[1].encode()
    )
    if note != expected:
        raise ValueError(f"{path.name}: expected Android API 28 and NDK r29 in the ELF note")


def expected_files(cpu_variants: tuple[str, ...]) -> set[Path]:
    return {Path(name) for name in CORE_LIBRARIES | set(cpu_variants)} | SIDECAR_FILES


def validate_inventory(out_dir: Path, expected: set[Path]) -> None:
    if out_dir.is_symlink() or not out_dir.is_dir():
        raise ValueError("Expected a regular Hexagon bundle directory")
    actual = set()
    for path in out_dir.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Unexpected link or special file in Hexagon bundle: {path.relative_to(out_dir)}")
        if path.is_file():
            actual.add(path.relative_to(out_dir))
    if actual != expected:
        raise ValueError(
            f"Hexagon bundle contents differ: missing {sorted(expected - actual)}, "
            f"unexpected {sorted(actual - expected)}"
        )

def validate_host_library(path: Path, readelf: Path, runtime: set[str]) -> set[str]:
    name = path.name
    if elf_header(path) != (2, 183, 0):
        raise ValueError(f"{name}: expected Android AArch64 ELF64")
    check_android_note(readelf, path)
    needed, soname = dynamic_tags(readelf, path)
    if soname is not None and soname != name:
        raise ValueError(f"{name}: unexpected SONAME {soname}")
    if missing := needed - runtime - ANDROID_LIBRARIES:
        raise ValueError(f"{name}: dependencies outside the Android runtime set: {sorted(missing)}")
    return needed


def validate_hexagon_host(out_dir: Path, needed: set[str], symbols: tuple[set[str], set[str]],
                          core_exports: set[str]) -> None:
    if GGML_BASE not in needed:
        raise ValueError(f"{HOST_LIBRARY}: missing {GGML_BASE} dependency")
    defined, imported = symbols
    if "ggml_backend_init" not in defined or b"libcdsprpc.so\0" not in (out_dir / HOST_LIBRARY).read_bytes():
        raise ValueError(f"{HOST_LIBRARY}: missing backend initializer or FastRPC soname")
    if missing := {name for name in imported if name.startswith("ggml_")} - core_exports:
        raise ValueError(f"{HOST_LIBRARY}: unresolved ggml imports: {sorted(missing)}")


def validate_skeletons(out_dir: Path, readelf: Path, read_symbols) -> None:
    for name, flags in SKELETONS.items():
        path = out_dir / ASSET_DIR / name
        if elf_header(path) != (1, 164, flags):
            raise ValueError(f"{name}: expected Hexagon ELF32 with flags 0x{flags:x}")
        needed, soname = dynamic_tags(readelf, path)
        if soname != name or needed != DSP_LIBRARIES:
            raise ValueError(f"{name}: unexpected SONAME or DSP dependencies {sorted(needed)}")
        if "htp_iface_skel_handle_invoke" not in read_symbols(readelf, path)[0]:
            raise ValueError(f"{name}: missing FastRPC skeleton export")


def validate(out_dir: Path, readelf: Path, cpu_variants: tuple[str, ...],
             symbols: dict[str, tuple[set[str], set[str]]], read_symbols) -> None:
    validate_inventory(out_dir, expected_files(cpu_variants))
    validate_notices((out_dir / NOTICES).read_bytes())
    if json.loads((out_dir / MANIFEST).read_bytes()) != asset_manifest(out_dir):
        raise ValueError("Hexagon bundle manifest identity or SHA-256 values differ")

    candidate = android_identity(out_dir / PRIMARY_LIBRARY, "hexagon")
    host = android_identity(out_dir / HOST_LIBRARY, "hexagon")
    compare_android_identities(host, candidate, "host/candidate")

    runtime = CORE_LIBRARIES | set(cpu_variants)
    for name in sorted(runtime):
        needed = validate_host_library(out_dir / name, readelf, runtime)
        if name == HOST_LIBRARY:
            validate_hexagon_host(out_dir, needed, symbols[name], symbols[GGML_BASE][0])
    for name in cpu_variants:
        if not {"ggml_backend_init", "ggml_backend_score"} <= symbols[name][0]:
            raise ValueError(f"{name}: missing CPU backend initializer or score export")
    validate_skeletons(out_dir, readelf, read_symbols)


def validate_core_layout(core_dir: Path) -> None:
    if not core_dir.is_dir() or core_dir.is_symlink():
        raise ValueError("Expected a regular Android core bundle directory")
    for path in core_dir.rglob("*"):
        name = path.name.lower()
        if "hexagon" in name or "htp" in name:
            raise ValueError(f"Default Android artifacts must exclude Hexagon host and DSP files: {path.name}")


def android_identity(path: Path, backend: str) -> dict[str, str]:
    if path.is_symlink() or elf_header(path) != (2, 183, 0):
        raise ValueError(f"{path.name}: expected Android AArch64 ELF64")
    _, _, fields = read_identity(path.read_bytes())
    if set(fields["backends"].split(",")) != {"cpu", backend}:
        raise ValueError(f"{path.name}: build identity must provide CPU and {backend}")
    return fields


def compare_android_identities(left: dict[str, str], right: dict[str, str], pair: str, *,
                               across_backends: bool = False) -> None:
    for field in validate_build_identity.KEYS:
        if across_backends and field in {"backends", "options"}:
            continue
        if left[field] != right[field]:
            raise ValueError(f"Hexagon {pair} build identity mismatch: {field}")


def validate_sidecar(sidecar_dir: Path, core_dir: Path, readelf: Path, *,
                     read_symbols, read_load_alignments, min_load_align: int = 0x4000) -> None:
    validate_inventory(sidecar_dir, SIDECAR_FILES)
    validate_core_layout(core_dir)
    core = android_identity(core_dir / PRIMARY_LIBRARY, "vulkan")
    check_android_note(readelf, core_dir / PRIMARY_LIBRARY)
    read_dynamic_table(readelf, core_dir / PRIMARY_LIBRARY)
    base = core_dir / GGML_BASE
    if base.is_symlink() or elf_header(base) != (2, 183, 0):
        raise ValueError(f"{GGML_BASE}: expected Android AArch64 ELF64")
    check_android_note(readelf, base)
    read_dynamic_table(readelf, base)

    validate_notices((sidecar_dir / NOTICES).read_bytes())
    if json.loads((sidecar_dir / MANIFEST).read_bytes()) != sidecar_manifest(sidecar_dir, core_dir):
        raise ValueError("Hexagon sidecar manifest identity or SHA-256 values differ")

    host = sidecar_dir / HOST_LIBRARY
    compare_android_identities(android_identity(host, "hexagon"), core, "host/core", across_backends=True)
    needed = validate_host_library(host, readelf, {GGML_BASE})
    validate_hexagon_host(sidecar_dir, needed, read_symbols(readelf, host), read_symbols(readelf, base)[0])
    alignments = read_load_alignments(readelf, host)
    if not alignments or min(alignments) < max(min_load_align, 0x4000):
        raise ValueError(f"{HOST_LIBRARY}: expected LOAD alignments >= 0x{max(min_load_align, 0x4000):x}")
    if errors := llama_cpp_patches.android_marker_errors(sidecar_dir, include_cpu=False):
        raise ValueError("\n".join(errors))
    validate_skeletons(sidecar_dir, readelf, read_symbols)


def package_sidecar(candidate_dir: Path, core_dir: Path, out_dir: Path, archive: Path, readelf: Path,
                    *, read_symbols, read_load_alignments) -> None:
    candidate = android_identity(candidate_dir / PRIMARY_LIBRARY, "hexagon")
    core = android_identity(core_dir / PRIMARY_LIBRARY, "vulkan")
    compare_android_identities(candidate, core, "candidate/core", across_backends=True)
    host = android_identity(candidate_dir / HOST_LIBRARY, "hexagon")
    compare_android_identities(host, candidate, "host/candidate")
    check_android_note(readelf, candidate_dir / PRIMARY_LIBRARY)
    read_dynamic_table(readelf, candidate_dir / PRIMARY_LIBRARY)

    out_dir.mkdir(parents=True)
    (out_dir / ASSET_DIR).mkdir(parents=True)
    for path in sorted(SIDECAR_PAYLOAD):
        source = candidate_dir / path
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Expected a regular Hexagon candidate file: {path}")
        shutil.copyfile(source, out_dir / path)
    (out_dir / MANIFEST).write_text(json.dumps(sidecar_manifest(out_dir, core_dir), indent=2) + "\n")
    validate_sidecar(out_dir, core_dir, readelf, read_symbols=read_symbols,
                     read_load_alignments=read_load_alignments)

    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as compressed:
        with tarfile.open(mode="w|", fileobj=compressed) as tar:
            for path in sorted(SIDECAR_FILES):
                source = out_dir / path
                entry = tarfile.TarInfo(path.as_posix())
                entry.size = source.stat().st_size
                with source.open("rb") as contents:
                    tar.addfile(entry, contents)


def unpack_files(archive: Path, out_dir: Path, expected: set[Path]) -> None:
    names = {path.as_posix() for path in expected}
    out_dir.mkdir()
    unpacked = set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            name = member.name
            if name not in names or name in unpacked or member.type != tarfile.REGTYPE:
                raise ValueError(f"Unexpected Hexagon archive member: {name}")
            destination = out_dir / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, destination.open("xb") as file:
                shutil.copyfileobj(source, file)
            unpacked.add(name)
    if unpacked != names:
        raise ValueError(f"Missing Hexagon archive members: {sorted(names - unpacked)}")


def unpack_archive(archive: Path, out_dir: Path, cpu_variants: tuple[str, ...]) -> None:
    unpack_files(archive, out_dir, expected_files(cpu_variants))


def unpack_sidecar_archive(archive: Path, out_dir: Path) -> None:
    unpack_files(archive, out_dir, SIDECAR_FILES)


def pack_archive(out_dir: Path, archive: Path, cpu_variants: tuple[str, ...]) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(expected_files(cpu_variants)):
            tar.add(out_dir / path, arcname=path.as_posix(), recursive=False)
