#!/usr/bin/env python3
"""Validate an unpacked OpenVINO sidecar and optionally its release core pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree

from check_glibc_floor import imports_above_floor
from mutate_embedded_identity import read_identity
from openvino_sdk import sha256
from package_openvino_sidecar import (
    ICD_LICENSE, LICENSES, MANIFEST, MODULE, NOTICE, ROOT, RUNTIME, SDK_LIBS,
    manifest, notice_text, plugin_xml,
)

PAIRED_FIELDS = ("owner", "llama.cpp", "ggml", "patches", "target")
OWNER_EXPORTS = {
    "llama_dart_openvino_api_version", "llama_dart_openvino_probe", "llama_dart_openvino_open",
}
RUNTIME_NEEDED = {RUNTIME, "libtbb.so.12", "libOpenCL.so.1"}
PLUGIN_NAME = re.compile(rb"libopenvino_[a-z0-9_]+_plugin\.so")
EXPECTED_DEVICES = {"NPU", "CPU", "GPU", "AUTO", "MULTI", "HETERO", "BATCH"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def elf(path: Path, *args: str) -> str:
    return subprocess.check_output(["readelf", "--wide", *args, str(path)], text=True)


def dynamic(path: Path) -> dict[str, list[str]]:
    values: dict[str, list[str]] = {}
    for kind, value in re.findall(r"\((\w+)\)[^\n]*?\[([^\]]*)\]", elf(path, "--dynamic")):
        values.setdefault(kind, []).append(value)
    return values


def symbols(path: Path, prefixes: tuple[str, ...] = ("ggml_", "gguf_")) -> tuple[set[str], set[str]]:
    imports, exports = set(), set()
    for line in elf(path, "--dyn-syms").splitlines():
        fields = line.split()
        if len(fields) < 8 or not fields[0].endswith(":"):
            continue
        name = fields[7].split("@", 1)[0]
        if name.startswith(prefixes):
            (imports if fields[6] == "UND" else exports).add(name)
    return imports, exports


def licenses_match(directory: Path, sdk: Path) -> None:
    dist = directory / "licenses/openvino"
    source = sdk / "docs/licensing"
    shipped = {path.relative_to(dist) for path in dist.rglob("*")}
    expected = {path.relative_to(source) for path in source.rglob("*")}
    require(shipped == expected and bool(expected), "SDK licensing tree differs")
    for relative in sorted(expected):
        if (source / relative).is_file():
            require(sha256(dist / relative) == sha256(source / relative),
                    f"SDK license bytes differ: {relative}")
    require(sha256(directory / ICD_LICENSE) == sha256(ROOT / "third_party/OpenCL-ICD-Loader/LICENSE"),
            "OpenCL ICD Loader license differs")
    require((directory / NOTICE).read_text() == notice_text(directory), "Sidecar notice differs")


def validate_pair(directory: Path, core: Path, needed: list[str]) -> None:
    library = core / "libllamadart.so"
    _, _, core_id = read_identity(library.read_bytes())
    _, _, module_id = read_identity((directory / MODULE).read_bytes())
    require(core_id != module_id and "openvino" not in core_id["backends"].split(","),
            "Expected the independently built release core")
    for field in PAIRED_FIELDS:
        require(core_id[field] == module_id[field], f"build identity: {field}")

    base = core / "libggml-base.so.1"
    soname = dynamic(base).get("SONAME", [])
    ggml_base = [name for name in needed if name.startswith("libggml-base.so")]
    require(len(soname) == 1 and ggml_base == soname, "Module ggml-base dependency differs from the core SONAME")
    _, owner_exports = symbols(library, ("llama_dart_openvino_",))
    require(owner_exports == OWNER_EXPORTS,
            f"Unexpected OpenVINO owner exports: {sorted(owner_exports ^ OWNER_EXPORTS)}")
    imported, exported = symbols(directory / MODULE)
    _, core_exports = symbols(base)
    require(bool(imported) and imported <= core_exports, f"Missing ggml-base exports: {sorted(imported - core_exports)}")
    require(not exported & core_exports, f"Module also exports ggml-base symbols: {sorted(exported & core_exports)}")


def validate(directory: Path, sdk: Path, core: Path | None = None) -> None:
    require({path.name for path in directory.iterdir()} == {*LICENSES, MANIFEST, "licenses"},
            "Sidecar root contains unexpected or missing entries")
    for path in directory.rglob("*"):
        require(not path.is_symlink() and (path.is_file() or path.is_dir()),
                f"Expected a regular file or directory: {path.name}")
    require(all((directory / name).is_file() for name in (*LICENSES, MANIFEST)),
            "Sidecar payload must use regular files")
    require({path.name for path in (directory / "licenses").iterdir()} ==
            {"openvino", Path(ICD_LICENSE).name, Path(NOTICE).name}, "Sidecar licenses tree differs")

    module = directory / MODULE
    tags = dynamic(module)
    needed = tags.get("NEEDED", [])
    require(tags.get("RPATH") == ["$ORIGIN"] and "RUNPATH" not in tags, "Module needs DT_RPATH $ORIGIN")
    require(RUNTIME_NEEDED <= set(needed), f"Module is missing direct dependencies: {sorted(RUNTIME_NEEDED - set(needed))}")
    require(not any(name.startswith(("libggml.so", "libllama")) for name in needed),
            "Module links the ggml registry or llama")

    plugin_bytes = (directory / "plugins.xml").read_bytes()
    require(plugin_bytes == plugin_xml(), "plugins.xml differs from the owner header")
    plugins = list(ElementTree.fromstring(plugin_bytes).findall("./plugins/plugin"))
    require({plugin.attrib["name"] for plugin in plugins} == EXPECTED_DEVICES, "Unexpected plugin device names")
    locations = {plugin.attrib["location"] for plugin in plugins}
    require(all(PLUGIN_NAME.fullmatch(name.encode()) for name in locations), "Plugin locations must use bare filenames")
    runtime_plugins = {name.decode() for name in PLUGIN_NAME.findall((directory / RUNTIME).read_bytes())}
    require(bool(runtime_plugins) and runtime_plugins <= locations,
            f"Unlisted runtime plugins: {sorted(runtime_plugins - locations)}")

    for name, source in SDK_LIBS.items():
        require(sha256(directory / name) == sha256(sdk / source), f"SDK library bytes differ: {name}")
    licenses_match(directory, sdk)
    for name in LICENSES:
        if name.endswith(".so") or ".so." in name:
            library = directory / name
            header = elf(library, "--file-header")
            require("Advanced Micro Devices X86-64" in header and "ELF64" in header,
                    f"Expected Linux x64 ELF: {name}")
            violations = imports_above_floor(elf(library, "--dyn-syms"))
            require(not violations, f"{name}: glibc imports exceed the floor: {violations}")

    require(json.loads((directory / MANIFEST).read_text()) == manifest(directory), "Sidecar manifest differs")
    if core is not None:
        validate_pair(directory, core, needed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--core-dir", type=Path)
    args = parser.parse_args()
    try:
        validate(args.directory, args.sdk, args.core_dir)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(f"PASS OpenVINO sidecar ({args.directory / MODULE})")


if __name__ == "__main__":
    main()
