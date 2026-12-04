#!/usr/bin/env python3
"""Build the flat Linux x64 OpenVINO sidecar from its owner build and pinned SDK."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import re
import shutil
import tarfile

from check_glibc_floor import GLIBC_FLOOR
from mutate_embedded_identity import read_identity
from openvino_sdk import RELEASE, SHA256, VERSION, sha256

ROOT = Path(__file__).resolve().parents[1]
MODULE = "libllamadart-openvino.so"
RUNTIME = "libopenvino.so.2650"
MANIFEST = "llamadart-sidecar.json"
ICD_LICENSE = "licenses/OpenCL-ICD-Loader-LICENSE"
NOTICE = "licenses/NOTICE.md"
SDK_LIBS = {
    RUNTIME: f"runtime/lib/intel64/libopenvino.so.{RELEASE}",
    "libopenvino_intel_npu_plugin.so": "runtime/lib/intel64/libopenvino_intel_npu_plugin.so",
    "libopenvino_intel_npu_compiler_loader.so": "runtime/lib/intel64/libopenvino_intel_npu_compiler_loader.so",
    "libopenvino_intel_npu_vm_runtime.so": "runtime/lib/intel64/libopenvino_intel_npu_vm_runtime.so",
    "libtbb.so.12": "runtime/3rdparty/tbb/lib/libtbb.so.12.13",
}
LICENSES = {name: "Intel-OpenVINO-EULA" for name in SDK_LIBS}
LICENSES.update({MODULE: "MIT", "plugins.xml": "MIT", "libOpenCL.so.1": "Apache-2.0", "libtbb.so.12": "Apache-2.0"})


def plugin_xml() -> bytes:
    header = (ROOT / "src/llama_dart_openvino_plugins.h").read_bytes()
    match = re.search(rb'llama_dart_openvino_plugins_xml\[\] = R"xml\((.*?)\)xml";', header, re.DOTALL)
    if match is None:
        raise ValueError("OpenVINO plugin list is missing from the owner header")
    return match[1]


def file_record(path: Path) -> dict:
    role = {MODULE: "module", "plugins.xml": "config"}.get(path.name, "runtime")
    return {
        "name": path.name, "role": role, "sha256": sha256(path),
        "size": path.stat().st_size, "license": LICENSES[path.name],
    }


def manifest(directory: Path) -> dict:
    module = (directory / MODULE).read_bytes()
    start, end, identity = read_identity(module)
    upstream = ROOT / "third_party/llama.cpp/ggml/src/ggml-backend-impl.h"
    backend_version = re.search(r"^\s*#define GGML_BACKEND_API_VERSION (\d+)$", upstream.read_text(), re.MULTILINE)
    if backend_version is None:
        raise ValueError("ggml backend ABI version is missing")
    return {
        "schema": 1,
        "bundle": "linux-x64",
        "backend": "openvino",
        "module": MODULE,
        "owner_api_version": 1,
        "shim_abi": 1,
        "build_identity": module[start:end].decode(),
        "llama_cpp_commit": identity["llama.cpp"].split("+dirty.")[0],
        "ggml_backend_api_version": int(backend_version[1]),
        "openvino": {"version": VERSION, "archive_sha256": SHA256},
        "glibc_floor": ".".join(map(str, GLIBC_FLOOR)),
        "devices": ["NPU"],
        "files": [file_record(directory / name) for name in sorted(LICENSES)],
        "notices": sorted(path.relative_to(directory).as_posix()
                          for path in (directory / "licenses").rglob("*") if path.is_file()),
    }


def notice_text(directory: Path) -> str:
    files = "\n".join(
        f'- `{name}` (`{sha256(directory / name)}`)'
        for name in SDK_LIBS if LICENSES[name] == "Intel-OpenVINO-EULA"
    )
    return f"""# OpenVINO sidecar notices

The Intel binaries below are distributed under the Intel OpenVINO Distribution
License. See `openvino/EULA.txt` and `openvino/redist.txt`.

{files}

`libtbb.so.12` is distributed under Apache-2.0. See
`openvino/Apache_license.txt` and `openvino/onetbb_third-party-programs.txt`.

`libOpenCL.so.1` is built from the Khronos OpenCL ICD Loader and uses
`OpenCL-ICD-Loader-LICENSE`. The owner module uses the Khronos OpenCL C++
headers under the same Apache-2.0 license.

Applications bundling this sidecar must pass these notices and license files
to their users.
"""


def assemble(build_dir: Path, sdk: Path, directory: Path) -> None:
    directory.mkdir(parents=True)
    for name in (MODULE, "libOpenCL.so.1"):
        shutil.copyfile(build_dir / name, directory / name)
    for name, source in SDK_LIBS.items():
        shutil.copyfile(sdk / source, directory / name)
    (directory / "plugins.xml").write_bytes(plugin_xml())
    shutil.copytree(sdk / "docs/licensing", directory / "licenses/openvino")
    shutil.copyfile(ROOT / "third_party/OpenCL-ICD-Loader/LICENSE", directory / ICD_LICENSE)
    (directory / NOTICE).write_text(notice_text(directory))
    (directory / MANIFEST).write_text(json.dumps(manifest(directory), indent=2) + "\n")


def archive(directory: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as gzip_stream:
        with tarfile.open(mode="w|", fileobj=gzip_stream) as tar:
            for path in sorted(directory.rglob("*")):
                entry = tar.gettarinfo(str(path), path.relative_to(directory).as_posix())
                entry.uid = entry.gid = entry.mtime = 0
                entry.uname = entry.gname = ""
                entry.mode = 0o755 if entry.isdir() else 0o644
                if entry.isfile():
                    with path.open("rb") as contents:
                        tar.addfile(entry, contents)
                else:
                    tar.addfile(entry)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        assemble(args.build_dir, args.sdk, args.directory)
        archive(args.directory, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
