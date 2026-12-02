#!/usr/bin/env python3
"""Fetch the pinned Linux x64 OpenVINO SDK and OpenCL C++ headers."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

RELEASE = "2026.4.1"
VERSION = f"{RELEASE}.22982.07f9c262b05"
RUNTIME_BUILD = "2026.4.1-22982-e213a147257-releases/2026/4"
SDK_DIRECTORY = f"openvino_toolkit_ubuntu24_{VERSION}_x86_64"
URL = f"https://storage.openvinotoolkit.org/repositories/openvino/packages/{RELEASE}/linux/{SDK_DIRECTORY}.tgz"
SIZE = 121_681_483
SHA256 = "772ce52d9b0aa375c77d391fccea71450d889c98b9af197bb8f05167a9dabd87"

CLHPP_VERSION = "v2025.07.22"
CLHPP_HEADERS = {
    "cl2.hpp": "f0b1b551739bc706f07b3053ebdc164e4abe2b6cdaa1620dd3665cbfba3d769b",
    "opencl.hpp": "3fd79183c830ba998b9cd3ea053050d6bbdd6f7099dc5c181a9d1f6fc75968cf",
}


def fetch_opencl_headers(output: Path) -> None:
    base = f"https://raw.githubusercontent.com/KhronosGroup/OpenCL-CLHPP/{CLHPP_VERSION}/include/CL/"
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        headers = Path(temporary) / "CL"
        headers.mkdir()
        for name, expected in CLHPP_HEADERS.items():
            with urllib.request.urlopen(base + name, timeout=120) as response:
                content = response.read(512 * 1024)
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"OpenCL C++ header SHA-256 mismatch: {name}")
            (headers / name).write_bytes(content)
        headers.rename(output / "CL")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(archive: Path, output: Path) -> Path:
    if archive.stat().st_size != SIZE or sha256(archive) != SHA256:
        raise ValueError("OpenVINO SDK archive size or SHA-256 mismatch")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / SDK_DIRECTORY
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        root = Path(temporary)
        with tarfile.open(archive, "r:gz") as sdk:
            for member in sdk:
                parts = PurePosixPath(member.name).parts
                if not parts or parts[0] != SDK_DIRECTORY or ".." in parts:
                    raise ValueError("OpenVINO SDK archive entry outside SDK directory")
                sdk.extract(member, root, filter="data")
        (root / SDK_DIRECTORY).rename(destination)
    return destination


def fetch(output: Path, archive: Path | None = None) -> Path:
    if archive is not None:
        return extract(archive, output)
    with tempfile.TemporaryDirectory() as temporary:
        download = Path(temporary) / "openvino.tgz"
        with urllib.request.urlopen(URL, timeout=120) as response, download.open("wb") as stream:
            remaining = SIZE
            while chunk := response.read(min(1024 * 1024, remaining + 1)):
                if len(chunk) > remaining:
                    raise ValueError("OpenVINO SDK archive exceeds pinned size")
                stream.write(chunk)
                remaining -= len(chunk)
        return extract(download, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--with-opencl-headers", action="store_true")
    args = parser.parse_args()
    try:
        sdk = fetch(args.output, args.archive)
        if args.with_opencl_headers:
            fetch_opencl_headers(args.output)
        print(sdk)
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
