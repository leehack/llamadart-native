#!/usr/bin/env python3
"""Stage the OpenVINO contract fixtures and run each case in a fresh process."""

from __future__ import annotations

import argparse
import errno
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from mutate_embedded_identity import mutate  # noqa: E402
from package_openvino_sidecar import MODULE, RUNTIME  # noqa: E402
from validate_build_identity import KEYS  # noqa: E402
from validate_openvino_sidecar import PAIRED_FIELDS, PLUGIN_NAME, validate  # noqa: E402

RUNTIMES = (RUNTIME, "libtbb.so.12", "libOpenCL.so.1")
CPU_PLUGIN = "libopenvino_intel_cpu_plugin.so"
INVALID_SETTINGS = {
    "stateful": ("STATEFUL_EXECUTION", "invalid"),
    "profiling": ("PROFILING", "abc"),
    "enum": ("NPU_REQUANT_POLICY", "bogus"),
    "cache-only": ("COMPILED_MODEL_CACHE_ONLY", "1"),
    "unknown": ("TYPO", "1"),
    "device-list": ("DEVICE", "CPU,NPU"),
    "gpu": ("DEVICE", "GPU"),
}
ACCEPTED_SETTINGS = {
    "STATEFUL_EXECUTION": ("0",),
    "PROFILING": ("0", "1", "2"),
    "LOG_UNSUPPORTED_OPS": ("0", "1"),
    "LOG_SUPPORTS_OP": ("0", "1", "2"),
    "NPU_COMPILER_TYPE": ("DRIVER", "PLUGIN", "PREFER_PLUGIN"),
}
PAIR_CASES = [
    "pair-npu", "pair-cpu", "foreign-runtime", "own-runtime-preloaded", "ld-library-path-runtime",
    *[f"identity-{field}" for field in KEYS],
]
CONTRACT_CASES = [
    *PAIR_CASES, *[f"settings-{case}" for case in INVALID_SETTINGS], "settings-accepted",
    "npu-absent", "cpu-open", "default-not-contaminated", "load-all-ignores-sidecar",
    "device-conflict", "reopen", "sidecar-missing", "plugins-missing", "load-failed",
    "planted-plugin", "foreign-tbb", "foreign-opencl", "foreign-runtime-global-symbol",
    "foreign-runtime-after-load", "foreign-binding-after-load", "foreign-runtime-unchecked",
    "foreign-ggml-instance", "symlinked-sidecar", "plugin-list-mismatch-missing-device",
    "plugin-list-mismatch-dotdot", "plugin-list-mismatch-absolute", "plugin-list-mismatch-same-length",
    "plugin-directory",
    "sidecar-symlinked-file", "sidecar-symlinked-cpu-plugin", "clean-dlopen", "process-exit",
]


def link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source.resolve(), target)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copy2(source, target)


def stage_flat(source: Path, target: Path) -> None:
    for path in sorted(source.iterdir()):
        if path.is_file():
            link_or_copy(path, target / path.name)


def stage_core_archive(archive: Path, directory: Path) -> None:
    with tempfile.TemporaryDirectory() as temporary:
        with tarfile.open(archive) as tar:
            tar.extractall(temporary, filter="data")
        stage_flat(Path(temporary), directory)


def extract_sidecar(archive: Path, directory: Path) -> None:
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Unexpected archive entry: {member.name}")
        tar.extractall(directory, filter="data")


def prepare_model(scratch: Path, core: Path) -> Path:
    model = scratch / "openvino-tiny.gguf"
    if not model.exists():
        subprocess.run([core / "openvino_api_test", "make-model", model], check=True)
    return model


def prepare_contract(args: argparse.Namespace) -> None:
    core = args.scratch / "core"
    core.mkdir(parents=True, exist_ok=True)
    for library in args.core_bin.glob("*.so*"):
        if library.name != MODULE:
            (core / library.name).unlink(missing_ok=True)
            link_or_copy(library, core / library.name)
    for name in ("libllamadart.so", "openvino_api_test"):
        (core / name).unlink(missing_ok=True)
    link_or_copy(args.core_library, core / "libllamadart.so")
    link_or_copy(args.binary, core / "openvino_api_test")
    prepare_model(args.scratch, core)


def prepare_pair(args: argparse.Namespace) -> None:
    core, sidecar = (args.scratch / name for name in ("core", "sidecar"))
    core.mkdir(parents=True)
    sidecar.mkdir()
    stage_core_archive(args.core_archive, core)
    extract_sidecar(args.sidecar_archive, sidecar)
    validate(sidecar, args.sdk, core)

    command = [
        "g++", "-std=c++17", "-O2", "-pthread",
        "-I", ROOT / "src", "-I", ROOT / "third_party/llama.cpp/include",
        "-I", ROOT / "third_party/llama.cpp/ggml/include",
        ROOT / "tests/openvino_pair_smoke.cpp", "-L", core,
        "-Wl,-rpath,$ORIGIN", "-lllamadart", "-lllama", "-lggml", "-lggml-base", "-ldl",
        "-o", core / "openvino_api_test",
    ]
    subprocess.run(command, check=True)
    subprocess.run(["gcc", "-shared", "-fPIC", ROOT / "tests/openvino_canary.c", "-ldl",
                    "-o", args.scratch / "canary.so"], check=True)
    prepare_model(args.scratch, core)


def case_command(args: argparse.Namespace, name: str, scratch: Path,
                 core: Path, model: Path, environment: dict[str, str]) -> tuple[list, Path]:
    sidecar = scratch / "sidecar"
    sidecar.mkdir()
    stage_flat(args.sidecar_dir or args.scratch / "sidecar", sidecar)
    if args.core_archive:
        stage_flat(core, sidecar)
        core = sidecar
    if name != "pair-npu":
        link_or_copy(args.sdk / "runtime/lib/intel64" / CPU_PLUGIN, sidecar / CPU_PLUGIN)
    foreign = scratch / "foreign"
    foreign.mkdir()
    for soname in RUNTIMES:
        link_or_copy(sidecar / soname, foreign / soname)

    canary_dir = scratch / "canary"
    canary_dir.mkdir()
    runtime_plugins = set(PLUGIN_NAME.findall((sidecar / RUNTIME).read_bytes()))
    if len(runtime_plugins) < 6:
        raise ValueError("Expected at least six plugin names in the pinned runtime")
    canary = args.canary or args.scratch / "canary.so"
    marker = scratch / "marker"
    environment["LLAMADART_CANARY_MARKER"] = str(marker)
    for filename in (*sorted(file.decode() for file in runtime_plugins),
                     "libtbbmalloc.so.2", "libtbbbind_2_5.so.3", "libze_loader.so.1",
                     "libopenvino_intel_npu_compiler.so"):
        link_or_copy(canary, canary_dir / filename)

    binary = core / "openvino_api_test"

    def call(scenario: str, *parameters: object) -> list:
        return [binary, scenario, sidecar, *map(str, parameters)]

    if name in {"foreign-runtime", "foreign-tbb", "foreign-opencl", "foreign-runtime-after-load",
                "foreign-runtime-unchecked"}:
        return call(name, foreign), canary_dir
    if name in {"foreign-runtime-global-symbol", "foreign-binding-after-load"}:
        return call(name, args.fake_symbol), canary_dir
    if name == "foreign-ggml-instance":
        base = foreign / "libggml-base.so.1"
        # A hard link would be coalesced with the already loaded ggml object.
        shutil.copyfile(core / base.name, base)
        return [args.ggml_origin_test, core / "libllamadart.so", base, sidecar], canary_dir
    if name == "ld-library-path-runtime":
        environment["LD_LIBRARY_PATH"] = str(foreign)
    if name == "symlinked-sidecar":
        alias = scratch / "sidecar-alias"
        alias.symlink_to(sidecar, target_is_directory=True)
        sidecar = alias
    if name == "sidecar-symlinked-file":
        (sidecar / RUNTIME).unlink()
        (sidecar / RUNTIME).symlink_to(foreign / RUNTIME)
        return call("refusal", 3, RUNTIME), canary_dir

    if name == "sidecar-symlinked-cpu-plugin":
        plugin = sidecar / CPU_PLUGIN
        plugin.unlink()
        plugin.symlink_to(canary_dir / CPU_PLUGIN)
        return call("refusal", 16, f"plugin file: {CPU_PLUGIN}"), canary_dir

    xml = sidecar / "plugins.xml"
    if name.startswith("plugin-list-mismatch-"):
        text = xml.read_text()
        xml.unlink()
        gpu = '<plugin name="GPU" location="libopenvino_intel_gpu_plugin.so"/>\n'
        if name.endswith("missing-device"):
            text = text.replace(gpu, "")
        elif name.endswith("same-length"):
            original = text
            text = text.replace('location="libopenvino_intel_gpu_plugin.so"', 'location="../openvino_intel_gpu_plugin.so"')
            if text == original or len(text) != len(original):
                raise SystemExit("same-length fixture must change the bytes but not the length")
        elif name.endswith("dotdot"):
            text = text.replace('location="libopenvino_intel_gpu_plugin.so"', 'location="../canary/libopenvino_intel_gpu_plugin.so"')
        else:
            text = text.replace('location="libopenvino_intel_gpu_plugin.so"', f'location="{canary_dir}/libopenvino_intel_gpu_plugin.so"')
        xml.write_text(text)
        return call("refusal", 16, "plugin list: plugins.xml"), canary_dir
    if name == "plugin-directory":
        injected = sidecar / "openvino-2026.4.1"
        injected.mkdir()
        (injected / "plugins.xml").write_text('<ie><plugins><plugin name="CPU" location="libopenvino_intel_cpu_plugin.so"/></plugins></ie>')
        link_or_copy(canary, injected / CPU_PLUGIN)
        return call("refusal", 16, "plugin directory: openvino-2026.4.1"), canary_dir

    if name in {"sidecar-missing", "plugins-missing"}:
        missing = "libtbb.so.12" if name == "sidecar-missing" else "plugins.xml"
        (sidecar / missing).unlink()
        return call("refusal", 3, missing), canary_dir
    if name == "load-failed":
        module = sidecar / MODULE
        module.unlink()
        module.write_bytes(b"short")
        return call(name), canary_dir
    if name.startswith("identity-"):
        field = name.removeprefix("identity-")
        (sidecar / MODULE).unlink()
        shutil.copy2((args.sidecar_dir or args.scratch / "sidecar") / MODULE, sidecar / MODULE)
        mutate(sidecar / MODULE, field)
        if field in PAIRED_FIELDS:
            return call("mismatch", field), canary_dir
    if name.removeprefix("settings-") in INVALID_SETTINGS:
        key, value = INVALID_SETTINGS[name.removeprefix("settings-")]
        variable = f"GGML_OPENVINO_{key}"
        environment[variable] = value
        return call("refusal", 6, variable), canary_dir
    if name == "load-all-ignores-sidecar":
        merged = scratch / "merged"
        merged.mkdir()
        stage_flat(sidecar, merged)
        stage_flat(core, merged)
        environment["GGML_OPENVINO_DEVICE"] = "NPU"
        return call("load-all", merged), canary_dir

    cwd = canary_dir if name in {"symlinked-sidecar", "planted-plugin", "npu-absent",
                                 "own-runtime-preloaded", "ld-library-path-runtime"} else Path("/")
    return call(name, core, model), cwd


def run_case(args: argparse.Namespace, name: str) -> None:
    core = args.scratch / "core"
    model = args.scratch / "openvino-tiny.gguf"
    with tempfile.TemporaryDirectory(dir=args.scratch) as temporary:
        scratch = Path(temporary)
        env = {key: value for key, value in os.environ.items() if not key.startswith("GGML_OPENVINO_")}
        env.pop("LD_LIBRARY_PATH", None)
        command, cwd = case_command(args, name, scratch, core, model, env)
        if name == "settings-accepted":
            for variable, values in ACCEPTED_SETTINGS.items():
                for value in values:
                    subprocess.run(command, cwd=cwd, env={**env, f"GGML_OPENVINO_{variable}": value},
                                   check=True, timeout=45)
        else:
            subprocess.run(command, cwd=cwd, env=env, check=True, timeout=90)
        if name != "foreign-runtime-unchecked" and (scratch / "marker").exists():
            raise ValueError(f"Unexpected OpenVINO plugin load in {name}")
        if name == "foreign-runtime-unchecked":
            entries = set((scratch / "marker").read_text().splitlines())
            if not {CPU_PLUGIN, "libopenvino_intel_gpu_plugin.so", "libopenvino_auto_plugin.so"} <= entries:
                raise ValueError(f"Missing OpenVINO fixture markers: {sorted(entries)}")
    print(f"PASS {name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--case", choices=CONTRACT_CASES)
    parser.add_argument("--core-archive", type=Path)
    parser.add_argument("--sidecar-archive", type=Path)
    parser.add_argument("--sidecar-dir", type=Path)
    parser.add_argument("--core-bin", type=Path)
    parser.add_argument("--core-library", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--canary", type=Path)
    parser.add_argument("--fake-symbol", type=Path)
    parser.add_argument("--ggml-origin-test", type=Path)
    args = parser.parse_args()
    if args.list:
        print(";".join(CONTRACT_CASES))
        return
    if args.core_archive:
        prepare_pair(args)
        for name in PAIR_CASES:
            run_case(args, name)
    elif args.prepare:
        prepare_contract(args)
    else:
        run_case(args, args.case)


if __name__ == "__main__":
    main()
