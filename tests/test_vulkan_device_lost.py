"""Run fault-injected software Vulkan against an unpacked Linux bundle."""

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "llama.cpp"
CASES = [
    ("decode", None),
    ("decode", "submit:1"),
    ("decode", "fence:1"),
    ("teardown", "submit:1"),
    ("teardown", "fence:1"),
    ("raw-free", "fence:1"),
    ("reload", "submit:1"),
    ("ctx-init", "submit:1"),
    ("projector", None),
    ("projector", "fence:1"),
    ("mtp", None),
    ("mtp", "fence:1"),
    ("mtp-init", "submit:3"),
    ("moe", None),
    ("moe", "submit:1"),
    ("moe", "fence:1"),
    ("dflash", None),
    ("dflash", "fence:1"),
    ("backend", "submit:1"),
]


READ_CASES = [
    (mode, fault)
    for mode in ("delayed-sync", "read-logits", "read-token", "read-embedding", "read-score")
    for fault in (None, "fence:1", "poll:1")
] + [("read-buffer", None), ("read-buffer", "fence:1"), ("event-wait", None), ("event-wait", "fence:1"),
     ("pending-write", None), ("pending-write", "fence:1"), ("pending-write", "submit:1")]


STATE_CASES = [
    (mode, fault)
    for mode in ("state-full", "state-seq", "state-device", "state-restore")
    for fault in (None, "fence:1")
]


def run(bundle, upstream, case_filter, baseline):
    compiler = os.environ.get("CXX", "c++")
    driver = os.environ.get("VK_DRIVER_FILES") or str(
        next(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))
    )
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="llamadart-device-loss-") as temp:
        work = Path(temp)
        layer = work / "libllamadart_test_device_lost.so"
        executable = work / "vulkan_device_lost_test"
        subprocess.run(
            [compiler, "-std=c++17", "-shared", "-fPIC",
             "-I", str(ROOT / "third_party" / "Vulkan-Headers" / "include"),
             str(ROOT / "tests" / "vulkan_device_lost_layer.cpp"), "-o", str(layer)],
            check=True,
        )
        subprocess.run(
            [compiler, "-std=c++17", "-I", str(ROOT / "src"),
             "-I", str(upstream / "include"), "-I", str(upstream / "ggml" / "include"),
             "-I", str(upstream / "src"),
             "-I", str(upstream / "tools" / "mtmd"),
             str(ROOT / "tests" / "vulkan_device_lost_test.cpp"),
             "-L", str(bundle), f"-Wl,-rpath-link,{bundle}",
             "-lllamadart", "-lmtmd", "-lllama", "-lggml", "-lggml-base",
             "-ldl", "-o", str(executable)],
            check=True,
        )
        (work / "llamadart_test_device_lost.json").write_text(json.dumps({
            "file_format_version": "1.1.2",
            "layer": {
                "name": "VK_LAYER_LLAMADART_test_device_lost",
                "type": "GLOBAL", "library_path": str(layer),
                "api_version": "1.3.0", "implementation_version": "1",
                "description": "Inject a Vulkan device loss",
            },
        }))
        env = {
            **os.environ,
            "LD_LIBRARY_PATH": str(bundle),
            "LLAMADART_BIN_DIR": str(bundle),
            "GGML_VK_VISIBLE_DEVICES": "0",
            "VK_DRIVER_FILES": driver,
            "VK_LAYER_PATH": str(work),
            "VK_INSTANCE_LAYERS": "VK_LAYER_LLAMADART_test_device_lost",
        }
        if baseline:
            env["LLAMADART_TEST_BASELINE"] = "1"
        subprocess.run([executable, "fixtures", work], env=env, check=True, timeout=60)
        failures = []
        for mode, fault in CASES if baseline else CASES + READ_CASES + STATE_CASES:
            case = f"{mode}/{fault or 'healthy'}"
            if case_filter and case not in case_filter:
                continue
            args = [executable, mode, work, *([fault] if fault else [])]
            result = subprocess.run(args, env=env, text=True, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=180)
            print(f"{case}: {result.returncode}\n{result.stdout}", flush=True)
            if result.returncode:
                failures.append(case)
        if failures:
            raise SystemExit(f"Failed scenarios: {', '.join(failures)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--case", action="append")
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    run(args.bundle.resolve(), args.upstream.resolve(), args.case, args.baseline)
