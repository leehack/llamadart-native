import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/llama.cpp/ggml/src/ggml-openvino"
EXPECTED_TYPES = {
    "DEVICE": "STR", "CACHE_DIR": "STR", "STATEFUL_EXECUTION": "BOOL",
    "PROFILING": "INT", "LOG_UNSUPPORTED_OPS": "BOOL", "LOG_SUPPORTS_OP": "INT",
    "NPU_COMPILER_TYPE": "STR",
}


def upstream_settings(source):
    table = source.split("constexpr env_var env_vars[] = {", 1)[1].split("};", 1)[0]
    return dict(re.findall(r'\{"GGML_OPENVINO_([A-Z0-9_]+)", env_type::(\w+)', table))


def abort_sites(sources):
    return {
        f"{name}:{source.count(chr(10), 0, match.start()) + 1}"
        for name, source in sources.items()
        for match in re.finditer(r"\bGGML_ABORT\s*\(", source)
    }


class OpenVINOEnvContractTest(unittest.TestCase):
    def test_allowlist_matches_the_reviewed_upstream_types(self):
        source = (UPSTREAM / "ggml-openvino-extra.cpp").read_text()
        types = upstream_settings(source)
        self.assertEqual({name: types.get(name) for name in EXPECTED_TYPES}, EXPECTED_TYPES)
        owner = (ROOT / "src/llama_dart_openvino.cpp").read_text()
        gate = owner.split("std::string invalid_setting", 1)[0]
        self.assertEqual(set(re.findall(r'"GGML_OPENVINO_([A-Z0-9_]+)"', gate)), set(EXPECTED_TYPES))
        changed = source.replace('{"GGML_OPENVINO_PROFILING", env_type::INT',
                                 '{"GGML_OPENVINO_PROFILING", env_type::STR')
        self.assertNotEqual(upstream_settings(changed)["PROFILING"], EXPECTED_TYPES["PROFILING"])

    def test_reviewed_abort_sites_cover_the_pinned_upstream(self):
        reviewed = (ROOT / "tests/fixtures/openvino_abort_sites.txt").read_text().splitlines()
        sites = {line.split(" ", 1)[0] for line in reviewed if line and not line.startswith("#")}
        sources = {path.relative_to(UPSTREAM).as_posix(): path.read_text()
                   for path in UPSTREAM.rglob("*") if path.suffix in {".cpp", ".c", ".hpp", ".h"}}
        self.assertEqual(abort_sites(sources), sites)
        changed = {**sources, "new.cpp": 'GGML_ABORT("new abort");\n'}
        self.assertNotEqual(abort_sites(changed), sites)
