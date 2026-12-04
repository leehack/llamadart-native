import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_package_openvino_sidecar import OpenVINOPackageTest
from package_openvino_sidecar import SDK_LIBS
from validate_openvino_sidecar import (
    MODULE, OWNER_EXPORTS, RUNTIME, RUNTIME_NEEDED, validate, validate_pair,
)
from test_mutate_embedded_identity import IDENTITY


class OpenVINOValidatorTest(unittest.TestCase):
    def setUp(self):
        fixture = OpenVINOPackageTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.sdk, self.payload = fixture.sdk, fixture.payload
        runtime = self.payload / RUNTIME
        plugin = b"\0" + b"libopenvino_intel_npu_plugin.so" + b"\0"
        for path in (runtime, self.sdk / SDK_LIBS[RUNTIME]):
            path.write_bytes(path.read_bytes() + plugin)
        from package_openvino_sidecar import manifest, notice_text
        (self.payload / "licenses/NOTICE.md").write_text(notice_text(self.payload))
        (self.payload / "llamadart-sidecar.json").write_text(json.dumps(manifest(self.payload)))
        self.dynamic = {"RPATH": ["$ORIGIN"], "NEEDED": sorted(RUNTIME_NEEDED | {"libggml-base.so.1"})}
        self.header = "ELF64   Advanced Micro Devices X86-64"
        self.symbol_table = ""

    def verify(self):
        with patch("validate_openvino_sidecar.dynamic", return_value=self.dynamic), \
                patch("validate_openvino_sidecar.elf", side_effect=lambda _, kind: (
                    self.header if kind == "--file-header" else self.symbol_table)):
            validate(self.payload, self.sdk)

    def test_baseline_and_dynamic_and_floor_mutations(self):
        self.verify()
        for tags, message in (
            ({"RUNPATH": ["$ORIGIN"], "NEEDED": self.dynamic["NEEDED"]}, "DT_RPATH"),
            ({**self.dynamic, "NEEDED": ["libggml-base.so.1"]}, "missing direct dependencies"),
            ({**self.dynamic, "NEEDED": [*self.dynamic["NEEDED"], "libggml.so.1"]}, "ggml registry"),
        ):
            with self.subTest(message=message):
                with patch.object(self, "dynamic", tags), self.assertRaisesRegex(ValueError, message):
                    self.verify()
        with patch.object(self, "symbol_table", " UND sqrtf@GLIBC_2.43"), \
                self.assertRaisesRegex(ValueError, "glibc imports exceed"):
            self.verify()

    def test_sidecar_layout_and_content_mutations(self):
        module = self.payload / MODULE
        renamed = self.payload / "libggml-openvino.so"
        module.rename(renamed)
        with self.assertRaisesRegex(ValueError, "unexpected or missing entries"):
            self.verify()
        renamed.rename(module)
        target = self.payload / "plugins.xml"
        original = target.read_bytes()
        target.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "plugins.xml differs"):
            self.verify()
        target.unlink()
        target.symlink_to(module)
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.verify()
        target.unlink()
        target.write_bytes(original)
        (self.payload / "licenses/openvino/EULA.txt").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "SDK license bytes differ"):
            self.verify()

    def test_paired_core_rejects_same_identity_and_mismatched_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            core = Path(temporary)
            library = core / "libllamadart.so"
            library.write_bytes(IDENTITY.replace(b"backends=cpu", b"backends=cpu,vulkan"))
            needed = self.dynamic["NEEDED"]
            with patch("validate_openvino_sidecar.dynamic", return_value={"SONAME": ["libggml-base.so.1"]}), \
                    patch("validate_openvino_sidecar.symbols", side_effect=[
                        (set(), OWNER_EXPORTS), ({"ggml_time_us"}, set()), (set(), {"ggml_time_us"}),
                    ]):
                validate_pair(self.payload, core, needed)
            library.write_bytes(IDENTITY)
            with self.assertRaisesRegex(ValueError, "independently built release core"):
                validate_pair(self.payload, core, needed)
            library.write_bytes(IDENTITY.replace(b"owner=a", b"owner=q"))
            with self.assertRaisesRegex(ValueError, "build identity: owner"):
                validate_pair(self.payload, core, needed)
            library.write_bytes(IDENTITY.replace(b"backends=cpu", b"backends=cpu,vulkan"))
            with patch("validate_openvino_sidecar.dynamic", return_value={"SONAME": ["libggml-base.so.1"]}), \
                    self.assertRaisesRegex(ValueError, "ggml-base dependency"):
                validate_pair(self.payload, core, [])

            with patch("validate_openvino_sidecar.dynamic", return_value={"SONAME": ["libggml-base.so.1"]}), \
                    patch("validate_openvino_sidecar.symbols", return_value=(
                        set(), OWNER_EXPORTS | {"llama_dart_openvino_plugins_xml"})), \
                    self.assertRaisesRegex(ValueError, "llama_dart_openvino_plugins_xml"):
                validate_pair(self.payload, core, needed)
