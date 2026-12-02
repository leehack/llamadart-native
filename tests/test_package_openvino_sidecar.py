import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import package_openvino_sidecar as package
from test_mutate_embedded_identity import IDENTITY


class OpenVINOPackageTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.sdk = self.root / "sdk"
        self.build = self.root / "build"
        self.payload = self.root / "payload"
        self.build.mkdir()
        (self.build / package.MODULE).write_bytes(b"ELF\0" + IDENTITY + b"\0")
        (self.build / "libOpenCL.so.1").write_bytes(b"OpenCL")
        for filename, source in package.SDK_LIBS.items():
            path = self.sdk / source
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(filename.encode())
        self.sdk_licenses = self.sdk / "docs/licensing"
        self.sdk_licenses.mkdir(parents=True)
        (self.sdk_licenses / "EULA.txt").write_bytes(b"license fixture")
        package.assemble(self.build, self.sdk, self.payload)

    def test_manifest_lists_every_payload_file_and_notice(self):
        manifest = json.loads((self.payload / package.MANIFEST).read_text())
        self.assertEqual(manifest["build_identity"], IDENTITY.decode())
        self.assertEqual(manifest["llama_cpp_commit"], "b")
        self.assertEqual(manifest["devices"], ["NPU"])
        names = {entry["name"] for entry in manifest["files"]}
        self.assertEqual(names | {package.MANIFEST, "licenses"}, {path.name for path in self.payload.iterdir()})
        for entry in manifest["files"]:
            path = self.payload / entry["name"]
            self.assertEqual(entry["sha256"], package.sha256(path))
            self.assertEqual(entry["size"], path.stat().st_size)
        self.assertIn("licenses/openvino/EULA.txt", manifest["notices"])
        self.assertEqual((self.payload / "licenses/openvino/EULA.txt").read_bytes(),
                         (self.sdk_licenses / "EULA.txt").read_bytes())

    def test_archive_is_byte_reproducible_and_uses_regular_files(self):
        first, second = self.root / "one.tar.gz", self.root / "two.tar.gz"
        package.archive(self.payload, first)
        package.archive(self.payload, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        with tarfile.open(first) as archive:
            self.assertEqual(archive.getnames(), sorted(archive.getnames()))
            for entry in archive:
                self.assertTrue(entry.isfile() or entry.isdir())
                self.assertEqual(entry.mtime, 0)
