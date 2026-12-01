import io
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import openvino_sdk as sdk


class OpenVINOSDKTest(unittest.TestCase):
    def test_refuses_bytes_that_fail_the_pin(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "fixture.tar.gz"
            archive.write_bytes(b"test")
            with self.assertRaisesRegex(ValueError, "size or SHA-256 mismatch"):
                sdk.extract(archive, root / "sdk")
            self.assertFalse((root / "sdk").exists())

    @unittest.skipUnless(hasattr(tarfile, "data_filter"), "SDK extraction requires the data filter")
    def test_checks_archive_paths_even_with_validated_bytes(self):
        for name, target, refused in (
            (f"{sdk.SDK_DIRECTORY}/lib/fixture.so", None, False),
            (f"{sdk.SDK_DIRECTORY}/../../outside", None, True),
            (f"{sdk.SDK_DIRECTORY}/outside-link", "../../outside", True),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                archive = root / "fixture.tar.gz"
                with tarfile.open(archive, "w:gz") as tar:
                    member = tarfile.TarInfo(name)
                    if target is None:
                        member.size = 1
                        tar.addfile(member, io.BytesIO(b"x"))
                    else:
                        member.type = tarfile.SYMTYPE
                        member.linkname = target
                        tar.addfile(member)
                with patch.object(sdk, "SIZE", archive.stat().st_size), patch.object(sdk, "SHA256", sdk.sha256(archive)):
                    if refused:
                        with self.assertRaises((ValueError, tarfile.FilterError)):
                            sdk.extract(archive, root / "sdk")
                    else:
                        result = sdk.extract(archive, root / "sdk")
                        self.assertEqual((result / "lib/fixture.so").read_bytes(), b"x")
                self.assertFalse((root / "outside").exists())
