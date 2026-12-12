import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CC = shutil.which("cc")


@unittest.skipUnless(CC and sys.platform in ("linux", "darwin"), "requires cc and dlopen")
class LinuxDlopenSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        workspace = tempfile.TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        root = Path(workspace.name)
        cls.smoke = root / "dlopen-smoke"
        cls.library = root / "wrapper.so"
        cls.missing_symbol = root / "missing-symbol.so"
        subprocess.run(
            [CC, str(ROOT / "tools/linux_dlopen_smoke.c"), "-o", str(cls.smoke),
             *([] if sys.platform == "darwin" else ["-ldl"])],
            check=True,
        )
        shared_flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
        for library, source in (
            (cls.library, "#include <stdint.h>\nuint32_t llama_dart_tts_supported_model_types(void) { return 0xfe; }"),
            (cls.missing_symbol, "int other_symbol(void) { return 0; }"),
        ):
            subprocess.run([CC, *shared_flags, "-x", "c", "-", "-o", str(library)],
                           input=source, text=True, check=True)

    def run_smoke(self, *args) -> subprocess.CompletedProcess:
        return subprocess.run([self.smoke, *args], capture_output=True, text=True)

    def test_load_only_accepts_a_library_without_the_probe(self) -> None:
        self.assertEqual(0, self.run_smoke(self.missing_symbol).returncode)

    def test_exact_mask_passes(self) -> None:
        result = self.run_smoke(self.library, "0xfe")
        self.assertEqual(0, result.returncode, result.stderr)

    def test_mismatch_reports_both_masks(self) -> None:
        result = self.run_smoke(self.library, "0xfa")
        self.assertEqual(1, result.returncode, result.stderr)
        self.assertIn("TTS model types 0xfe, expected 0xfa", result.stderr)

    def test_missing_symbol_fails(self) -> None:
        result = self.run_smoke(self.missing_symbol, "0xfe")
        self.assertEqual(1, result.returncode, result.stderr)
        self.assertIn("dlsym failed", result.stderr)

    def test_bad_mask_is_a_usage_error(self) -> None:
        for mask in ("not-a-number", "", "0xfeg", "0x1000000fe", "-1", "  -1"):
            with self.subTest(mask=mask):
                result = self.run_smoke(self.library, mask)
                self.assertEqual(2, result.returncode, result.stderr)
                self.assertIn("Invalid expected TTS model types", result.stderr)

    def test_bad_argument_count_is_a_usage_error(self) -> None:
        result = self.run_smoke()
        self.assertEqual(2, result.returncode, result.stderr)
        self.assertIn("Usage:", result.stderr)
