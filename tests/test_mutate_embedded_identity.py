import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from mutate_embedded_identity import mutate

IDENTITY = (
    b"llamadart-native-build/1;owner=a;llama.cpp=b;ggml=c;patches=d;"
    b"config=Release;compiler=GCC;target=x;backends=cpu;options=e"
)


class MutateEmbeddedIdentityTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.module = Path(directory.name) / "module.so"

    def test_rewrites_one_field_preserving_size(self):
        contents = b"ELF\0" + IDENTITY + b"\0"
        self.module.write_bytes(contents)
        mutate(self.module, "owner", "f")
        self.assertEqual(self.module.read_bytes(), contents.replace(b"owner=a", b"owner=f"))

    def test_requires_exactly_one_identity(self):
        for contents in (b"ELF", IDENTITY + b"\0" + IDENTITY):
            with self.subTest(contents=contents):
                self.module.write_bytes(contents)
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    mutate(self.module, "owner")
                self.assertEqual(self.module.read_bytes(), contents)

    def test_refuses_new_length_or_unknown_field(self):
        self.module.write_bytes(IDENTITY)
        with self.assertRaisesRegex(ValueError, "same length"):
            mutate(self.module, "owner", "ff")
        with self.assertRaisesRegex(ValueError, "unknown field"):
            mutate(self.module, "missing")
        self.assertEqual(self.module.read_bytes(), IDENTITY)
