import pathlib
import re
import unittest


class GgufReadTests(unittest.TestCase):
    def test_wrapper_uses_file_pointer_gguf_reads(self):
        source = pathlib.Path(__file__).resolve().parents[1] / "src"
        path_reader = re.compile(r"\b(?:gguf_init_from_file|common_control_vector_load)\s*\(")
        comments = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
        for path in sorted(source.iterdir()):
            if path.suffix in {".cpp", ".h"}:
                with self.subTest(path=path.name):
                    code = comments.sub(" ", path.read_text(encoding="utf-8"))
                    match = path_reader.search(code)
                    self.assertIsNone(match, f"{path.name} uses a path reader")
