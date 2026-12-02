import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from validate_openvino_sidecar import PAIRED_FIELDS


class OpenVINOIdentityFieldsTest(unittest.TestCase):
    def test_runtime_and_packaged_validator_compare_the_same_five_fields(self):
        header = (ROOT / "src/llama_dart_openvino_identity.h").read_text()
        fields = re.search(r"paired_fields\[\] = \{([^}]+)\}", header)[1]
        self.assertEqual(tuple(re.findall(r'"([^"]+)"', fields)), PAIRED_FIELDS)
        self.assertEqual(len(PAIRED_FIELDS), 5)
