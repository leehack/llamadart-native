import sys
import unittest
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from package_openvino_sidecar import plugin_xml


class OpenVINOPluginsXmlTest(unittest.TestCase):
    def test_packaged_text_names_all_seven_devices_with_bare_locations(self):
        header = (ROOT / "src/llama_dart_openvino_plugins.h").read_bytes()
        expected = header.split(b'R"xml(', 1)[1].split(b')xml"', 1)[0]
        self.assertEqual(plugin_xml(), expected)
        plugins = ElementTree.fromstring(expected).findall("./plugins/plugin")
        self.assertEqual(len(plugins), 7)
        self.assertEqual({entry.attrib["name"] for entry in plugins},
                         {"NPU", "CPU", "GPU", "AUTO", "MULTI", "HETERO", "BATCH"})
        for entry in plugins:
            self.assertRegex(entry.attrib["location"], r"^libopenvino_[a-z0-9_]+_plugin\.so$")
