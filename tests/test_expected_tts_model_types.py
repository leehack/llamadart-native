import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import expected_tts_model_types as expected

HEADER = ROOT / 'src/llama_dart_wrapper.h'
QWEN3, LFM3, SOPRANO, CHATTERBOX, POCKET = 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5

KOKORO, VOXCPM2 = 1 << 6, 1 << 7

MTMD = 'enum mtmd_gen_audio_type {\n    MTMD_GEN_AUDIO_TYPE_NONE = 0,\n    MTMD_GEN_AUDIO_TYPE_QWEN3TTS,\n%s};\n%s'


def checkout(root: Path, *, soprano=False, lfm3_enum=False, helper=False, prompt=False,
             pocket_enum=False, chatterbox_enum=False, voices=False, read_tensor=False,
             kokoro_enum=False, voxcpm2_enum=False, version=None) -> Path:
    enums = ''.join(
        f'    MTMD_GEN_AUDIO_TYPE_{name},\n'
        for name, present in (('POCKETTTS', pocket_enum), ('SOPRANO', soprano), ('LFM3A', lfm3_enum),
                              ('CHATTERBOX', chatterbox_enum), ('KOKORO', kokoro_enum), ('VOXCPM2', voxcpm2_enum))
        if present)
    functions = ('mtmd_bitmap * mtmd_gen_audio_get_voice(const mtmd_context * ctx, const char * name);\n'
                 if voices else '') + (
        'size_t mtmd_gen_audio_read_tensor(mtmd_context * ctx, const char * name, float * out, size_t n_max);\n'
        if read_tensor else '')
    for name, text in {
        'tools/mtmd/mtmd.h': MTMD % (enums, functions),
        'tools/mtmd/mtmd-helper.h': 'bool mtmd_helper_gen_audio_next_is_text(void*);\n' if helper else '',
        'common/chat.h': 'std::string common_chat_get_tts_prompt();\n' if prompt else '',
    }.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    if version is not None:
        (root / 'CMakeLists.txt').write_text(''.join(
            f'set(LLAMA_VERSION_{part} {value})\n'
            for part, value in zip(('MAJOR', 'MINOR', 'PATCH'), version)
        ), encoding='utf-8')
    return root


class ExpectedTtsModelTypesTest(unittest.TestCase):
    def mask(self, **features) -> int:
        with tempfile.TemporaryDirectory() as tmp:
            return expected.expected_model_types(checkout(Path(tmp), **features), HEADER)

    def test_a_checkout_without_optional_generators_reports_qwen3_only(self) -> None:
        self.assertEqual(QWEN3, self.mask())

    def test_soprano_follows_its_enumerator(self) -> None:
        self.assertEqual(QWEN3 | SOPRANO, self.mask(soprano=True))

    def test_lfm3_needs_the_enumerator_the_helper_and_the_prompt_function(self) -> None:
        self.assertEqual(QWEN3 | LFM3, self.mask(lfm3_enum=True, helper=True, prompt=True))
        for missing in ({'helper': True, 'prompt': True}, {'lfm3_enum': True, 'prompt': True}, {'lfm3_enum': True, 'helper': True}):
            self.assertEqual(QWEN3, self.mask(**missing), missing)

    def test_the_v080_shape_reports_the_mask_the_macos_and_android_bundles_do(self) -> None:
        self.assertEqual(0xE, self.mask(soprano=True, lfm3_enum=True, helper=True, prompt=True, pocket_enum=True))

    def test_pocket_tts_needs_voice_bitmaps(self) -> None:
        self.assertEqual(QWEN3, self.mask(pocket_enum=True))
        self.assertEqual(QWEN3 | POCKET, self.mask(pocket_enum=True, voices=True))

    def test_chatterbox_needs_the_enumerator_voices_and_tensor_reads(self) -> None:
        self.assertEqual(QWEN3 | CHATTERBOX, self.mask(chatterbox_enum=True, voices=True, read_tensor=True))
        for missing in ({'voices': True, 'read_tensor': True}, {'chatterbox_enum': True, 'read_tensor': True},
                        {'chatterbox_enum': True, 'voices': True}):
            self.assertEqual(QWEN3, self.mask(**missing), missing)

    def test_the_v090_shape_keeps_its_mask(self) -> None:
        self.assertEqual(0x3E, self.mask(soprano=True, lfm3_enum=True, helper=True, prompt=True, pocket_enum=True,
                                         chatterbox_enum=True, voices=True, read_tensor=True))

    def test_kokoro_needs_the_enumerator_voices_and_the_prompt_function(self) -> None:
        self.assertEqual(QWEN3 | KOKORO, self.mask(kokoro_enum=True, voices=True, prompt=True))
        for missing in ({'voices': True, 'prompt': True}, {'kokoro_enum': True, 'prompt': True},
                        {'kokoro_enum': True, 'voices': True}):
            self.assertEqual(QWEN3, self.mask(**missing), missing)

    def test_voxcpm2_follows_its_enumerator(self) -> None:
        self.assertEqual(QWEN3 | VOXCPM2, self.mask(voxcpm2_enum=True))

    def test_the_v111_shape_reports_every_type(self) -> None:
        self.assertEqual(0xFE, self.mask(soprano=True, lfm3_enum=True, helper=True, prompt=True, pocket_enum=True,
                                         chatterbox_enum=True, voices=True, read_tensor=True,
                                         kokoro_enum=True, voxcpm2_enum=True))

    def test_version_floor_rejects_missing_known_types(self) -> None:
        for version, floor in (
            ((0, 8, 0), 0xE), ((0, 8, 2), 0xE), ((0, 9, 0), 0x3E),
            ((1, 1, 1), 0xFE), ((1, 2, 0), 0xFE),
        ):
            with self.subTest(version=version):
                with self.assertRaisesRegex(SystemExit, f'below.*floor 0x{floor:x}'):
                    self.mask(version=version, soprano=True, lfm3_enum=True, helper=True,
                              pocket_enum=True, chatterbox_enum=True, voices=True, read_tensor=True,
                              kokoro_enum=True, voxcpm2_enum=True)

    def test_the_floor_allows_known_versions_with_every_required_bit(self) -> None:
        self.assertEqual(0xE, self.mask(version=(0, 8, 0), soprano=True, lfm3_enum=True,
                                       helper=True, prompt=True))
        self.assertEqual(0x3E, self.mask(version=(0, 9, 0), soprano=True, lfm3_enum=True,
                                        helper=True, prompt=True, pocket_enum=True, chatterbox_enum=True,
                                        voices=True, read_tensor=True))
        self.assertEqual(0xFE, self.mask(version=(1, 1, 1), soprano=True, lfm3_enum=True,
                                        helper=True, prompt=True, pocket_enum=True, chatterbox_enum=True,
                                        voices=True, read_tensor=True, kokoro_enum=True, voxcpm2_enum=True))

    def test_release_mode_requires_version_information(self) -> None:
        command = [sys.executable, str(ROOT / 'tools/expected_tts_model_types.py'), '--require-floor']
        with tempfile.TemporaryDirectory() as tmp:
            root = checkout(Path(tmp))
            for metadata in (None, 'set(LLAMA_VERSION_MAJOR 1)\n'):
                if metadata is not None:
                    (root / 'CMakeLists.txt').write_text(metadata, encoding='utf-8')
                result = subprocess.run([*command, str(root)], capture_output=True, text=True)
                self.assertNotEqual(0, result.returncode)
                self.assertIn('cannot determine llama.cpp version', result.stderr)
            checkout(root, version=(0, 7, 0))
            result = subprocess.run([*command, str(root)], check=True, capture_output=True, text=True)
            self.assertEqual('0x2\n', result.stdout)

    def test_a_moved_mtmd_header_is_an_error_not_an_empty_answer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = checkout(Path(tmp))
            (root / 'tools/mtmd/mtmd.h').write_text('')
            with self.assertRaises(SystemExit):
                expected.expected_model_types(root, HEADER)

    def test_the_command_prints_the_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = checkout(Path(tmp), soprano=True)
            out = subprocess.run([sys.executable, str(ROOT / 'tools/expected_tts_model_types.py'), str(root)],
                                 check=True, capture_output=True, text=True).stdout
        self.assertEqual('0xa\n', out)


class PinnedCheckoutTest(unittest.TestCase):
    @unittest.skipUnless((ROOT / 'third_party/llama.cpp/tools/mtmd/mtmd.h').exists(), 'no llama.cpp checkout')
    def test_the_checked_out_llama_cpp_has_a_mask_with_qwen3(self) -> None:
        mask = expected.expected_model_types(ROOT / 'third_party/llama.cpp', HEADER)
        self.assertTrue(mask & QWEN3)


if __name__ == '__main__':
    unittest.main()
