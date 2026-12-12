import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / 'tools'))
import build
import expected_tts_model_types as expected
from workflow_text import job_block, step_keys, step_name, step_running, steps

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

    def test_reads_every_input_as_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = checkout(Path(tmp), version=(1, 1, 1), soprano=True, lfm3_enum=True,
                            helper=True, prompt=True, pocket_enum=True, chatterbox_enum=True,
                            voices=True, read_tensor=True, kokoro_enum=True, voxcpm2_enum=True)
            header = root / HEADER.name
            header.write_bytes(HEADER.read_bytes())
            inputs = {header, root / 'CMakeLists.txt', root / 'tools/mtmd/mtmd.h',
                      root / 'tools/mtmd/mtmd-helper.h', root / 'common/chat.h'}
            for path in inputs:
                with path.open('a', encoding='utf-8') as stream:
                    comment = '# café\n' if path.name == 'CMakeLists.txt' else '// café\n'
                    stream.write(comment)

            read_text = Path.read_text
            reads = set()

            def tracked_read(path: Path, *, encoding: str | None = None) -> str:
                self.assertEqual('utf-8', encoding, str(path))
                reads.add(path)
                return read_text(path, encoding=encoding)

            with patch.object(Path, 'read_text', tracked_read):
                self.assertEqual(0xFE, expected.expected_model_types(root, header, require_floor=True))
            self.assertEqual(inputs, reads)

    def test_wrapper_and_cmake_enforce_expected_tts_model_types_at_compile_time(self) -> None:
        cmake = (ROOT / 'CMakeLists.txt').read_text(encoding='utf-8')
        wrapper = (ROOT / 'src/llama_dart_wrapper.cpp').read_text(encoding='utf-8')
        self.assertRegex(
            cmake,
            r'if\s*\(DEFINED LLAMADART_EXPECTED_TTS_MODEL_TYPES\)\s*'
            r'target_compile_definitions\(llamadart_lib PRIVATE\s+'
            r'LLAMADART_EXPECTED_TTS_MODEL_TYPES=\$\{LLAMADART_EXPECTED_TTS_MODEL_TYPES\}\)\s*endif\(\)',
        )
        self.assertRegex(
            wrapper,
            r'#ifdef LLAMADART_EXPECTED_TTS_MODEL_TYPES\s+'
            r'static_assert\(llama_dart_tts_build_model_types\s*==\s*LLAMADART_EXPECTED_TTS_MODEL_TYPES,'
            r'\s*"[^"]+"\);\s*#endif',
        )

    def test_build_py_passes_expected_tts_model_types_in_both_configure_paths(self) -> None:
        build_dir = Path('/tmp/fake-build')
        cases = (
            (build.configure_and_build, 'macos-arm64-full', {'extra_cmake_args': ['-DEXTRA=1']}),
            (build.configure_and_build_dir, build_dir, {'cmake_args': ['-DANDROID_ABI=arm64-v8a']}),
        )
        for configure, target, kwargs in cases:
            with self.subTest(configure=configure.__name__):
                with patch.object(build, 'run') as run, \
                     patch.object(build, 'resolve_build_dir_for_preset', return_value=build_dir), \
                     patch.object(build.expected_tts_model_types, 'expected_model_types', return_value=0xFE) as mask:
                    configure(target, jobs=2, **kwargs)
                mask.assert_called_once_with(build.THIRD_PARTY_DIR / 'llama.cpp',
                                             build.REPO_ROOT / 'src/llama_dart_wrapper.h', require_floor=True)
                self.assertIn('-DLLAMADART_EXPECTED_TTS_MODEL_TYPES=0xfe', run.call_args_list[0].args[0])

    def test_native_release_checks_packaged_macos_tts_model_types(self) -> None:
        apple = job_block('native_release.yml', 'build-apple')
        check = step_running(apple, 'llama_dart_tts_supported_model_types')
        self.assertIn("if: matrix.target == 'macos-arm64'", check)
        self.assertIn('run', step_keys(check))
        self.assertNotIn('continue-on-error', step_keys(check))
        self.assertIn('EXPECTED_TTS_MODEL_TYPES="$(python3 tools/expected_tts_model_types.py --require-floor)"', check)
        self.assertIn('python3 - "bin/${{ matrix.out_dir }}/libllamadart.dylib" "$EXPECTED_TTS_MODEL_TYPES"', check)
        self.assertIn('ctypes.CDLL(sys.argv[1]).llama_dart_tts_supported_model_types', check)
        self.assertRegex(check, r'if actual != expected:\n\s+raise SystemExit\(')

        names = [step_name(step) for step in steps(apple)]
        position = names.index(step_name(check))
        self.assertLess(names.index('Validate Apple wrapper exports'), position)
        self.assertLess(position, names.index('Upload'))


class PinnedCheckoutTest(unittest.TestCase):
    @unittest.skipUnless((ROOT / 'third_party/llama.cpp/tools/mtmd/mtmd.h').exists(), 'no llama.cpp checkout')
    def test_the_checked_out_llama_cpp_has_a_mask_with_qwen3(self) -> None:
        mask = expected.expected_model_types(ROOT / 'third_party/llama.cpp', HEADER)
        self.assertTrue(mask & QWEN3)


if __name__ == '__main__':
    unittest.main()
