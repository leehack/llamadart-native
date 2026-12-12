import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from ci_scope import (
    NON_APPLE, NON_APPLE_PREFIXES, apple_native_required, apple_xcframework_required,
    changed_paths, native_required, pinned_llama_cpp, upstream_rows, validate_results,
)
sys.path.insert(0, str(ROOT / 'scripts'))
from verify_release_provenance import workflow_job

JOBS = ('android-arm64-isa', 'android-vulkan-shaders', 'kleidiai-dispatch-emulated',
        'windows-arm64-kleidiai', 'windows-arm64-vulkan', 'windows-x64-runtime-closure',
        'linux-artifact-contract', 'openvino-sidecar-contract',
        'wrapper-contract', 'msvc-mtmd-link-contract', 'macos-exit-teardown')
APPLE_JOBS = ('macos-exit-teardown',)


class ScopeTests(unittest.TestCase):
    def test_contributing_cmake_floor_covers_presets_and_cmakelists(self):
        contributing = (ROOT / 'CONTRIBUTING.md').read_text(encoding='utf-8')
        cmakelists = (ROOT / 'CMakeLists.txt').read_text(encoding='utf-8')
        presets = json.loads((ROOT / 'CMakePresets.json').read_text(encoding='utf-8'))['cmakeMinimumRequired']
        version = r'(\d+\.\d+(?:\.\d+)?)'
        documented = re.search(rf'^- CMake {version} or newer\b', contributing, re.MULTILINE)
        direct = re.search(rf'^cmake_minimum_required\(VERSION {version}\b', cmakelists, re.MULTILINE)
        self.assertIsNotNone(documented, 'CONTRIBUTING.md is missing a CMake version floor')
        self.assertIsNotNone(direct, 'CMakeLists.txt is missing a CMake version floor')

        def parts(text):
            return tuple(map(int, (text + '.0').split('.')[:3]))

        preset_floor = (presets['major'], presets['minor'], presets['patch'])
        self.assertGreaterEqual(parts(documented[1]), max(preset_floor, parts(direct[1])))

    def test_known_tooling_and_docs_avoid_compilation(self):
        for path in ('docs/release_version_policy.md', 'README.md',
                     'scripts/release_publication.py', 'tests/test_release_contract.py'):
            with self.subTest(path=path):
                self.assertFalse(native_required([path]))

    def test_apple_xcframework_scope(self):
        self.assertFalse(apple_xcframework_required(['docs/release_version_policy.md']))
        self.assertTrue(apple_xcframework_required([]))
        for path in (
            'tests/test_apple_xcframework.py',
            'tools/apple_bundle_metadata.py',
            'tools/package_apple_xcframework.py',
            'tools/validate_apple_xcframework.py',
            'tools/apple/PrivacyInfo.xcprivacy',
            '.github/workflows/validate_release_provenance.yml',
            'tools/ci_scope.py',
        ):
            with self.subTest(path=path):
                self.assertTrue(apple_xcframework_required(['README.md', path]))

    def test_provenance_workflow_routes_apple_job_through_scope(self):
        workflow = (ROOT / '.github/workflows/validate_release_provenance.yml').read_text()
        changes = workflow_job(workflow, 'changes')
        self.assertIn('fetch-depth: 0', changes)
        self.assertIn('github.event.pull_request.base.sha || github.event.before', changes)
        self.assertIn('tools/ci_scope.py --apple-xcframework', changes)
        apple = workflow_job(workflow, 'macos-apple-xcframework-tools')
        self.assertIn('needs: changes', apple)
        self.assertIn("if: needs.changes.outputs.apple_xcframework == 'true'", apple)
        for name in ('verify', 'python310-linux-artifact-tools'):
            self.assertNotIn('needs: changes', workflow_job(workflow, name))

    def test_runtime_shared_unknown_and_platform_inputs_keep_all_lanes(self):
        for path in ('src/wrapper.c', 'tests/tts_api_test.c',
                     'tests/test_kleidiai_windows.py', 'tests/new_test.py',
                     'tools/build.py', 'tools/package_linux_artifact.py',
                     'CMakePresets.json', 'CMakeLists.txt', '.gitmodules',
                     'third_party/llama.cpp', '.github/workflows/native_release.yml',
                     '.github/workflows/validate_wrapper.yml', 'tools/ci_scope.py',
                     'new/dependency.lock', 'docs/native.c', 'AGENTS.md'):
            with self.subTest(path=path):
                self.assertTrue(native_required(['README.md', path]))
        self.assertTrue(native_required([]))

    def test_real_git_add_modify_rename_delete_and_missing_diff(self):
        with tempfile.TemporaryDirectory() as temp:
            def git(*args):
                return subprocess.check_output(['git', '-C', temp, *args], stderr=subprocess.DEVNULL).decode().strip()
            git('init'); git('config','user.email','fixture@example.test'); git('config','user.name','Fixture')
            root=Path(temp); (root/'src').mkdir(); (root/'docs').mkdir()
            (root/'src/native.c').write_text('original\n'); (root/'README.md').write_text('original\n')
            git('add','.'); git('commit','-m','base'); base=git('rev-parse','HEAD')
            previous=Path.cwd()
            try:
                os.chdir(temp)
                (root/'README.md').write_text('updated\n'); git('add','.');git('commit','-m','docs')
                self.assertFalse(native_required(changed_paths(base)))
                (root/'docs/new.md').write_text('new\n');git('add','.');git('commit','-m','add docs')
                self.assertFalse(native_required(changed_paths(base)))
                git('mv','src/native.c','docs/native.md');git('commit','-m','rename')
                paths=changed_paths(base)
                self.assertIn('src/native.c',paths);self.assertIn('docs/native.md',paths)
                self.assertTrue(native_required(paths))
                rename=git('rev-parse','HEAD');(root/'unknown.lock').write_text('dependency\n');git('add','.');git('commit','-m','unknown')
                self.assertTrue(native_required(changed_paths(rename)))
                unknown=git('rev-parse','HEAD');git('rm','unknown.lock');git('commit','-m','delete')
                self.assertTrue(native_required(changed_paths(unknown)))
                self.assertTrue(native_required(changed_paths('0'*40)))
                with self.assertRaises(subprocess.CalledProcessError): changed_paths('missing-ref')
            finally: os.chdir(previous)

    def test_apple_inputs_and_unknowns_select_the_macos_lane_on_pull_requests(self):
        for path in ('src/llama_dart_wrapper.cpp', 'src/llama_dart_openvino.cpp',
                     'tests/exit_teardown_test.cpp', 'tests/openvino_pair_smoke.cpp',
                     'CMakeLists.txt', 'CMakePresets.json', 'cmake/openvino_tests.cmake',
                     'third_party/llama.cpp', 'patches/llama.cpp/series.json',
                     'tools/build.py', 'tools/android_hexagon.py', 'tools/openvino_sdk.py',
                     'tools/windows_runtime.py', 'tools/validate_exports.py',
                     'tools/apple/metal_floor_check.m', 'tools/ci_scope.py',
                     'tests/test_ci_scope.py', 'tests/test_apple_xcframework.py',
                     '.github/workflows/validate_wrapper.yml',
                     '.github/workflows/native_release.yml',
                     '.github/workflows/metal_os_floor.yml',
                     'scripts/publish_prepared_release.py', 'tools/new_tool.py',
                     'tests/new_test.py', 'new/dependency.lock', 'AGENTS.md'):
            with self.subTest(path=path):
                self.assertTrue(apple_native_required(
                    ['README.md', 'tools/package_linux_artifact.py', path], 'pull_request'))
        self.assertTrue(apple_native_required([], 'pull_request'))

    def test_macos_exit_teardown_builds_and_runs_tts_api_test(self):
        workflow = (ROOT / '.github/workflows/validate_wrapper.yml').read_text(encoding='utf-8')
        macos = workflow_job(workflow, 'macos-exit-teardown')
        build = macos.split('- name: Build the exit teardown test\n', 1)[1].split('- name:', 1)[0]
        self.assertRegex(build, r'\bllamadart_tts_api_test\b')
        run = macos.split('- name: Run the exit teardown scenarios\n', 1)[1].split('- name:', 1)[0]
        selection = re.search(r'ctest --test-dir \$\{\{ matrix\.build_dir \}\} -R "([^"]+)"', run)
        self.assertIsNotNone(selection)
        self.assertIn('tts_api', selection[1].split('|'))

    def test_android_linux_and_windows_only_inputs_skip_the_macos_lane_on_pull_requests(self):
        paths = sorted(NON_APPLE) + [
            '.github/actions/openvino-sidecar-build/action.yml',
            'tools/docker/linux.Dockerfile',
            'tools/qualification/windows_consumer/run.ps1',
        ]
        for path in paths:
            with self.subTest(path=path):
                self.assertTrue(native_required([path]))
                self.assertFalse(apple_native_required([path], 'pull_request'))
                self.assertFalse(apple_native_required(['docs/android_hexagon.md', path], 'pull_request'))
        self.assertFalse(apple_native_required(paths, 'pull_request'))
        self.assertFalse(apple_native_required(['docs/release_version_policy.md'], 'pull_request'))

    def test_main_keeps_the_macos_lane_for_every_native_change(self):
        for event in ('push', 'workflow_dispatch', 'schedule', ''):
            with self.subTest(event=event):
                self.assertTrue(apple_native_required(['tools/package_linux_artifact.py'], event))
                self.assertTrue(apple_native_required([], event))
                self.assertFalse(apple_native_required(['README.md'], event))

    def test_non_apple_inputs_exist_and_no_apple_build_reads_them(self):
        self.assertFalse({path for path in NON_APPLE if not (ROOT / path).is_file()})
        for prefix in NON_APPLE_PREFIXES:
            with self.subTest(prefix=prefix):
                self.assertTrue(any(ROOT.glob(prefix + '*')), prefix)
        cmake = '\n'.join(
            line for path in [ROOT / 'CMakeLists.txt', *sorted((ROOT / 'cmake').glob('*.cmake'))]
            for line in path.read_text().splitlines() if not line.lstrip().startswith('#'))
        build = (ROOT / 'tools/build.py').read_text()
        imported = set(re.findall(r'^import (\w+)$', build, re.MULTILINE))
        for path in NON_APPLE:
            with self.subTest(path=path):
                self.assertNotIn(Path(path).name, cmake)
                self.assertNotIn(Path(path).stem, imported)

    def test_aggregate_fails_for_missing_failed_cancelled_or_wrongly_skipped_lane(self):
        for native, apple in (('true', 'true'), ('true', 'false'), ('false', 'false')):
            needs={'changes':{'result':'success','outputs':{'native':native,'apple':apple}}}
            for job in JOBS:
                selected = apple if job in APPLE_JOBS else native
                needs[job]={'result':'success' if selected=='true' else 'skipped'}
            self.assertTrue(validate_results(needs))
            for job in ('changes',*JOBS):
                expected = needs[job]['result']
                for bad in ('failure','cancelled','skipped' if expected=='success' else 'success'):
                    with self.subTest(native=native, apple=apple, job=job, bad=bad):
                        changed=json.loads(json.dumps(needs));changed[job]['result']=bad
                        self.assertFalse(validate_results(changed))
            missing=dict(needs);missing.pop(JOBS[0]);self.assertFalse(validate_results(missing))
        inconsistent={'changes':{'result':'success','outputs':{'native':'false','apple':'true'}}}
        inconsistent.update({job:{'result':'success' if job in APPLE_JOBS else 'skipped'} for job in JOBS})
        self.assertFalse(validate_results(inconsistent))
        no_apple={'changes':{'result':'success','outputs':{'native':'true'}}}
        no_apple.update({job:{'result':'success'} for job in JOBS})
        self.assertFalse(validate_results(no_apple))
        self.assertFalse(validate_results({'changes':{'result':'success','outputs':{}}}))

    def test_actual_workflow_routes_every_compiler_and_aggregate(self):
        workflow=(ROOT/'.github/workflows/validate_wrapper.yml').read_text()
        for job in JOBS:
            body=workflow_job(workflow,job)
            self.assertIn('needs: changes',body)
            output = 'apple' if job in APPLE_JOBS else 'native'
            self.assertIn(f"if: needs.changes.outputs.{output} == 'true'",body)
        aggregate=workflow_job(workflow,'wrapper-validation')
        self.assertIn('if: always()',aggregate)
        self.assertIn('tools/ci_scope.py --check-results',aggregate)
        for job in ('changes',*JOBS): self.assertIn(job,aggregate)
        changes=workflow_job(workflow,'changes')
        self.assertIn('fetch-depth: 0',changes)
        self.assertIn('github.event.pull_request.base.sha || github.event.before',changes)
        self.assertIn('tools/ci_scope.py',changes)
        self.assertIn('upstreams: ${{ steps.scope.outputs.upstreams }}',changes)
        self.assertIn('pinned: ${{ steps.scope.outputs.pinned }}',changes)
        self.assertIn('apple: ${{ steps.scope.outputs.apple }}',changes)
        self.assertIn('EVENT_NAME: ${{ github.event_name }}',changes)
        for filename in ('validate_wrapper.yml','validate_release_provenance.yml'):
            content=(ROOT/'.github/workflows'/filename).read_text()
            triggers=content.split('permissions:')[0]
            self.assertNotIn('paths:',triggers)
            self.assertNotIn('github.event.pull_request.draft',content)
            self.assertIn("cancel-in-progress: ${{ github.event_name == 'pull_request' }}",content)
            self.assertIn('github.event.pull_request.number || github.run_id',content)

    def test_linux_wrapper_contract_leak_checks_speculative_sessions(self):
        workflow = (ROOT / '.github/workflows/validate_wrapper.yml').read_text()
        wrapper = workflow_job(workflow, 'wrapper-contract')
        step = re.search(
            r'^      - name: Leak-check speculative sessions\n((?:        .*\n)+)',
            wrapper, re.MULTILINE,
        )
        self.assertIsNotNone(step)
        body = step[1]
        for flag in ('C_FLAGS', 'CXX_FLAGS', 'SHARED_LINKER_FLAGS', 'EXE_LINKER_FLAGS'):
            self.assertIn(f'-DCMAKE_{flag}="-fsanitize=address,leak', body)
        self.assertIn('ASAN_OPTIONS: detect_leaks=1', body)
        self.assertIn('LSAN_OPTIONS: exitcode=23', body)
        execution = body.index('ctest --test-dir build/speculative-asan -R')
        self.assertIn('\n          set -o pipefail\n', body[:execution])
        guard_start = body.index('for expected in')
        guard = body[guard_start:]
        for test in (
            'llamadart_speculative_api_test',
            'llamadart_speculative_draft_bias',
            'llamadart_speculative_draft_bias_short_vocab',
            'llamadart_speculative_eagle3_draft_bias',
            'llamadart_speculative_dflash_draft_bias',
            'llamadart_speculative_dspark_draft_bias',
            'llamadart_speculative_dflash2_draft_bias',
            'llamadart_speculative_lilicorr_draft_bias',
            'llamadart_speculative_mtp_draft_bias',
            'llamadart_speculative_shared_mtp_draft_bias',
            'llamadart_exit_teardown_model-speculative-draft-bias',
        ):
            with self.subTest(test=test):
                self.assertRegex(guard, rf'(?m)^ +{test}(?: \\|; do)$')
        self.assertLess(execution, guard_start)
        self.assertIn('--no-tests=error | tee "$report"', body[execution:guard_start])
        self.assertIn('grep -Eq', guard)
        self.assertIn(' +Passed " "$report"', guard)

    def test_the_pin_is_exactly_one_upstream_row(self):
        self.assertEqual(upstream_rows('{"v1.1.0": "a"}', 'a'), (['v1.1.0'], 'v1.1.0'))
        for table in ('{}', '[]', '{"v1.1.0": "b"}',
                      '{"v1.1.0": "a", "v1.1.0-copy": "a"}',
                      '{"v1.1.0": "b", "v1.1.0": "a"}'):
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, 'exactly one'):
                upstream_rows(table, 'a')

    def test_a_non_pinned_row_is_rejected_even_with_the_pin_present(self):
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            upstream_rows('{"v1.0.0": "b", "v1.1.0": "a"}', 'a')

    def test_actual_workflow_qualifies_only_the_pinned_upstream(self):
        workflow = (ROOT / '.github/workflows/validate_wrapper.yml').read_text()
        table = re.search(r"^  LLAMADART_UPSTREAMS: >-\n((?:    .*\n)+)", workflow, re.MULTILINE)[1]
        upstream_rows(table, pinned_llama_cpp())

    def test_every_native_lane_builds_the_pinned_upstream_once(self):
        workflow=(ROOT/'.github/workflows/validate_wrapper.yml').read_text()
        self.assertNotIn("'pinned'",workflow)
        self.assertEqual(workflow.count('QUALIFICATION_SHA:'),len(JOBS))
        for job in JOBS:
            with self.subTest(job=job):
                body=workflow_job(workflow,job)
                self.assertIn('upstream: ${{ fromJSON(needs.changes.outputs.upstreams) }}',body)
                self.assertIn('if: matrix.upstream != needs.changes.outputs.pinned\n',body)
                self.assertIn('LLAMADART_QUALIFICATION_SHA: ${{ fromJSON(env.LLAMADART_UPSTREAMS)[matrix.upstream] }}',body)
                self.assertIn('checkout --detach "$LLAMADART_QUALIFICATION_SHA"',body)
                self.assertIn('rev-parse HEAD)" = "$LLAMADART_QUALIFICATION_SHA"',body)


if __name__ == '__main__': unittest.main()
