#!/usr/bin/env python3
"""Conservative PR/main native selection; release qualification is unchanged."""
import argparse
import json
import os
from pathlib import Path
import subprocess

# Only paths with no compiled-runtime dependency may avoid native jobs.
TOOLING = frozenset({
    'scripts/auto_release_dispatch.py', 'scripts/release_contract.py',
    'scripts/release_publication.py', 'scripts/release_version_policy.py',
    'scripts/verify_historical_release_metadata.py',
    'scripts/verify_release_provenance.py', 'scripts/generate_assets_manifest.sh',
    'tests/test_assets_manifest.py', 'tests/test_auto_release_dispatch.py',
    'tests/test_historical_release_metadata.py', 'tests/test_release_contract.py',
    'tests/test_release_publication.py', 'tests/test_release_version_policy.py',
    'tests/test_release_workflow_inputs.py', 'tests/test_native_release_dedup.py',
    'tests/fixtures/historical_release_metadata.json',
})

# Native inputs that only Android, Linux or Windows lanes build, package or
# run. Compiled sources, tools/build.py and its imports, and any path not
# listed here select the macOS lane.
NON_APPLE = frozenset({
    '.github/workflows/android_hexagon_candidate.yml',
    '.github/workflows/validate_linux_release_rows.yml',
    '.github/workflows/windows_consumer_qualification.yml',
    'tools/android_ndk_install_diagnostics.py', 'tools/apt_retry.sh',
    'tools/build_android_hexagon_candidate.sh', 'tools/check_glibc_floor.py',
    'tools/check_linux_arm64_cpu_variants.sh', 'tools/ci_ubuntu_apt.py',
    'tools/docker_build_linux.sh', 'tools/install_cuda_redist.py',
    'tools/linux_cpu_variant_smoke.c', 'tools/linux_dlopen_smoke.c',
    'tools/package_linux_artifact.py', 'tools/package_openvino_sidecar.py',
    'tools/package_windows_runtime.py', 'tools/prioritize_ubuntu_archive.py',
    'tools/smoke_linux_bundle.py', 'tools/split_windows_cuda_sidecar.py',
    'tools/validate_android_artifacts.py', 'tools/validate_android_cpu_isa.py',
    'tools/validate_linux_arm64_cpu_isa.py', 'tools/validate_linux_artifact.py',
    'tools/validate_openvino_sidecar.py', 'tools/validate_windows_bundle.py',
    'tools/windows_load_smoke.c',
    'tests/package_linux_artifact_test.py', 'tests/validate_linux_artifact_test.py',
    'tests/test_android_cpu_isa.py', 'tests/test_android_hexagon.py',
    'tests/test_android_ndk_install_diagnostics.py',
    'tests/test_android_opencl_options.py', 'tests/test_android_vulkan_artifacts.py',
    'tests/test_check_glibc_floor.py', 'tests/test_ci_ubuntu_apt.py',
    'tests/test_install_cuda_redist.py', 'tests/test_kleidiai_windows.py',
    'tests/test_linux_arm64_cpu_variants.py', 'tests/test_linux_backends.py',
    'tests/test_linux_release_rows.py', 'tests/test_linux_static_destructors.py',
    'tests/test_openvino_env_contract.py', 'tests/test_openvino_identity_fields.py',
    'tests/test_openvino_plugins_xml.py', 'tests/test_openvino_sdk.py',
    'tests/test_package_openvino_sidecar.py',
    'tests/test_prioritize_ubuntu_archive.py', 'tests/test_smoke_linux_bundle.py',
    'tests/test_split_windows_cuda_sidecar.py',
    'tests/test_validate_android_artifacts.py',
    'tests/test_validate_openvino_sidecar.py',
    'tests/test_windows_consumer_qualification.py', 'tests/test_windows_runtime.py',
    'tests/test_windows_vulkan_sdk.py',
})
NON_APPLE_PREFIXES = (
    '.github/actions/openvino-sidecar-', 'tools/docker/',
    'tools/qualification/windows_consumer/',
)


def _documentation(path):
    return path in {'README.md', 'CONTRIBUTING.md', 'LICENSE'} or (
        path.startswith('docs/') and path.endswith('.md'))


def native_required(paths):
    return not paths or any(
        path not in TOOLING and not _documentation(path) for path in paths
    )


def apple_native_required(paths, event):
    """Select the macOS lane; outside pull requests it follows native selection."""
    if event != 'pull_request':
        return native_required(paths)
    return not paths or any(
        path not in TOOLING and not _documentation(path)
        and path not in NON_APPLE and not path.startswith(NON_APPLE_PREFIXES)
        for path in paths
    )


def apple_xcframework_required(paths):
    return not paths or not {
        'tests/test_apple_xcframework.py',
        'tools/apple_bundle_metadata.py',
        'tools/package_apple_xcframework.py',
        'tools/validate_apple_xcframework.py',
        'tools/apple/PrivacyInfo.xcprivacy',
        '.github/workflows/validate_release_provenance.yml',
        'tools/ci_scope.py',
    }.isdisjoint(paths)


def changed_paths(base, head='HEAD'):
    # --no-renames reports both old deletion and new addition, including moves
    # from native inputs into docs/tooling. NUL records preserve arbitrary names.
    if not base or set(base) == {'0'}:
        return []
    output = subprocess.check_output([
        'git', 'diff', '--no-renames', '--name-only', '-z', base, head, '--'
    ])
    return output.decode('utf-8', errors='surrogateescape').rstrip('\0').split('\0') if output else []


def pinned_llama_cpp(head='HEAD'):
    return subprocess.check_output(
        ['git', 'rev-parse', f'{head}:third_party/llama.cpp'], text=True).strip()


def upstream_rows(upstreams, pinned_commit):
    """Return the sole qualification row, which must match the submodule pin."""
    # Keep duplicate JSON keys visible to the row-count check.
    rows = json.loads(upstreams, object_pairs_hook=tuple)
    if not isinstance(rows, tuple) or len(rows) != 1 or rows[0][1] != pinned_commit:
        raise ValueError(
            f'LLAMADART_UPSTREAMS must have exactly one row matching the '
            f'third_party/llama.cpp pin {pinned_commit}: {upstreams}')
    name, _ = rows[0]
    return [name], name


def validate_results(needs):
    scope = needs.get('changes', {})
    if scope.get('result') != 'success':
        return False
    outputs = scope.get('outputs', {})
    native, apple = outputs.get('native'), outputs.get('apple')
    if (native, apple) not in {('true', 'true'), ('true', 'false'), ('false', 'false')}:
        return False
    jobs = {'android-arm64-isa', 'android-vulkan-shaders', 'kleidiai-dispatch-emulated',
            'windows-arm64-kleidiai', 'windows-arm64-vulkan', 'windows-x64-runtime-closure',
            'linux-artifact-contract', 'openvino-sidecar-contract',
            'wrapper-contract', 'msvc-mtmd-link-contract', 'macos-exit-teardown'}
    apple_jobs = {'macos-exit-teardown'}
    return set(needs) == jobs | {'changes'} and all(
        needs[job].get('result') == (
            'success' if (apple if job in apple_jobs else native) == 'true' else 'skipped')
        for job in jobs
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-results', action='store_true')
    parser.add_argument('--apple-xcframework', action='store_true')
    args = parser.parse_args()
    if args.check_results:
        return 0 if validate_results(json.loads(os.environ['NEEDS_JSON'])) else 1
    # An unavailable diff fails the classifier, never silently skips work.
    paths = changed_paths(os.environ.get('BASE_SHA', ''))
    if args.apple_xcframework:
        value = str(apple_xcframework_required(paths)).lower()
        with Path(os.environ['GITHUB_OUTPUT']).open('a') as out:
            out.write(f'apple_xcframework={value}\n')
        return 0
    upstreams, pinned = upstream_rows(os.environ['LLAMADART_UPSTREAMS'], pinned_llama_cpp())
    value = str(native_required(paths)).lower()
    apple = str(apple_native_required(paths, os.environ.get('EVENT_NAME', ''))).lower()
    print(json.dumps({'native': value, 'apple': apple, 'upstreams': upstreams,
                      'pinned': pinned, 'paths': paths}))
    with Path(os.environ['GITHUB_OUTPUT']).open('a') as out:
        out.write(f'native={value}\napple={apple}\nupstreams={json.dumps(upstreams)}\npinned={pinned}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
