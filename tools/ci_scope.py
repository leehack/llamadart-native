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


def native_required(paths):
    return not paths or any(
        path not in TOOLING and not (
            path in {'README.md', 'CONTRIBUTING.md', 'LICENSE'}
            or (path.startswith('docs/') and path.endswith('.md'))
        ) for path in paths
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
    selected = scope.get('outputs', {}).get('native')
    if selected not in ('true', 'false'):
        return False
    expected = 'success' if selected == 'true' else 'skipped'
    jobs = {'android-arm64-isa', 'android-vulkan-shaders', 'kleidiai-dispatch-emulated',
            'windows-arm64-kleidiai', 'windows-arm64-vulkan', 'windows-x64-runtime-closure',
            'linux-artifact-contract', 'openvino-sidecar-contract',
            'wrapper-contract', 'msvc-mtmd-link-contract', 'macos-exit-teardown'}
    return set(needs) == jobs | {'changes'} and all(
        needs[job].get('result') == expected for job in jobs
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
    print(json.dumps({'native': value, 'upstreams': upstreams, 'pinned': pinned, 'paths': paths}))
    with Path(os.environ['GITHUB_OUTPUT']).open('a') as out:
        out.write(f'native={value}\nupstreams={json.dumps(upstreams)}\npinned={pinned}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
