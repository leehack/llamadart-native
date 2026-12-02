#!/usr/bin/env python3
"""Verify native release source provenance contracts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import textwrap


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/native_release.yml"
WRAPPER_WORKFLOW = ROOT / ".github/workflows/validate_wrapper.yml"
AUTO_WORKFLOW = ROOT / ".github/workflows/auto_native_release.yml"
CHECKOUT_ACTION = ROOT / ".github/actions/checkout-llama-ref/action.yml"
MANIFEST_SCRIPT = ROOT / "scripts/generate_assets_manifest.sh"
VALIDATION_WORKFLOW = ROOT / ".github/workflows/validate_release_provenance.yml"
POLICY_DOC = ROOT / "docs/release_version_policy.md"
README = ROOT / "README.md"
CONTRIBUTING = ROOT / "CONTRIBUTING.md"
PUBLICATION_SCRIPT = ROOT / "scripts/release_publication.py"
CONTRACT_SCRIPT = ROOT / "scripts/release_contract.py"
DISPATCH_SCRIPT = ROOT / "scripts/auto_release_dispatch.py"
SMOKE_SCRIPT = ROOT / "tools/smoke_linux_bundle.py"

RUNTIME_BUNDLES = {
    "android-arm64": ("android", "arm64"),
    "android-x64": ("android", "x64"),
    "ios-arm64": ("ios", "arm64"),
    "ios-arm64-sim": ("ios", "arm64-sim"),
    "ios-x86_64-sim": ("ios", "x86_64-sim"),
    "linux-arm64": ("linux", "arm64"),
    "linux-x64": ("linux", "x64"),
    "macos-arm64": ("macos", "arm64"),
    "macos-x86_64": ("macos", "x86_64"),
    "windows-arm64": ("windows", "arm64"),
    "windows-x64": ("windows", "x64"),
}
BACKEND_SIDECARS = {
    "windows-x64-cuda12": ("windows", "x64", "cuda", "backend-cuda12"),
    "linux-x64-openvino": ("linux", "x64", "openvino", "backend-openvino"),
    "android-arm64-hexagon": ("android", "arm64", "hexagon", "backend-hexagon"),
}


def release_assets(tag: str) -> dict[str, tuple[str, str, str, str]]:
    assets = {
        f"llamadart-native-{bundle}-{tag}.tar.gz": (*meta, "core", "core")
        for bundle, meta in RUNTIME_BUNDLES.items()
    }
    assets.update(
        {
            f"llamadart-native-{sidecar}-{tag}.tar.gz": meta
            for sidecar, meta in BACKEND_SIDECARS.items()
        }
    )
    assets.update(
        {
            f"llamadart-native-apple-xcframework-{tag}.zip": (
                "apple",
                "universal",
                "core",
                "spm-xcframework",
            ),
            f"llamadart-native-headers-{tag}.tar.gz": (
                "all",
                "universal",
                "core",
                "headers",
            ),
        }
    )
    return assets


def require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def workflow_job(workflow: str, name: str) -> str:
    match = re.search(
        rf"^  {re.escape(name)}:\n(?P<body>.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)",
        workflow,
        flags=re.MULTILINE | re.DOTALL,
    )
    return match.group(0) if match else ""


def workflow_run_blocks(workflow: str) -> tuple[str, ...]:
    """Returns inline and block scalar shell sources from a workflow."""
    lines = workflow.splitlines()
    blocks: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        match = re.match(r"^(?P<indent>\s*)(?:-\s+)?run:\s*(?P<body>.*)$", line)
        if match is None:
            index += 1
            continue
        body = match.group("body")
        if body not in {"|", "|-", "|+", ">", ">-", ">+"}:
            blocks.append(body)
            index += 1
            continue
        base_indent = len(match.group("indent"))
        index += 1
        block_lines: list[str] = []
        while index < len(lines):
            candidate = lines[index]
            if candidate.strip() and len(candidate) - len(candidate.lstrip()) <= base_indent:
                break
            block_lines.append(candidate)
            index += 1
        # YAML removes the block scalar's common indentation before the shell
        # sees it. Mirror that behavior so executable workflow tests also cover
        # heredocs and other indentation-sensitive shell syntax faithfully.
        blocks.append(textwrap.dedent("\n".join(block_lines)))
    return tuple(blocks)


def direct_dispatch_input_expressions(workflow: str) -> tuple[str, ...]:
    """Finds workflow-dispatch expressions embedded directly in shell source."""
    expression_pattern = re.compile(r"\$\{\{.*?\}\}", flags=re.DOTALL)
    bracket_key_pattern = re.compile(
        r"\[\s*(?P<quote>['\"])(?P<key>[A-Za-z0-9_-]+)(?P=quote)\s*\]"
    )
    # Be deliberately conservative: any expression-level `inputs` context in
    # shell source must be moved to step env. This also closes dynamic context
    # paths that cannot be reduced reliably without a full expression parser.
    dispatch_input_pattern = re.compile(
        r"(?<![A-Za-z0-9_])inputs(?![A-Za-z0-9_])"
    )
    matches: list[str] = []
    for block in workflow_run_blocks(workflow):
        for match in expression_pattern.finditer(block):
            normalized = bracket_key_pattern.sub(r".\g<key>", match.group(0))
            normalized = re.sub(r"\s+", "", normalized)
            if dispatch_input_pattern.search(normalized):
                matches.append(match.group(0))
    return tuple(matches)


def verify_workflow_contract(errors: list[str]) -> None:
    errors.extend(metal_floor_contract_errors(
        WORKFLOW.read_text(), (ROOT / ".github/workflows/metal_os_floor.yml").read_text()))
    workflow = WORKFLOW.read_text()
    errors.extend(hexagon_release_contract_errors(workflow))
    wrapper_workflow = WRAPPER_WORKFLOW.read_text()
    auto_workflow = AUTO_WORKFLOW.read_text()
    validation_workflow = VALIDATION_WORKFLOW.read_text()
    publication_script = PUBLICATION_SCRIPT.read_text()
    contract_script = CONTRACT_SCRIPT.read_text()
    dispatch_script = DISPATCH_SCRIPT.read_text()
    smoke_script = SMOKE_SCRIPT.read_text()
    action = CHECKOUT_ACTION.read_text()

    require(
        not direct_dispatch_input_expressions(workflow),
        "workflow_dispatch inputs must enter shell only through step env variables",
        errors,
    )
    require(
        all(
            contract in workflow
            for contract in (
                'INPUT_LLAMA_CPP_TAG: ${{ github.event.inputs.llama_cpp_tag }}',
                'INPUT_LLAMA_CPP_COMMIT: ${{ github.event.inputs.llama_cpp_commit }}',
                'INPUT_NATIVE_RELEASE_TAG: ${{ github.event.inputs.native_release_tag }}',
                'INPUT_SMOKE_POLICY: ${{ github.event.inputs.smoke_policy }}',
                'INPUT_CORRELATION_ID: ${{ github.event.inputs.correlation_id }}',
                'INPUT_PUBLISH_RELEASE: ${{ github.event.inputs.publish_release }}',
                'TAG="$INPUT_LLAMA_CPP_TAG"',
                'EXPECTED_COMMIT="$INPUT_LLAMA_CPP_COMMIT"',
                'RELEASE_TAG="$INPUT_NATIVE_RELEASE_TAG"',
                '--smoke-policy "$INPUT_SMOKE_POLICY"',
                '--correlation-id "$INPUT_CORRELATION_ID"',
                '--publish-release "$INPUT_PUBLISH_RELEASE"',
                '[ "$INPUT_PUBLISH_RELEASE" = "true" ]',
            )
        ),
        "every dispatch input must use the documented quoted step-env transport",
        errors,
    )

    workflow_bundles = set(
        re.findall(r'^\s+bundle="([^"]+)"', workflow, flags=re.MULTILINE)
    )
    for template, expanded in {
        "windows-${BASH_REMATCH[1]}": ("windows-x64", "windows-arm64"),
        "linux-${BASH_REMATCH[1]}": ("linux-x64", "linux-arm64"),
    }.items():
        if template in workflow_bundles:
            workflow_bundles.remove(template)
            workflow_bundles.update(expanded)
    require(
        workflow_bundles == set(RUNTIME_BUNDLES),
        "manifest fixture must cover every runtime bundle emitted by the release workflow",
        errors,
    )
    require(
        "python3 tools/split_windows_cuda_sidecar.py \\\n"
        "            bundles/windows-x64 \\\n"
        "            bundles/windows-x64-cuda12" in workflow,
        "release packaging must move CUDA out of windows-x64 into the windows-x64-cuda12 sidecar",
        errors,
    )

    expected_commit_input = (
        "expected_commit: ${{ needs.resolve-tag.outputs.llama_cpp_commit }}"
    )
    require(
        "llama_cpp_commit: ${{ steps.llama-checkout.outputs.commit }}" in workflow,
        "resolve-tag must expose the exact llama.cpp commit",
        errors,
    )
    require(
        "expected_commit: ${{ steps.contract.outputs.llama_cpp_commit }}" in workflow,
        "initial checkout must enforce the normalized exact commit from the dispatch contract",
        errors,
    )
    require(
        workflow.count(expected_commit_input) == 10,
        "all nine build/package checkouts and the submodule update must assert the resolved commit",
        errors,
    )
    require(
        "llama_cpp_commit:" in workflow
        and "correlation_id:" in workflow
        and "smoke_policy:" in workflow
        and "scripts/release_contract.py validate-dispatch" in workflow
        and "latest" not in workflow[: workflow.find("permissions:")]
        and "submodule" not in workflow[: workflow.find("permissions:")],
        "release dispatch must require exact ref/commit, native tag, smoke policy, and correlation",
        errors,
    )
    require(
        "LLAMADART_LLAMA_CPP_COMMIT: ${{ needs.resolve-tag.outputs.llama_cpp_commit }}"
        in workflow
        and "LLAMADART_NATIVE_COMMIT: ${{ needs.resolve-tag.outputs.native_commit }}"
        in workflow,
        "manifest generation must record resolved upstream and release provenance commits",
        errors,
    )
    errors.extend(release_source_contract_errors(workflow))
    package_job = workflow_job(workflow, "package-and-release")
    publish_job = workflow_job(workflow, "publish-release")
    update_job = workflow_job(workflow, "update-llama-submodule")
    resolve_job = workflow_job(workflow, "resolve-tag")
    provenance = resolve_job.find("- name: Create release provenance commit")
    manifest = package_job.find("- name: Generate manifest + checksums")
    bundle = package_job.find("- name: Bundle immutable publication inputs")
    upload = package_job.find("- name: Upload verified publication transaction")
    require(
        -1 not in (provenance, manifest, bundle, upload)
        and manifest < bundle < upload,
        "release provenance must be committed, manifested, and bundled before "
        "publication input upload",
        errors,
    )
    require(
        'tree_commit="$(git ls-tree HEAD third_party/llama.cpp | awk \'{print $3}\')"'
        in resolve_job
        and "release-provenance.bundle" in package_job
        and 'tree_commit="$(git ls-tree "$EXPECTED_NATIVE_COMMIT" third_party/llama.cpp'
        in publish_job,
        "the publication transaction must carry and revalidate the provenance commit tree",
        errors,
    )

    read_only_jobs = (
        "resolve-tag",
        "build-android",
        "build-android-hexagon",
        "hexagon-sidecar-pair",
        "build-apple",
        "build-linux",
        "build-linux-hip",
        "build-linux-openvino",
        "openvino-sidecar-pair",
        "build-windows",
        "smoke-release-contract",
        "package-and-release",
        "emit-release-result",
    )
    require(
        re.search(r"^permissions:\n  contents: read$", workflow, re.MULTILINE)
        is not None
        and workflow.count("contents: write") == 2,
        "workflow default must be contents:read with exactly two narrow write jobs",
        errors,
    )
    for job_name in read_only_jobs:
        job = workflow_job(workflow, job_name)
        require(bool(job), f"release workflow must define {job_name}", errors)
        require(
            "permissions:" not in job
            and job.count("uses: actions/checkout@v7")
            == job.count("persist-credentials: false"),
            f"{job_name} must inherit read-only permissions and must not persist "
            "checkout credentials",
            errors,
        )
    require(
        "contents: write" in publish_job
        and "persist-credentials: true" in publish_job
        and "scripts/release_publication.py" in publish_job,
        "only the final publication job may retain credentials needed to create the release",
        errors,
    )
    require(
        "contents: write" in update_job
        and "persist-credentials: true" in update_job
        and "needs: [resolve-tag, publish-release]" in update_job,
        "stable submodule update must remain a separate, post-publication narrow write job",
        errors,
    )
    require(
        "git push" not in package_job
        and "gh release" not in package_job
        and "contents: write" not in package_job,
        "candidate packaging must not contain publication or repository writes",
        errors,
    )

    require(
        "expected_commit:" in action
        and 'if [ -n "$EXPECTED_COMMIT" ] && [ "$ACTUAL_COMMIT" != "$EXPECTED_COMMIT" ]'
        in action
        and 'echo "commit=$ACTUAL_COMMIT" >> "$GITHUB_OUTPUT"' in action,
        "checkout action must expose and enforce exact commit provenance",
        errors,
    )
    linux_validation = package_job.find(
        "for archive in release_assets/llamadart-native-linux-*.tar.gz"
    )
    linux_archive_glob = package_job.find('archives=("$dir"/*.tar.gz)')
    linux_archive_nullglob = package_job.rfind(
        "shopt -s nullglob", 0, linux_archive_glob
    )
    linux_artifact_job = workflow_job(wrapper_workflow, "linux-artifact-contract")
    require(
        "python3 tools/package_linux_artifact.py" in workflow
        and workflow.count("python3 tools/validate_linux_artifact.py") == 2
        and 'tar -xzf "${archives[0]}" -C "$out_dir"' in workflow
        and -1 < linux_validation < manifest,
        "Linux release packaging must preserve and validate SONAME symlinks before manifest generation",
        errors,
    )
    require(
        -1
        < package_job.find("python3 tools/package_apple_xcframework.py")
        < package_job.find(
            "python3 tools/validate_apple_xcframework.py --audit-imports"
        )
        < manifest,
        "Apple XCFramework privacy manifests must be validated against slice imports before manifest generation",
        errors,
    )
    require(
        -1 < linux_archive_nullglob < linux_archive_glob,
        "Linux release archive discovery must use nullglob so an empty directory reports zero archives",
        errors,
    )
    require(
        bool(linux_artifact_job)
        and "arch: [x64, arm64]" in linux_artifact_job
        and "--backend cpu" in linux_artifact_job
        and "qemu-aarch64" in linux_artifact_job
        and "tools/linux_dlopen_smoke.c" in linux_artifact_job
        and "persist-credentials: false" in linux_artifact_job,
        "PR validation must inspect and clean-dlopen Linux x64 and arm64 archives",
        errors,
    )
    require(
        "remote set-url" not in action
        and "credential.helper" not in action
        and "git config" not in action,
        "external-source checkout must not persist its read credential in git configuration",
        errors,
    )
    require(
        "scripts/release_version_policy.py" in workflow
        and "--existing-tags-file" in workflow
        and "--allow-existing-candidate" in workflow
        and "github_prerelease: ${{ steps.contract.outputs.github_prerelease }}" in workflow
        and '--prerelease "${{ needs.resolve-tag.outputs.github_prerelease }}"'
        in publish_job,
        "native release workflow must enforce version history while permitting "
        "exact retry reconciliation",
        errors,
    )
    require(
        "softprops/action-gh-release" not in workflow
        and "--clobber" not in workflow
        and "release-publication-${{ github.run_id }}" in package_job
        and "release-publication-${{ github.run_id }}" in publish_job
        and "publication_artifact_digest" in workflow
        and "${{ github.run_id }}" in publish_job,
        "publication must use the same immutable workflow transaction without "
        "mutable asset replacement",
        errors,
    )
    require(
        '"--draft"' in publication_script
        and '"--draft=false"' in publication_script
        and '"--clobber"' not in publication_script
        and '"--force"' not in publication_script
        and '"-a"' in publication_script
        and "llamadart-native publication transaction:" in publication_script
        and "tag {desired.tag!r} transaction mismatch" in publication_script
        and "native commit must be a full 40-hex SHA" in publication_script
        and "capture_output=True" in publication_script
        and "immutable asset mismatch" in publication_script
        and "release body/correlation mismatch" in publication_script,
        "publication driver must bind its annotated tag, remain draft-first and "
        "immutable, and fail closed on transaction, correlation, or digest mismatch",
        errors,
    )
    require(
        "needs: [resolve-tag, build-android, build-apple, metal-os-floor, build-linux, "
        "build-linux-hip, build-windows, smoke-release-contract, openvino-sidecar-pair, hexagon-sidecar-pair]"
        in package_job
        and "needs: [resolve-tag, smoke-release-contract, package-and-release]" in publish_job
        and "needs.package-and-release.result == 'success'" in publish_job,
        "publication must remain downstream of the complete build and packaging matrix",
        errors,
    )
    smoke_job = workflow_job(workflow, "smoke-release-contract")
    result_job = workflow_job(workflow, "emit-release-result")
    require(
        "native_linux_x64_vulkan" in smoke_job
        and "tools/smoke_linux_bundle.py" in smoke_job
        and "tar -xzf candidate-linux-x64/runtime.tar.gz" in smoke_job
        and "candidate-linux-x64/extracted" in smoke_job
        and "llama_dart_tts_api_version" in smoke_script
        and "conclusion=passed" in smoke_job,
        "required publication smoke must extract and load the packaged Linux wrapper "
        "and report its conclusion",
        errors,
    )
    require(
        "native-release-result-${{ github.run_id }}" in result_job
        and "scripts/release_contract.py release-result" in result_job
        and "GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}" in result_job
        and "pathlib.Path(sys.argv[1]).read_text" in result_job
        and "release-metadata.json >> \"$GITHUB_OUTPUT\"" in result_job
        and 'echo "url=$(python3 -c' not in result_job
        and "publication_artifact_digest" in result_job
        and "bundle_coverage" in contract_script
        and '"native_release_tag"' in contract_script
        and '"tag"' in contract_script,
        "release workflow must return exact correlated metadata, digests, bundle coverage, and aliases",
        errors,
    )
    require(
        "verify_historical_release_metadata.py --live" in validation_workflow
        and "persist-credentials: false" in validation_workflow
        and "python3 -m unittest discover" in validation_workflow,
        "validation CI must test historical live metadata, all policy tests, and "
        "non-persisted checkout credentials",
        errors,
    )
    resolve_tag = workflow.find("- name: Validate exact approved dispatch")
    resolve_commit = workflow.find("- name: Resolve exact llama.cpp commit")
    require(
        -1 not in (resolve_tag, resolve_commit)
        and "set -euo pipefail" in workflow[resolve_tag:resolve_commit],
        "release history collection must fail closed if any pipeline command fails",
        errors,
    )
    require(
        "scripts/release_version_policy.py" in auto_workflow
        and "--require-stable-upstream" in auto_workflow
        and "repos/ggml-org/llama.cpp/releases/latest" in auto_workflow,
        "automatic discovery must fail closed on anything except the upstream stable channel",
        errors,
    )
    require(
        auto_workflow.count("uses: actions/checkout@v7") > 0
        and auto_workflow.count("uses: actions/checkout@v7")
        == auto_workflow.count("persist-credentials: false"),
        "read-only candidate detection must not persist checkout credentials",
        errors,
    )
    require(
        "gh release" not in auto_workflow
        and "git push" not in auto_workflow
        and "git commit" not in auto_workflow
        and "submodule update" not in auto_workflow
        and "contents: write" not in auto_workflow
        and re.search(r"^permissions:\n  contents: read$", auto_workflow, re.MULTILINE)
        is not None
        and auto_workflow.count("actions: write") == 1
        and "may only dispatch native_release.yml for an exact unbuilt" in auto_workflow,
        "scheduled automation may only dispatch the native release workflow; it must "
        "never publish assets or mutate this repository",
        errors,
    )
    require(
        auto_workflow.count("gh workflow run") == 1
        and "gh workflow run native_release.yml" in auto_workflow
        and '--repo "$GITHUB_REPOSITORY"' in auto_workflow
        and '--ref "$GITHUB_REF_NAME"' in auto_workflow
        and "--json < native-dispatch-inputs.json" in auto_workflow
        and "steps.detect.outputs.decision == 'dispatch'" in auto_workflow
        and "steps.detect.outputs.decision == 'fail'" in auto_workflow
        and auto_workflow.count("actions/workflows/native_release.yml/runs") == 2
        and auto_workflow.count("gh api --paginate --slurp") == 2
        and auto_workflow.count("| jq -r") == 2
        and "--slurp --jq" not in auto_workflow
        and 'select(.status != "completed")' in auto_workflow
        and "--in-flight-native-runs" in auto_workflow,
        "automatic dispatch must be a single plan-driven call that fails closed and is "
        "suppressed when either planning or final revalidation observes another native "
        "release run",
        errors,
    )
    require(
        "scripts/auto_release_dispatch.py plan" in auto_workflow
        and "build_discovery_report(" in dispatch_script
        and "validate_dispatch(" in dispatch_script
        and 'SMOKE_POLICY = "required"' in dispatch_script
        and "PUBLISH_RELEASE = True" in dispatch_script
        and "def deterministic_correlation_id(" in dispatch_script
        and '"llama_cpp_commit": contract["llama_cpp_commit"]' in dispatch_script
        and '"publish_release": PUBLISH_RELEASE' in dispatch_script
        and 'contract["upstream_channel"] != "stable"' in dispatch_script
        and 'contract["release_kind"] != "upstream"' in dispatch_script,
        "the dispatch planner must reuse the exact publication contract and restrict "
        "automation to upstream-aligned stable releases with required smoke",
        errors,
    )
    require(
        "def workflow_dispatch_inputs(" in dispatch_script
        and 'rendered[key] = "true" if value else "false"' in dispatch_script
        and "dispatch input transport must be an exact string map" in auto_workflow
        and "dispatch input transport does not match uploaded evidence" in auto_workflow
        and 'dispatch.get("workflow") != "native_release.yml"' in auto_workflow
        and 'inputs["publish_release"] != "true"' in auto_workflow
        and 'inputs["smoke_policy"] != "required"' in auto_workflow,
        "the typed plan must preserve boolean publication intent while gh workflow run "
        "receives its required string-valued JSON input map",
        errors,
    )
    require(
        "native-discovery-report-${{ github.run_id }}" in auto_workflow
        and 'status="candidate"' in auto_workflow
        and 'status="noop"' in auto_workflow
        and 'status="incompatible"' in auto_workflow
        and 'commits/${upstream_ref}' in auto_workflow,
        "scheduled discovery must emit exact candidate/noop/incompatible machine-readable evidence",
        errors,
    )
    report_step = auto_workflow.find("- name: Report exact discovery")
    upload_step = auto_workflow.find("- name: Upload machine-readable discovery report")
    dispatch_step = auto_workflow.find("- name: Dispatch exact native release")
    fail_step = auto_workflow.find("- name: Fail closed for incompatible upstream metadata")
    require(
        -1 not in (report_step, upload_step, dispatch_step, fail_step)
        and report_step < upload_step < dispatch_step < fail_step
        and "Authorized workflow:" in auto_workflow,
        "automatic discovery evidence must be reported and uploaded before dispatch, "
        "without claiming that an authorized but failed dispatch succeeded",
        errors,
    )
    cleanup_step = auto_workflow.find("rm -f --")
    first_upstream_lookup = auto_workflow.find(
        "gh api repos/ggml-org/llama.cpp/releases/latest"
    )
    require(
        -1 < cleanup_step < first_upstream_lookup
        and all(
            name in auto_workflow[cleanup_step:first_upstream_lookup]
            for name in (
                "native-discovery-report.json",
                "native-dispatch-plan.json",
                "native-dispatch-inputs.json",
            )
        ),
        "discovery must remove every stale report and dispatch file before its first API "
        "lookup",
        errors,
    )
    require(
        'commits/${planned_ref}' in auto_workflow
        and auto_workflow.count("releases/tags/${") == 2
        and 'current_commit" != "$planned_commit"' in auto_workflow
        and "Native release ${planned_ref} now exists; dispatch suppressed." in auto_workflow
        and "A native release run is now in flight; dispatch suppressed." in auto_workflow,
        "the final dispatch step must revalidate exact upstream identity, release absence, "
        "and unsettled native runs after evidence upload",
        errors,
    )
    require(
        '[[ "$release_error" == *"(HTTP 404)"* ]]' in auto_workflow
        and '*"Not Found"*' not in auto_workflow,
        "only an explicit GitHub HTTP 404 may classify the native release as absent",
        errors,
    )
    require(
        "--require-stable-upstream 2>&1)" in auto_workflow
        and "2>&1 >/dev/null" not in auto_workflow,
        "incompatible discovery must retain the release-policy diagnostic in its JSON report",
        errors,
    )
    require(
        "schedule:" not in workflow[: workflow.find("permissions:")]
        and "workflow_dispatch:" in workflow[: workflow.find("permissions:")]
        and "publication requires smoke_policy=required" in contract_script,
        "only explicit exact dispatch may reach publication",
        errors,
    )
    require(
        "needs.resolve-tag.outputs.upstream_channel == 'stable'" in workflow
        and "needs.resolve-tag.outputs.release_kind == 'upstream'" in workflow,
        "nightly and wrapper-only releases must not move the repository's stable submodule pin",
        errors,
    )


def hexagon_release_contract_errors(workflow: str) -> list[str]:
    errors: list[str] = []
    candidate = workflow_job(workflow, "build-android-hexagon")
    pair = workflow_job(workflow, "hexagon-sidecar-pair")
    package = workflow_job(workflow, "package-and-release")
    require(
        "if: inputs.publish_release == false" in candidate
        and "uses: ./.github/workflows/android_hexagon_candidate.yml" in candidate
        and "native_commit: ${{ needs.resolve-tag.outputs.native_commit }}" in candidate
        and "llama_cpp_commit: ${{ needs.resolve-tag.outputs.llama_cpp_commit }}" in candidate
        and "if: inputs.publish_release == false" in pair
        and "needs: [resolve-tag, build-android, build-android-hexagon]" in pair
        and "name: native_android_arm64-v8a_vulkan" in pair
        and "name: android-arm64-hexagon-candidate" in pair
        and "--package-hexagon-sidecar" in pair
        and '--hexagon-sidecar-archive "hexagon-sidecar/$archive"' in pair
        and "name: sidecar_android_arm64_hexagon" in pair,
        "Hexagon preparation must pair the same-run candidate and Vulkan core, then validate the packed archive",
        errors,
    )
    require(
        "(!inputs.publish_release && needs.hexagon-sidecar-pair.result == 'success')" in package
        and "(inputs.publish_release && needs.hexagon-sidecar-pair.result == 'skipped')" in package
        and """if [ "$INPUT_PUBLISH_RELEASE" = "false" ]; then""" in package
        and 'for library in libllamadart.so libggml-base.so' in package
        and 'cmp "artifacts/native_android_arm64-v8a_vulkan/$library" "bundles/android-arm64/$library"' in package
        and 'cp "artifacts/sidecar_android_arm64_hexagon/$hexagon_archive" "release_assets/$hexagon_archive"' in package,
        "prepared packaging must require the pair, preserve both paired core libraries and ship its sidecar",
        errors,
    )
    guard = package.find('validate_core_layout(Path("bundles/android-arm64"))')
    require(
        0 <= guard < package.find("for bundle_dir in bundles/*"),
        "Android arm64 core packaging must reject Hexagon and HTP entries before archiving",
        errors,
    )
    return errors


def release_source_contract_errors(workflow: str) -> list[str]:
    errors: list[str] = []
    resolve = workflow_job(workflow, "resolve-tag")
    create = resolve.find("- name: Create release provenance commit")
    upload = resolve.find("- name: Upload exact release source")
    require(
        0 <= create < upload
        and "native_commit: ${{ steps.provenance.outputs.native_commit }}" in resolve
        and "release-source-${{ github.run_id }}" in resolve
        and "release-provenance.bundle" in resolve,
        "resolve-tag must commit and upload the exact source before builds",
        errors,
    )
    for name in ("build-android", "build-apple", "build-linux", "build-linux-hip",
                 "build-linux-openvino", "openvino-sidecar-pair", "hexagon-sidecar-pair",
                 "build-windows", "package-and-release"):
        job = workflow_job(workflow, name)
        source = job.find("uses: ./.github/actions/checkout-native-source")
        start = job.rfind("\n      -", 0, source)
        end = job.find("\n      -", source)
        source_step = job[start:end if end >= 0 else len(job)]
        task = {
            "package-and-release": "- name: Prepare release assets",
            "build-linux-openvino": "uses: ./.github/actions/openvino-sidecar-build",
            "openvino-sidecar-pair": "uses: ./.github/actions/openvino-sidecar-pair",
            "hexagon-sidecar-pair": "--package-hexagon-sidecar",
        }.get(name, "tools/build.py")
        build = job.find(task)
        require(
            0 <= source < build
            and "if:" not in source_step and "continue-on-error:" not in source_step
            and "native_commit: ${{ needs.resolve-tag.outputs.native_commit }}" in job
            and "llama_cpp_commit: ${{ needs.resolve-tag.outputs.llama_cpp_commit }}" in job,
            f"{name} must import the resolved source before compiling or packaging",
            errors,
        )
    package = workflow_job(workflow, "package-and-release")
    require(
        "- name: Create release provenance commit" not in package
        and "LLAMADART_NATIVE_COMMIT: ${{ needs.resolve-tag.outputs.native_commit }}" in package
        and "NATIVE_COMMIT: ${{ needs.resolve-tag.outputs.native_commit }}" in package,
        "packaging must preserve the commit used by builds",
        errors,
    )
    return errors


def verify_documentation_contract(errors: list[str]) -> None:
    documentation = "\n".join(
        (POLICY_DOC.read_text(), README.read_text(), CONTRIBUTING.read_text())
    )
    require(
        "b10545" in documentation
        and "b10356-llamadart.1" in documentation
        and "prerelease=false" in documentation
        and "tag grammar" in documentation,
        "maintainer and consumer docs must preserve tag-driven historical channel semantics",
        errors,
    )
    require(
        "same workflow run" in documentation
        and "draft-first" in documentation
        and "fails closed" in documentation,
        "maintainer docs must explain exact-transaction partial-publication recovery",
        errors,
    )
    require(
        "llama_cpp_patches" in documentation and "patches/llama.cpp" in documentation,
        "maintainer docs must say that a release may carry llama.cpp patches and where "
        "the manifest records them",
        errors,
    )


def fixed_upstream(entry: dict, patches_dir: Path, upstream: Path) -> bool:
    fix = entry.get("upstream_fix")
    if fix is None:
        return False
    relative = entry.get("upstream_fix_path")
    if relative is None:
        patch = (patches_dir / entry["file"]).read_text()
        relative = re.search(r"^\+\+\+ b/(\S+)$", patch, re.MULTILINE).group(1)
    source = upstream / relative
    return source.is_file() and fix in source.read_text()


def metal_floor_contract_errors(workflow: str, floor: str) -> list[str]:
    errors: list[str] = []
    gate = workflow_job(workflow, "metal-os-floor")
    require(
        "tools/llama_cpp_patches.py check-apple --dir" in workflow_job(workflow, "build-apple"),
        "build-apple must run check-apple on every Apple bundle",
        errors,
    )
    require(
        "uses: ./.github/workflows/metal_os_floor.yml" in gate
        and "if:" not in gate
        and "continue-on-error" not in gate,
        "metal-os-floor must call metal_os_floor.yml unconditionally",
        errors,
    )
    jobs = {name: workflow_job(floor, name) for name in ("macos", "ios-simulator")}
    for name, job in jobs.items():
        require(
            re.search(r"^\s*(\./|xcrun simctl spawn .*)metal_floor_check\S* .*--bf16\s*$",
                      job, re.MULTILINE) is not None,
            f"{name} must run --bf16",
            errors,
        )
        require(
            re.search(r"^\s*if:\s*(\$\{\{\s*)?(false|0)\b", job, re.MULTILINE) is None,
            f"{name} must not be turned off",
            errors,
        )
    require(
        "continue-on-error" not in floor and "|| true" not in floor,
        "metal_os_floor.yml must not use continue-on-error or || true",
        errors,
    )
    require("macos-15" in jobs["macos"], "macos must run on macos-15", errors)
    require("macos-26" in jobs["macos"], "macos must run on macos-26", errors)
    require(
        "runs-on: macos-15\n" in jobs["ios-simulator"],
        "ios-simulator must run on macos-15",
        errors,
    )
    return errors


def verify_manifest_contract(errors: list[str]) -> None:
    patches_dir = ROOT / "patches/llama.cpp"

    carried_patches = [
        {
            "file": entry["file"],
            "sha256": hashlib.sha256((patches_dir / entry["file"]).read_bytes()).hexdigest(),
            "tracking": entry["tracking"],
        }
        for entry in json.loads((patches_dir / "series.json").read_text())["patches"]
        if not fixed_upstream(entry, patches_dir, ROOT / "third_party/llama.cpp")
    ]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        fixtures = (
            ("stable", "v0.2.0", "v0.2.0"),
            ("nightly", "b10545", "b10545"),
            ("stable-wrapper", "v0.2.0-1", "v0.2.0"),
            ("nightly-wrapper", "b10545-1", "b10545"),
            ("legacy-wrapper", "b10356-llamadart.1", "b10356"),
        )
        for fixture_name, native_tag, upstream_ref in fixtures:
            fixture_root = root / fixture_name
            assets = fixture_root / "assets"
            assets.mkdir(parents=True)
            expected_assets = release_assets(native_tag)
            expected_payloads = {}
            for index, filename in enumerate(expected_assets, start=1):
                payload = f"{fixture_name}-native-test-{index}\n".encode()
                (assets / filename).write_bytes(payload)
                expected_payloads[filename] = payload
            output_json = fixture_root / "assets.json"
            output_checksums = fixture_root / "SHA256SUMS"
            env = os.environ.copy()
            env.update(
                {
                    "LLAMADART_LLAMA_CPP_TAG": upstream_ref,
                    "LLAMADART_LLAMA_CPP_COMMIT": "1" * 40,
                    "LLAMADART_NATIVE_COMMIT": "2" * 40,
                }
            )
            subprocess.run(
                [
                    str(MANIFEST_SCRIPT),
                    native_tag,
                    str(assets),
                    str(output_json),
                    str(output_checksums),
                ],
                check=True,
                cwd=ROOT,
                env=env,
            )
            manifest = json.loads(output_json.read_text())
            require(
                manifest.get("native_release_tag") == native_tag
                and manifest.get("tag") == native_tag
                and manifest.get("llama_cpp_tag") == upstream_ref
                and manifest.get("llama_cpp_commit") == "1" * 40
                and manifest.get("native_commit") == "2" * 40,
                f"{fixture_name}: manifest must distinguish native tag, upstream ref, "
                "upstream commit, and native commit",
                errors,
            )
            require(
                set(manifest)
                == {
                    "tag",
                    "native_release_tag",
                    "llama_cpp_tag",
                    "llama_cpp_commit",
                    "llama_cpp_patches",
                    "native_commit",
                    "generated_at",
                    "hook_contract_version",
                    "artifacts",
                }
                and manifest.get("hook_contract_version") == 2
                and manifest.get("llama_cpp_patches") == carried_patches
                and re.fullmatch(
                    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
                    manifest.get("generated_at", ""),
                )
                is not None,
                f"{fixture_name}: assets.json must preserve the release manifest schema",
                errors,
            )

            artifacts = manifest.get("artifacts", [])
            require(
                [artifact.get("file") for artifact in artifacts]
                == sorted(expected_assets),
                f"{fixture_name}: manifest must contain every supported release asset",
                errors,
            )
            for artifact in artifacts:
                filename = artifact.get("file")
                expected_meta = expected_assets.get(filename)
                require(
                    set(artifact)
                    == {
                        "module",
                        "platform",
                        "arch",
                        "backend",
                        "file",
                        "sha256",
                        "size",
                    },
                    f"{fixture_name}/{filename}: artifact schema changed",
                    errors,
                )
                if expected_meta is None:
                    continue
                platform, arch, backend, module = expected_meta
                payload = expected_payloads[filename]
                require(
                    artifact.get("platform") == platform
                    and artifact.get("arch") == arch
                    and artifact.get("backend") == backend
                    and artifact.get("module") == module,
                    f"{fixture_name}/{filename}: incorrect artifact classification",
                    errors,
                )
                require(
                    artifact.get("sha256") == hashlib.sha256(payload).hexdigest()
                    and artifact.get("size") == len(payload),
                    f"{fixture_name}/{filename}: incorrect checksum or size",
                    errors,
                )

            expected_checksums = "".join(
                f"{hashlib.sha256(expected_payloads[filename]).hexdigest()}  {filename}\n"
                for filename in sorted(expected_assets)
            )
            require(
                output_checksums.read_text() == expected_checksums,
                f"{fixture_name}: SHA256SUMS must cover every release asset",
                errors,
            )


def publication_serialization_errors(native_workflow: str, prepared_workflow: str) -> list[str]:
    """Keep history admission and publication under the historical main run lock."""
    errors: list[str] = []
    for path, workflow in (("native_release.yml", native_workflow),
                           ("publish_prepared.yml", prepared_workflow)):
        match = re.search(r"^concurrency:\n(?P<body>.*?)(?=^[^\s]|\Z)", workflow,
                          flags=re.MULTILINE | re.DOTALL)
        body = match.group("body") if match else ""
        groups = re.findall(r"^  group: ([^\n]+)$", body, flags=re.MULTILINE)
        cancellation = re.findall(r"^  cancel-in-progress: ([^\n]+)$", body, flags=re.MULTILINE)
        if groups != ["native-release-main"] or cancellation != ["false"]:
            errors.append(path + ": publication entrypoints must share workflow-level "
                          "native-release-main with cancel-in-progress: false")
    return errors


def verify_prepared_publication_contract(errors: list[str]) -> None:
    workflow = (ROOT / ".github/workflows/publish_prepared.yml").read_text()
    errors.extend(publication_serialization_errors(WORKFLOW.read_text(), workflow))
    job = workflow_job(workflow, "publish-prepared")
    blocks = workflow_run_blocks(workflow)
    require("workflow_dispatch:" in workflow and "default: false" in workflow
            and "cancel-in-progress: false" in workflow,
            "prepared publication must be explicit, default closed and non-cancelling", errors)
    require("github.repository == 'leehack/llamadart-native'" in job
            and "github.ref == 'refs/heads/main'" in job,
            "prepared publication must run only in owner main", errors)
    require(not direct_dispatch_input_expressions(workflow),
            "prepared publication inputs must pass through quoted environment arguments", errors)
    require(len(blocks) == 1 and "python3 scripts/publish_prepared_release.py" in blocks[0]
            and '--publish-approved "$INPUT_PUBLISH_APPROVED"' in blocks[0]
            and "tools/build.py" not in workflow,
            "prepared publication must preserve bytes through the reviewed guarded publisher", errors)
    owners = (ROOT / ".github/CODEOWNERS").read_text().splitlines()
    require(all(path + " @leehack" in owners for path in (
        "/.github/workflows/publish_prepared.yml", "/scripts/publish_prepared_release.py",
        "/scripts/verify_release_provenance.py", "/tests/test_publish_prepared.py")),
        "prepared publication source and workflow require explicit owner coverage", errors)
    require("contents: write" in job and "actions: read" in job
            and "persist-credentials: true" in job,
            "only the trusted publication job may create the immutable transaction", errors)


def main() -> int:
    errors: list[str] = []
    verify_workflow_contract(errors)
    verify_prepared_publication_contract(errors)
    verify_documentation_contract(errors)
    verify_manifest_contract(errors)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("Native release provenance contracts verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
