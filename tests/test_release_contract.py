from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from release_contract import (  # noqa: E402
    BACKEND_SIDECARS,
    ContractError,
    RUNTIME_BUNDLES,
    _expected_assets,
    build_discovery_report,
    build_release_result,
    validate_dispatch,
)
from release_publication import (  # noqa: E402
    BACKEND_SIDECARS as PUBLICATION_BACKEND_SIDECARS,
    RUNTIME_BUNDLES as PUBLICATION_RUNTIME_BUNDLES,
    _expected_release_assets,
    build_desired_release,
)


COMMIT = "1" * 40
NATIVE_COMMIT = "2" * 40
HEAD_COMMIT = "3" * 40


class DispatchContractTests(unittest.TestCase):
    def test_exact_approved_publication_contract(self) -> None:
        contract = validate_dispatch(
            upstream_ref="v0.2.0",
            upstream_commit=COMMIT.upper(),
            native_release_tag="v0.2.0-1",
            smoke_policy="required",
            correlation_id="llamadart/400/run-123",
            publish_release=True,
        )
        self.assertEqual(COMMIT, contract["llama_cpp_commit"])
        self.assertEqual("v0.2.0-1", contract["native_release_tag"])
        self.assertEqual(contract["native_release_tag"], contract["tag"])

    def test_publish_rejects_moving_or_ambiguous_inputs(self) -> None:
        cases = (
            {"upstream_ref": "latest"},
            {"upstream_commit": "1" * 39},
            {"native_release_tag": "b10545-llamadart.2", "upstream_ref": "b10545"},
            {"smoke_policy": "skip"},
            {"correlation_id": "unsafe value"},
        )
        base = {
            "upstream_ref": "v0.2.0",
            "upstream_commit": COMMIT,
            "native_release_tag": "v0.2.0",
            "smoke_policy": "required",
            "correlation_id": "central-123",
            "publish_release": True,
        }
        for update in cases:
            with self.subTest(update=update), self.assertRaises(ContractError):
                validate_dispatch(**(base | update))

    def test_build_only_may_explicitly_skip_smoke(self) -> None:
        contract = validate_dispatch(
            upstream_ref="b10545",
            upstream_commit=COMMIT,
            native_release_tag="b10545-1",
            smoke_policy="skip",
            correlation_id="preparation-1",
            publish_release=False,
        )
        self.assertEqual("nightly", contract["upstream_channel"])


class DiscoveryContractTests(unittest.TestCase):
    def test_candidate_noop_and_incompatibility_are_machine_readable(self) -> None:
        for status in ("candidate", "noop", "incompatible"):
            with self.subTest(status=status):
                report = build_discovery_report(
                    status=status,
                    upstream_ref="v0.2.0" if status != "incompatible" else "future",
                    upstream_commit=COMMIT,
                    native_head_commit=HEAD_COMMIT,
                    workflow_run_id="123",
                    workflow_run_url="https://github.com/leehack/llamadart-native/actions/runs/123",
                    message="fixture",
                )
                self.assertEqual(status, report["status"])
                self.assertEqual(status == "candidate", report["candidate"])
                self.assertEqual(COMMIT, report["llama_cpp_commit"])
                self.assertEqual(report["native_release_tag"], report["tag"])


class ReleaseResultTests(unittest.TestCase):
    def test_publication_and_result_inventory_contracts_match(self) -> None:
        self.assertEqual(RUNTIME_BUNDLES, PUBLICATION_RUNTIME_BUNDLES)
        self.assertEqual(BACKEND_SIDECARS, PUBLICATION_BACKEND_SIDECARS)
        tag = "v0.2.0-1"
        for prepared in (False, True):
            with self.subTest(prepared=prepared):
                self.assertEqual(
                    _expected_assets(tag, prepared=prepared) | {"assets.json", "SHA256SUMS"},
                    _expected_release_assets(tag, prepared=prepared),
                )
        self.assertEqual(
            {f"llamadart-native-android-arm64-hexagon-{tag}.tar.gz"},
            _expected_assets(tag, prepared=True) - _expected_assets(tag),
        )

    def _cli_result_args(self, root: Path, metadata: Path) -> list[str]:
        return [
            sys.executable,
            str(ROOT / "scripts/release_contract.py"),
            "release-result",
            "--assets-dir",
            str(root),
            "--release-metadata",
            str(metadata),
            "--native-release-tag",
            "v0.2.0",
            "--upstream-ref",
            "v0.2.0",
            "--upstream-commit",
            COMMIT,
            "--native-commit",
            NATIVE_COMMIT,
            "--correlation-id",
            "central-123",
            "--smoke-policy",
            "required",
            "--smoke-conclusion",
            "passed",
            "--publish-release",
            "true",
            "--workflow-repository",
            "leehack/llamadart-native",
            "--workflow-run-id",
            "123",
            "--workflow-run-attempt",
            "1",
            "--workflow-run-url",
            "https://github.com/leehack/llamadart-native/actions/runs/123",
            "--workflow-head-sha",
            HEAD_COMMIT,
            "--publication-artifact-id",
            "456",
            "--publication-artifact-url",
            "https://github.com/example/artifacts/456",
            "--publication-artifact-digest",
            "a" * 64,
            "--output",
            str(root / "result.json"),
        ]

    def _fixture(self, root: Path) -> tuple[Path, dict[str, object]]:
        assets = root / "release_assets"
        assets.mkdir()
        tag = "v0.2.0"
        names = _expected_assets(tag)
        artifacts = []
        checksums = []
        for name in sorted(names):
            path = assets / name
            path.write_bytes(f"fixture:{name}".encode())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            checksums.append(f"{digest}  {name}")
            artifacts.append(
                {"file": name, "sha256": digest, "size": path.stat().st_size}
            )
        (assets / "SHA256SUMS").write_text("\n".join(checksums) + "\n")
        (assets / "assets.json").write_text(
            json.dumps(
                {
                    "tag": tag,
                    "native_release_tag": tag,
                    "llama_cpp_tag": tag,
                    "llama_cpp_commit": COMMIT,
                    "native_commit": NATIVE_COMMIT,
                    "correlation_id": "central-123",
                    "smoke_policy": "required",
                    "smoke_conclusion": "passed",
                    "artifacts": artifacts,
                }
            )
        )
        remote_names = names | {"assets.json", "SHA256SUMS"}
        release = {
            "id": 42,
            "html_url": "https://github.com/leehack/llamadart-native/releases/tag/v0.2.0",
            "tag_name": tag,
            "draft": False,
            "prerelease": False,
            "published_at": "2026-08-22T00:00:00Z",
            "body": (
                "publication transaction: `" + "a" * 64 + "`\n"
                "orchestrator correlation: `central-123`\n"
                "workflow run: https://github.com/leehack/llamadart-native/actions/runs/123\n"
                f"workflow head SHA: `{HEAD_COMMIT}`\n"
            ),
            "assets": [
                {
                    "id": index,
                    "name": name,
                    "browser_download_url": f"https://example.invalid/{name}",
                    "size": (assets / name).stat().st_size,
                    "digest": f"sha256:{hashlib.sha256((assets / name).read_bytes()).hexdigest()}",
                }
                for index, name in enumerate(sorted(remote_names), 1)
            ],
        }
        release["body"] = build_desired_release(
            tag=tag,
            native_commit=NATIVE_COMMIT,
            upstream_ref=tag,
            upstream_commit=COMMIT,
            prerelease=False,
            assets_dir=assets,
            workflow_run_url="https://github.com/leehack/llamadart-native/actions/runs/123",
            artifact_digest="a" * 64,
            correlation_id="central-123",
            smoke_policy="required",
            smoke_conclusion="passed",
            workflow_head_sha=HEAD_COMMIT,
        ).body
        return assets, release

    def _result(
        self, assets: Path, release: dict[str, object] | None, *, publish_release: bool = True
    ) -> dict[str, object]:
        return build_release_result(
            assets_dir=assets,
            release_metadata=release,
            native_release_tag="v0.2.0",
            upstream_ref="v0.2.0",
            upstream_commit=COMMIT,
            native_commit=NATIVE_COMMIT,
            correlation_id="central-123",
            smoke_policy="required",
            smoke_conclusion="passed",
            publish_release=publish_release,
            workflow_repository="leehack/llamadart-native",
            workflow_run_id="123",
            workflow_run_attempt="1",
            workflow_run_url="https://github.com/leehack/llamadart-native/actions/runs/123",
            workflow_head_sha=HEAD_COMMIT,
            publication_artifact_id="456",
            publication_artifact_url="https://github.com/example/artifacts/456",
            publication_artifact_digest="a" * 64,
        )

    def test_result_returns_exact_provenance_coverage_digests_and_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assets, release = self._fixture(Path(directory))
            result = self._result(assets, release)
        self.assertEqual("published", result["status"])
        self.assertEqual("v0.2.0", result["native_release_tag"])
        self.assertEqual(result["native_release_tag"], result["tag"])
        self.assertTrue(result["bundle_coverage"]["complete"])
        self.assertEqual("passed", result["smoke"]["conclusion"])
        self.assertEqual(42, result["release"]["id"])

    def test_prepared_result_rejects_incorrect_hexagon_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assets, _ = self._fixture(Path(directory))
            name = "llamadart-native-android-arm64-hexagon-v0.2.0.tar.gz"
            payload = b"hexagon sidecar"
            (assets / name).write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            with (assets / "SHA256SUMS").open("a") as checksums:
                checksums.write(f"{digest}  {name}\n")
            manifest_path = assets / "assets.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["hook_contract_version"] = 2
            entry = {
                "file": name,
                "sha256": digest,
                "size": len(payload),
                "platform": "android",
                "arch": "arm64",
                "backend": "hexagon",
                "module": "backend-hexagon",
            }
            manifest["artifacts"].append(entry)
            manifest_path.write_text(json.dumps(manifest))
            self.assertEqual("prepared", self._result(assets, None, publish_release=False)["status"])

            for target, field, invalid in (
                (manifest, "hook_contract_version", 1),
                (entry, "platform", "linux"),
                (entry, "arch", "x64"),
                (entry, "backend", "vulkan"),
                (entry, "module", "backend-vulkan"),
            ):
                with self.subTest(field=field):
                    original = target[field]
                    target[field] = invalid
                    manifest_path.write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ContractError, "prepared Hexagon sidecar metadata"):
                        self._result(assets, None, publish_release=False)
                    target[field] = original

    def test_result_rejects_digest_or_bundle_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assets, release = self._fixture(Path(directory))
            target = next(assets.glob("*.tar.gz"))
            target.write_bytes(b"tampered")
            with self.assertRaisesRegex(ContractError, "digest mismatch"):
                self._result(assets, release)

    def test_result_rejects_non_object_manifest_with_contract_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assets, release = self._fixture(Path(directory))
            (assets / "assets.json").write_text("[]\n")
            with self.assertRaisesRegex(
                ContractError, "assets.json must contain a JSON object"
            ):
                self._result(assets, release)

    def test_result_rejects_malformed_manifest_asset_entries(self) -> None:
        for mutation, message in (
            (lambda artifacts: artifacts.append(None), "must be a JSON object"),
            (lambda artifacts: artifacts[0].pop("file"), "must have a file name"),
            (lambda artifacts: artifacts[0].update(size=None), "integer size"),
        ):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                assets, release = self._fixture(Path(directory))
                manifest = json.loads((assets / "assets.json").read_text())
                mutation(manifest["artifacts"])
                (assets / "assets.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ContractError, message):
                    self._result(assets, release)

    def test_result_rejects_malformed_github_asset_entries(self) -> None:
        for mutation, message in (
            (lambda items: items.append(None), "must be a JSON object"),
            (lambda items: items[0].pop("name"), "must have a name"),
            (lambda items: items[0].update(size=None), "integer size"),
        ):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                assets, release = self._fixture(Path(directory))
                mutation(release["assets"])
                with self.assertRaisesRegex(ContractError, message):
                    self._result(assets, release)

    def test_result_hashes_exact_remote_asset_when_api_digest_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assets, release = self._fixture(Path(directory))
            missing = release["assets"][0]
            missing["digest"] = None
            missing["url"] = (
                "https://api.github.com/repos/leehack/llamadart-native/releases/assets/1"
            )
            expected = hashlib.sha256((assets / missing["name"]).read_bytes()).hexdigest()
            with patch("release_contract._download_asset_digest", return_value=expected) as download:
                result = self._result(assets, release)
        download.assert_called_once_with(
            missing, repository="leehack/llamadart-native"
        )
        emitted = {item["name"]: item["digest"] for item in result["release"]["assets"]}
        self.assertEqual(f"sha256:{expected}", emitted[missing["name"]])

    def test_result_rejects_arbitrary_remote_asset_url_when_digest_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assets, release = self._fixture(Path(directory))
            missing = release["assets"][0]
            missing["digest"] = None
            missing["url"] = "https://attacker.example/payload"
            with self.assertRaisesRegex(
                ContractError, "exact api.github.com release-asset API URL"
            ):
                self._result(assets, release)

    def test_result_rejects_remote_asset_from_another_github_repository(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assets, release = self._fixture(Path(directory))
            missing = release["assets"][0]
            missing["digest"] = None
            missing["url"] = (
                "https://api.github.com/repos/example/repo/releases/assets/1"
            )
            with self.assertRaisesRegex(
                ContractError, "must belong to workflow repository"
            ):
                self._result(assets, release)

    def test_result_wraps_asset_download_os_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assets, release = self._fixture(Path(directory))
            missing = release["assets"][0]
            missing["digest"] = None
            missing["url"] = (
                "https://api.github.com/repos/leehack/llamadart-native/releases/assets/1"
            )
            with patch(
                "release_contract.subprocess.run",
                side_effect=FileNotFoundError("gh executable missing"),
            ):
                with self.assertRaisesRegex(
                    ContractError, "unable to download GitHub asset"
                ):
                    self._result(assets, release)

    def test_result_rejects_transaction_marker_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assets, release = self._fixture(Path(directory))
            release["body"] = release["body"].replace(
                "publication transaction: `", "publication transaction: `" + "b" * 64 + "`\n"
            )
            with self.assertRaisesRegex(
                ContractError, "transaction id does not match"
            ):
                self._result(assets, release)

    def test_result_rejects_publication_artifact_digest_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assets, release = self._fixture(Path(directory))
            release["body"] = release["body"].replace(
                "publication artifact digest: `sha256:" + "a" * 64 + "`",
                "publication artifact digest: `sha256:" + "b" * 64 + "`",
            )
            with self.assertRaisesRegex(
                ContractError, "missing exact evidence: publication artifact digest"
            ):
                self._result(assets, release)

    def test_result_requires_smoke_evidence_in_published_body(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            assets, release = self._fixture(Path(directory))
            release["body"] = release["body"].replace(
                "native smoke: `required/passed`\n", ""
            )
            with self.assertRaisesRegex(
                ContractError, "missing exact evidence: native smoke"
            ):
                self._result(assets, release)

    def test_cli_rejects_malformed_release_metadata_without_traceback(self) -> None:
        cases = (
            (b"{", "release metadata is not valid JSON"),
            (b"[]", "release metadata must contain a JSON object"),
            (b"\xff", "unable to read release metadata"),
        )
        for contents, message in cases:
            with (
                self.subTest(message=message),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                metadata = root / "release-metadata.json"
                metadata.write_bytes(contents)
                result = subprocess.run(
                    self._cli_result_args(root, metadata),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(2, result.returncode)
                self.assertIn(message, result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_cli_rejects_invalid_utf8_assets_manifest_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assets, release = self._fixture(root)
            (assets / "assets.json").write_bytes(b"\xff")
            metadata = root / "release-metadata.json"
            metadata.write_text(json.dumps(release), encoding="utf-8")
            result = subprocess.run(
                self._cli_result_args(assets, metadata),
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(2, result.returncode)
        self.assertIn("unable to read assets.json", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_cli_rejects_invalid_utf8_checksums_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assets, release = self._fixture(root)
            (assets / "SHA256SUMS").write_bytes(b"\xff")
            metadata = root / "release-metadata.json"
            metadata.write_text(json.dumps(release), encoding="utf-8")
            result = subprocess.run(
                self._cli_result_args(assets, metadata),
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(2, result.returncode)
        self.assertIn("unable to read SHA256SUMS", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
