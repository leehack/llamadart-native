from __future__ import annotations

import unittest

from workflow_text import job_block, step_keys, step_running


class AndroidVulkanArtifactTest(unittest.TestCase):
    def test_all_android_vulkan_bundle_paths_run_the_artifact_guard(self) -> None:
        for workflow, job in (
            ("validate_wrapper.yml", "android-vulkan-shaders"),
            ("native_release.yml", "build-android"),
        ):
            with self.subTest(workflow=workflow):
                step = step_running(job_block(workflow, job), "tools/validate_android_artifacts.py")
                if workflow == "validate_wrapper.yml":
                    self.assertIn("if: matrix.upstream == needs.changes.outputs.pinned", step)
                else:
                    self.assertNotIn("if", step_keys(step))

    def test_hexagon_pr_checks_the_paired_vulkan_core(self) -> None:
        step = step_running(job_block("android_hexagon_candidate.yml", "candidate"),
                            "--package-hexagon-sidecar")
        self.assertIn(
            '          python3 tools/validate_android_artifacts.py --readelf "$readelf" bin/android/arm64',
            step.splitlines(),
        )
