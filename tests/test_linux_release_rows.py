from __future__ import annotations

from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from workflow_text import WORKFLOWS, job_block, job_keys, matrix_rows, step_keys, step_name, step_running, steps  # noqa: E402

RELEASE = "native_release.yml"
LANE = "validate_linux_release_rows.yml"
# The lane replaces these: it builds checked-out sources and never saves a cache
# the release could restore or that would evict the release's.
RELEASE_ONLY = {"Checkout llama.cpp ref", "Checkout exact release source", "Set up ccache", "Upload"}
VULKAN_STARTUP = "Start the packaged Vulkan backend with Ubuntu's loader and Mesa"
DEVICE_LOST = "Free objects of a lost Vulkan device"
LANE_ONLY = {"Restore release ccache", "Prime ccache", "Upload the x64 Vulkan core", VULKAN_STARTUP, DEVICE_LOST}


def workflow_env(workflow: str) -> dict[str, str]:
    block = re.search(r"^env:\n((?:  .*\n)+)", (WORKFLOWS / workflow).read_text(), re.MULTILINE)
    return dict(re.findall(r"^  ([A-Z0-9_]+): (.+)$", block[1], re.MULTILINE))


class ReleaseRowsMirrorTest(unittest.TestCase):
    def assert_same_steps(self, job: str) -> None:
        release = {step_name(step): step for step in steps(job_block(RELEASE, job))}
        lane = {step_name(step): step for step in steps(job_block(LANE, job))}
        self.assertEqual(
            [name for name in release if name not in RELEASE_ONLY],
            [name for name in lane if name not in LANE_ONLY],
        )
        for name, step in lane.items():
            if name in release:
                self.assertEqual(release[name], step, name)

    def test_build_linux_steps_match_the_release_without_its_upload(self) -> None:
        self.assert_same_steps("build-linux")

    def test_build_linux_hip_runs_the_release_steps_and_the_floor_check(self) -> None:
        release = [step_name(step) for step in steps(job_block(RELEASE, "build-linux-hip"))]
        lane = job_block(LANE, "build-linux-hip")
        names = [step_name(step) for step in steps(lane)]
        self.assertEqual(
            [name for name in release if name not in RELEASE_ONLY],
            [name for name in names if name not in LANE_ONLY | {"Check the glibc floor"}],
        )
        by_name = {step_name(step): step for step in steps(job_block(RELEASE, "build-linux-hip"))}
        for step in steps(lane):
            if step_name(step) in by_name:
                self.assertEqual(by_name[step_name(step)], step, step_name(step))
        self.assertLess(names.index("Validate Linux HIP artifacts"), names.index("Check the glibc floor"))
        self.assertLess(names.index("Check the glibc floor"), names.index("Stage upload payload"))

    def test_packaged_openvino_pair_runs_on_the_same_release_inputs(self) -> None:
        for workflow in (RELEASE, LANE):
            build = job_block(workflow, "build-linux-openvino")
            pair = job_block(workflow, "openvino-sidecar-pair")
            self.assertIn("runs-on: ubuntu-24.04", build)
            self.assertIn("uses: ./.github/actions/openvino-sidecar-build", build)
            self.assertIn("name: sidecar_linux_x64_openvino", build)
            self.assertNotIn("native_linux_x64_openvino", build)
            self.assertIn("build-linux, build-linux-openvino]", pair)
            self.assertIn("uses: ./.github/actions/openvino-sidecar-pair", pair)
        release = job_block(RELEASE, "package-and-release")
        self.assertIn("openvino-sidecar-pair,", release)
        self.assertIn("find bundles/linux-x64 -iname '*openvino*'", release)

    def test_the_lane_runs_exactly_the_release_rows(self) -> None:
        # A pull request that moves the pin runs this lane on the new upstream.
        release = matrix_rows(job_block(RELEASE, "build-linux"))
        self.assertEqual(5, len(release))
        self.assertEqual(release, matrix_rows(job_block(LANE, "build-linux")))
        self.assertNotIn("strategy", job_keys(job_block(LANE, "build-linux-hip")))

    def test_the_lane_uses_the_release_image_container_and_toolkit(self) -> None:
        for job in ("build-linux", "build-linux-hip"):
            for key in ("runs-on", "container"):
                pattern = rf"^    {key}: .+$"
                release = re.search(pattern, job_block(RELEASE, job), re.MULTILINE)
                lane = re.search(pattern, job_block(LANE, job), re.MULTILINE)
                self.assertEqual(release and release[0], lane and lane[0], (job, key))
        release_env = workflow_env(RELEASE)
        lane_env = workflow_env(LANE)
        for key in ("CUDA_REDIST_VERSION", "CMAKE_C_COMPILER_LAUNCHER", "CMAKE_CXX_COMPILER_LAUNCHER", "CMAKE_CUDA_COMPILER_LAUNCHER"):
            self.assertEqual(release_env[key], lane_env[key], key)

    def test_the_loaded_core_reports_the_tts_types_the_headers_promise(self) -> None:
        # #146: a linked CMake probe compiled LFM3 speech out of the GCC bundles.
        for workflow, job in ((RELEASE, "build-linux"), (LANE, "build-linux"), ("validate_wrapper.yml", "linux-artifact-contract")):
            step = step_running(job_block(workflow, job), "tools/linux_dlopen_smoke.c")
            self.assertIn('EXPECTED_TTS_MODEL_TYPES="$(python3 tools/expected_tts_model_types.py --require-floor)"', step, (workflow, job))
            self.assertEqual(2, step.count('libllamadart.so" "$EXPECTED_TTS_MODEL_TYPES"'), (workflow, job))

    def test_steps_are_not_skipped_or_allowed_to_fail(self) -> None:
        allowed_conditions = {
            VULKAN_STARTUP: "if: ${{ matrix.arch == 'x64' && matrix.backend == 'vulkan' }}",
            DEVICE_LOST: "if: ${{ matrix.arch == 'x64' && matrix.backend == 'vulkan' }}",
            "Upload the x64 Vulkan core": "if: matrix.arch == 'x64' && matrix.backend == 'vulkan'",
            "Report ccache stats": "if: always()",
            "Validate clean Linux consumer dlopen": "if: ${{ matrix.include_core }}",
            "Audit and select the Linux arm64 CPU variants": "if: ${{ matrix.arch == 'arm64' && matrix.include_core }}",
        }
        for job in ("build-linux", "build-linux-hip"):
            block = job_block(LANE, job)
            self.assertNotIn("if", job_keys(block))
            self.assertNotIn("continue-on-error", job_keys(block))
            for step in steps(block):
                self.assertNotIn("continue-on-error", step_keys(step), step_name(step))
                if "if" in step_keys(step):
                    self.assertIn(allowed_conditions[step_name(step)], step)


class LaneIsolationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.text = (WORKFLOWS / LANE).read_text()

    def test_the_lane_publishes_nothing_and_saves_no_cache(self) -> None:
        self.assertEqual(2, self.text.count("actions/upload-artifact@"))
        self.assertEqual(2, self.text.count("retention-days: 1"))
        for forbidden in ("actions/cache@", "setup-ccache", "gh release", "workflow_call", "RELEASE_TOKEN"):
            self.assertNotIn(forbidden, self.text)
        self.assertEqual(2, self.text.count("actions/cache/restore@"))
        self.assertRegex(self.text, r"(?m)^permissions:\n  contents: read\n")

    def test_the_lane_runs_on_a_schedule_and_on_release_input_changes(self) -> None:
        trigger = self.text.split("\non:\n", 1)[1].split("\npermissions:\n", 1)[0]
        self.assertIn("schedule:", trigger)
        self.assertIn("workflow_dispatch:", trigger)
        self.assertIn("pull_request:", trigger)
        for path in (
            ".github/workflows/native_release.yml",
            ".github/workflows/validate_linux_release_rows.yml",
            "tools/build.py",
            "tools/apt_retry.sh",
            "tools/install_cuda_redist.py",
            "tools/check_glibc_floor.py",
            "third_party/llama.cpp",
        ):
            self.assertIn(f"- {path}\n", trigger)

    def test_the_release_workflow_stays_dispatch_only(self) -> None:
        release = (WORKFLOWS / RELEASE).read_text()
        trigger = release.split("\non:\n", 1)[1].split("\npermissions:\n", 1)[0]
        self.assertNotIn("schedule:", trigger)
        self.assertNotIn("pull_request:", trigger)


if __name__ == "__main__":
    unittest.main()
