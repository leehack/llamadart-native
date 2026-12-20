from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scripts"))

import build  # noqa: E402
import llama_cpp_patches as patches  # noqa: E402
import verify_release_provenance as provenance  # noqa: E402

UPSTREAM = ROOT / "third_party/llama.cpp"
SOURCE = "src/thing.cpp"
ORIGINAL = "int a = 1;\nint b = 2;\nint c = 3;\nint d = 4;\n"
EDIT_B = f"""\
diff --git a/{SOURCE} b/{SOURCE}
index 1111111..2222222 100644
--- a/{SOURCE}
+++ b/{SOURCE}
@@ -1,3 +1,4 @@
 int a = 1;
-int b = 2;
+int b = 20;
+int b2 = 21;
 int c = 3;
"""
EDIT_D = f"""\
--- a/{SOURCE}
+++ b/{SOURCE}
@@ -3,2 +3,2 @@ context that is not compared
 int c = 3;
-int d = 4;
+int d = 40;
"""


class Fixture:
    """An upstream tree and a patches directory holding the given patches."""

    def __init__(self, directory: str, named_patches: dict[str, str]) -> None:
        self.upstream = Path(directory) / "upstream"
        self.patches = Path(directory) / "patches"
        self.output = Path(directory) / "output"
        self.patches.mkdir()
        (self.upstream / SOURCE).parent.mkdir(parents=True)
        (self.upstream / SOURCE).write_text(ORIGINAL, encoding="utf-8")
        self.series = []
        for file, text in named_patches.items():
            (self.patches / file).write_text(text, encoding="utf-8")
            self.series.append({
                "file": file,
                "tracking": "https://example.invalid/issue",
                "upstream": "https://example.invalid/pull",
                "android_markers": [{"library": "libthing.so", "text": "marker " + file}],
            })
        self.write_series()

    def write_series(self) -> None:
        (self.patches / "series.json").write_text(
            json.dumps({"patches": self.series}), encoding="utf-8")

    def apply(self) -> dict[str, str]:
        return patches.apply_series(self.upstream, self.patches)


class ApplyTests(unittest.TestCase):
    def fixture(self, **named_patches: str) -> Fixture:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Fixture(directory.name, {
            name.replace("_", "-") + ".patch": text for name, text in named_patches.items()
        })

    def assert_rejected(self, fixture: Fixture, message: str) -> None:
        with self.assertRaises(patches.PatchError) as raised:
            fixture.apply()
        self.assertIn(message, str(raised.exception))

    def test_patches_of_one_file_apply_in_series_order(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B, "0002_edit_d": EDIT_D})
        self.assertEqual(
            {SOURCE: "int a = 1;\nint b = 20;\nint b2 = 21;\nint c = 3;\nint d = 40;\n"},
            fixture.apply())
        self.assertEqual(ORIGINAL, (fixture.upstream / SOURCE).read_text(encoding="utf-8"))

    def test_a_crlf_checkout_applies_like_an_lf_one(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        (fixture.upstream / SOURCE).write_bytes(ORIGINAL.replace("\n", "\r\n").encode())
        patch = fixture.patches / "0001-edit-b.patch"
        patch.write_bytes(EDIT_B.replace("\n", "\r\n").encode())
        self.assertEqual("int a = 1;\nint b = 20;\nint b2 = 21;\nint c = 3;\nint d = 4;\n",
                         fixture.apply()[SOURCE])

    def test_a_patch_that_does_not_fit_is_skipped_whole_and_never_applied_elsewhere(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B, "0002_edit_d": EDIT_D})
        (fixture.upstream / SOURCE).write_text(
            ORIGINAL.replace("int a = 1;", "int a = 10;"), encoding="utf-8")
        patched, skipped = patches.apply_available(fixture.upstream, fixture.patches)
        self.assertEqual({SOURCE: "int a = 10;\nint b = 2;\nint c = 3;\nint d = 40;\n"}, patched)
        self.assertEqual(1, len(skipped), skipped)
        self.assertIn("0001-edit-b.patch", skipped[0])
        self.assertIn("matches src/thing.cpp 0 times, expected 1", skipped[0])
        self.assert_rejected(fixture, "matches src/thing.cpp 0 times, expected 1")

    def test_an_ambiguous_hunk_does_not_fit(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        (fixture.upstream / SOURCE).write_text(ORIGINAL + ORIGINAL, encoding="utf-8")
        self.assertEqual(({}, 1), (lambda result: (result[0], len(result[1])))(
            patches.apply_available(fixture.upstream, fixture.patches)))
        self.assert_rejected(fixture, "matches src/thing.cpp 2 times, expected 1")

    def test_only_an_existing_compiled_source_can_be_patched(self) -> None:
        header = EDIT_B.replace(SOURCE, "src/thing.h")
        self.assert_rejected(self.fixture(**{"0001_header": header}),
                             "src/thing.h is not a compiled source")
        outside = EDIT_B.replace(SOURCE, "../outside.cpp")
        self.assert_rejected(self.fixture(**{"0001_outside": outside}),
                             "is not a compiled source inside llama.cpp")
        created = EDIT_B.replace("index 1111111..2222222 100644", "new file mode 100644")
        self.assert_rejected(self.fixture(**{"0001_created": created}),
                             "only edits of an existing text source")
        two_files = EDIT_B + EDIT_B.replace(SOURCE, "src/other.cpp")
        self.assert_rejected(self.fixture(**{"0001_two_files": two_files}), "unsupported line")
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        (fixture.upstream / SOURCE).unlink()
        self.assert_rejected(fixture, "does not exist")

    def test_the_series_and_the_directory_must_agree(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        (fixture.patches / "0002-unlisted.patch").write_text(EDIT_D, encoding="utf-8")
        self.assert_rejected(fixture, "0002-unlisted.patch")
        (fixture.patches / "0002-unlisted.patch").unlink()
        fixture.series.append(dict(fixture.series[0], file="0002-missing.patch"))
        fixture.write_series()
        self.assert_rejected(fixture, "0002-missing.patch")
        fixture.series = [dict(fixture.series[0], upstream="none")]
        fixture.write_series()
        self.assert_rejected(fixture, '"upstream" must be an https URL')
        fixture.series = [dict(fixture.series[0], upstream="https://example.invalid", note="x")]
        fixture.write_series()
        self.assert_rejected(fixture, "unknown keys ['note']")
        fixture.series = [dict(fixture.series[0], upstream="https://example.invalid")]
        del fixture.series[0]["note"]
        del fixture.series[0]["android_markers"]
        fixture.write_series()
        self.assert_rejected(fixture, 'must list at least one')
        fixture.series = [dict(fixture.series[0], upstream_fix=" ",
                               android_markers=[{"library": "libthing.so", "text": "m"}])]
        fixture.write_series()
        self.assert_rejected(fixture, '"upstream_fix" must be source text')

    def test_an_apple_marker_is_looked_for_in_apple_bundles_only(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        del fixture.series[0]["android_markers"]
        fixture.series[0]["apple_markers"] = [{"library": "libthing.dylib", "text": "b2 marker"}]
        fixture.write_series()
        bundle = fixture.output
        bundle.mkdir()
        (bundle / "libthing.dylib").write_bytes(b"without it")
        self.assertEqual([], patches.android_marker_errors(bundle, fixture.patches))
        self.assertEqual(
            ["libthing.dylib: built without 0001-edit-b.patch (no 'b2 marker')"],
            patches.apple_marker_errors(bundle, fixture.patches))
        (bundle / "libthing.dylib").write_bytes(b"b2 marker")
        self.assertEqual([], patches.apple_marker_errors(bundle, fixture.patches))

    def test_only_android_markers_can_require_arm64(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        marker = fixture.series[0]["android_markers"][0]
        for arch in ("x86_64", "", None, 64):
            with self.subTest(arch=arch):
                marker["arch"] = arch
                fixture.write_series()
                self.assert_rejected(fixture, '"arch" must be "arm64" on an Android marker')
        marker["arch"] = "arm64"
        fixture.series[0]["apple_markers"] = fixture.series[0].pop("android_markers")
        fixture.write_series()
        self.assert_rejected(fixture, '"arch" must be "arm64" on an Android marker')

    def test_android_only_is_a_boolean_allowed_only_on_android_markers(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        marker = fixture.series[0]["android_markers"][0]
        message = '"android_only" must be a boolean on an Android marker'
        for invalid in (1, "true", None):
            with self.subTest(invalid=invalid):
                marker["android_only"] = invalid
                fixture.write_series()
                self.assert_rejected(fixture, message)
        for value in (True, False):
            marker["android_only"] = value
            fixture.write_series()
            self.assertEqual(fixture.series, patches.load_series(fixture.patches))

        fixture.series[0]["apple_markers"] = fixture.series[0].pop("android_markers")
        fixture.write_series()
        self.assert_rejected(fixture, message)

    def test_an_upstream_fix_in_another_file_retires_the_patch(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        entry = fixture.series[0]
        entry["upstream_fix"] = "fixed\n"
        entry["upstream_fix_path"] = "other.txt"
        fixture.write_series()
        self.assertFalse(provenance.fixed_upstream(entry, fixture.patches, fixture.upstream))
        self.assertEqual(1, len(patches.required_series(fixture.upstream, fixture.patches)))
        (fixture.upstream / "other.txt").write_bytes(b"fixed\r\n")
        self.assertTrue(provenance.fixed_upstream(entry, fixture.patches, fixture.upstream))
        self.assertEqual([], patches.required_series(fixture.upstream, fixture.patches))

    def test_an_upstream_fix_path_needs_the_fix_text(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        fixture.series[0]["upstream_fix_path"] = "other.txt"
        fixture.write_series()
        self.assert_rejected(fixture, '"upstream_fix_path" needs "upstream_fix"')

    def required_text_fixture(self) -> Fixture:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        fixture.series[0]["required_text"] = {"path": "other.txt", "text": "edit me"}
        fixture.series[0]["android_markers"] = [{"library": "libthing.so", "text": "b2 marker"}]
        fixture.write_series()
        return fixture

    def test_a_patch_whose_runtime_edit_has_nothing_to_edit_does_not_fit(self) -> None:
        fixture = self.required_text_fixture()
        (fixture.upstream / "other.txt").write_text("renamed\n", encoding="utf-8")
        patched, skipped = patches.apply_available(fixture.upstream, fixture.patches)
        self.assertEqual({}, patched)
        self.assertIn("other.txt", skipped[0])
        self.assert_rejected(fixture, "other.txt")
        bundle = fixture.output
        bundle.mkdir()
        (bundle / "libthing.so").write_bytes(b"without it")
        self.assertEqual(
            ["libthing.so: built without 0001-edit-b.patch (no 'b2 marker')"],
            patches.android_marker_errors(bundle, fixture.patches, fixture.upstream))

    def test_a_missing_file_of_required_text_does_not_fit(self) -> None:
        self.assert_rejected(self.required_text_fixture(), "other.txt")

    def test_a_patch_whose_runtime_edit_has_its_text_applies(self) -> None:
        fixture = self.required_text_fixture()
        (fixture.upstream / "other.txt").write_text("edit me\n", encoding="utf-8")
        self.assertIn("int b = 20;", fixture.apply()[SOURCE])

    def test_required_text_must_name_a_path_and_a_text(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        fixture.series[0]["required_text"] = {"path": "other.txt"}
        fixture.write_series()
        self.assert_rejected(fixture, '"required_text" must be {path, text}')

    def check_apple(self, fixture: Fixture) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(ROOT / "tools/llama_cpp_patches.py"),
             "--patches", str(fixture.patches), "check-apple",
             "--upstream", str(fixture.upstream), "--dir", str(fixture.output)],
            capture_output=True, text=True, check=False)

    def test_the_check_apple_command_fails_on_a_bundle_without_the_marker(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        del fixture.series[0]["android_markers"]
        fixture.series[0]["apple_markers"] = [{"library": "libthing.dylib", "text": "b2 marker"}]
        fixture.write_series()
        fixture.output.mkdir()
        (fixture.output / "libthing.dylib").write_bytes(b"without it")
        result = self.check_apple(fixture)
        self.assertEqual(1, result.returncode, result.stderr)
        self.assertIn("built without 0001-edit-b.patch", result.stderr)
        (fixture.output / "libthing.dylib").write_bytes(b"b2 marker")
        result = self.check_apple(fixture)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_the_check_apple_command_fails_on_a_bundle_without_the_library(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        del fixture.series[0]["android_markers"]
        fixture.series[0]["apple_markers"] = [{"library": "libthing.dylib", "text": "b2 marker"}]
        fixture.write_series()
        fixture.output.mkdir()
        result = self.check_apple(fixture)
        self.assertEqual(1, result.returncode, result.stderr)
        self.assertIn("libthing.dylib", result.stderr)

    def test_check_linux_arm64_cpu_checks_each_variant_and_the_baseline(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        fixture.series[0]["android_markers"] = [
            {"library": "libggml-cpu.so", "text": "CPU marker"},
            {"library": "libggml-cpu.so", "text": "KleidiAI marker", "arch": "arm64"},
            {"library": "libggml-cpu.so", "text": "Tensor G6 marker", "arch": "arm64", "android_only": True},
            {"library": "libggml-vulkan.so", "text": "Android marker"},
        ]
        fixture.write_series()
        fixture.output.mkdir()
        (fixture.output / "libggml-vulkan.so").write_bytes(b"Linux Vulkan module")
        cpu_names = ["libggml-cpu.so", *build.linux_arm64_cpu_variant_libs()]
        for name in cpu_names:
            (fixture.output / name).write_bytes(b"CPU marker\0KleidiAI marker")
        command = [
            sys.executable, str(ROOT / "tools/llama_cpp_patches.py"),
            "--patches", str(fixture.patches), "check-linux-arm64-cpu",
            "--upstream", str(fixture.upstream), "--dir", str(fixture.output),
        ]
        good = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(0, good.returncode, good.stderr)
        for name in cpu_names:
            module = fixture.output / name
            for missing, present in (("CPU marker", "KleidiAI marker"), ("KleidiAI marker", "CPU marker")):
                with self.subTest(library=name, missing=missing):
                    module.write_bytes(present.encode())
                    bad = subprocess.run(command, capture_output=True, text=True)
                    self.assertEqual(1, bad.returncode, bad.stderr)
                    self.assertIn(
                        f"{name}: built without 0001-edit-b.patch (no {missing!r})", bad.stderr)
            module.write_bytes(b"CPU marker\0KleidiAI marker")

    def test_an_unchanged_copy_keeps_its_timestamp(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        self.assertEqual(([SOURCE], []),
                         patches.write_patched(fixture.upstream, fixture.output, fixture.patches))
        copy = fixture.output / SOURCE
        os.utime(copy, (1, 1))
        patches.write_patched(fixture.upstream, fixture.output, fixture.patches)
        self.assertEqual(1, copy.stat().st_mtime)
        (fixture.patches / "0001-edit-b.patch").write_text(
            EDIT_B.replace("int b2 = 21;", "int b2 = 22;"), encoding="utf-8")
        patches.write_patched(fixture.upstream, fixture.output, fixture.patches)
        self.assertNotEqual(1, copy.stat().st_mtime)
        self.assertIn("int b2 = 22;", copy.read_text(encoding="utf-8"))

    def test_the_tool_prints_what_cmake_reads_and_names_a_skipped_patch(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        command = [sys.executable, str(ROOT / "tools/llama_cpp_patches.py"),
                   "--patches", str(fixture.patches), "apply",
                   "--upstream", str(fixture.upstream), "--output", str(fixture.output)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual((0, SOURCE + "\n", ""),
                         (result.returncode, result.stdout, result.stderr))
        (fixture.upstream / SOURCE).write_text("int z;\n", encoding="utf-8")
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual((0, "\n"), (result.returncode, result.stdout))
        self.assertIn("skipped 0001-edit-b.patch", result.stderr)
        result = subprocess.run(command + ["--strict"], capture_output=True, text=True)
        self.assertEqual(1, result.returncode)
        self.assertIn("0001-edit-b.patch", result.stderr)
        fixture.series[0]["tracking"] = "none"
        fixture.write_series()
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(1, result.returncode, "a malformed series is never skipped")

    def test_a_bundle_library_without_its_marker_is_reported(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        fixture.series[0]["android_markers"] = [{"library": "libthing.so", "text": "b2 marker"}]
        fixture.write_series()
        # The check reads the bundle only, so it also catches a patch that the
        # build skipped.
        bundle = fixture.output
        bundle.mkdir()
        self.assertEqual([], patches.android_marker_errors(bundle, fixture.patches))
        (bundle / "libthing.so").write_bytes(b"\x7fELF without it")
        self.assertEqual(
            ["libthing.so: built without 0001-edit-b.patch (no 'b2 marker')"],
            patches.android_marker_errors(bundle, fixture.patches))
        (bundle / "libthing.so").write_bytes(b"\x7fELF b2 marker\x00")
        self.assertEqual([], patches.android_marker_errors(bundle, fixture.patches))

    def test_a_patch_whose_upstream_fix_is_present_is_retired_everywhere(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B, "0002_edit_d": EDIT_D})
        fixture.series[0]["upstream_fix"] = "int b = 200;\n"
        fixture.write_series()
        bundle = fixture.output
        bundle.mkdir()
        (bundle / "libthing.so").write_bytes(b"\x7fELF marker 0002-edit-d.patch\x00")
        self.assertEqual(
            "int a = 1;\nint b = 20;\nint b2 = 21;\nint c = 3;\nint d = 40;\n",
            fixture.apply()[SOURCE], "the fix is absent, so the patch applies")
        self.assertEqual(["libthing.so: built without 0001-edit-b.patch (no 'marker "
                          "0001-edit-b.patch')"],
                         patches.android_marker_errors(bundle, fixture.patches, fixture.upstream))
        (fixture.upstream / SOURCE).write_text(
            ORIGINAL.replace("int b = 2;", "int b = 200;"), encoding="utf-8")
        # The retired hunk would not fit either; it must not be reported as skipped.
        self.assertEqual(
            ({SOURCE: "int a = 1;\nint b = 200;\nint c = 3;\nint d = 40;\n"}, []),
            patches.apply_available(fixture.upstream, fixture.patches))
        self.assertEqual(["0002-edit-d.patch"],
                         [entry["file"] for entry in patches.manifest_entries(
                             fixture.patches, fixture.upstream)])
        self.assertEqual([], patches.android_marker_errors(
            bundle, fixture.patches, fixture.upstream))
        (fixture.upstream / SOURCE).unlink()
        self.assertEqual(["0001-edit-b.patch", "0002-edit-d.patch"],
                         [entry["file"] for entry in patches.required_series(
                             fixture.upstream, fixture.patches)],
                         "a missing source never retires a patch")

    def test_the_manifest_names_each_patch_and_its_digest(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        self.assertEqual(
            [{"file": "0001-edit-b.patch",
              "sha256": hashlib.sha256(EDIT_B.encode()).hexdigest(),
              "tracking": "https://example.invalid/issue"}],
            patches.manifest_entries(fixture.patches, fixture.upstream))

    def test_the_manifest_command_reads_the_given_upstream_not_the_submodule(self) -> None:
        fixture = self.fixture(**{"0001_edit_b": EDIT_B})
        fixture.series[0]["upstream_fix"] = "int b = 200;\n"
        fixture.write_series()
        (fixture.upstream / SOURCE).write_text("int b = 200;\n", encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools/llama_cpp_patches.py"),
             "--patches", str(fixture.patches), "manifest",
             "--upstream", str(fixture.upstream)], capture_output=True, text=True)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual([], json.loads(result.stdout))


class CarriedSeriesTests(unittest.TestCase):
    def test_the_series_is_well_formed(self) -> None:
        for entry in patches.load_series():
            patches.parse_patch(entry["file"], (patches.PATCHES_DIR / entry["file"]).read_text(
                encoding="utf-8"))

    def test_the_build_applies_the_series_after_adding_llama_cpp(self) -> None:
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        added = cmake.index("add_subdirectory(third_party/llama.cpp)")
        applied = cmake.index("llamadart_apply_llama_cpp_patches()")
        self.assertLess(added, applied)
        self.assertLess(applied, cmake.index("add_library(llamadart_lib SHARED"))

    @unittest.skipUnless((UPSTREAM / "CMakeLists.txt").is_file(),
                         "third_party/llama.cpp is not checked out")
    def test_f16_accumulation_patches_apply_only_to_the_exact_source_and_preserve_upstream(
            self) -> None:
        for name, marker, context in (
                ("0005-arm-f16-dot-f32-accumulation.patch",
                 "llamadart F16 dot F32 accumulation", "void ggml_vec_dot_f16("),
                ("0006-arm-f16-gemm-f32-accumulation.patch",
                 "llamadart F16 GEMM F32 accumulation", "        D Cv[RN][RM] = {};"),
                ("0008-arm-fp16-unhinted-f16-matmul-route.patch",
                 "llamadart F16 matmul route", "static void ggml_compute_forward_mul_mat_one_chunk("),
                ("0009-arm-fp16-fa-kq-f16-dot.patch",
                 "llamadart F16 K.Q route",
                 "ggml_type         const k_vec_dot_type = ggml_get_type_traits_cpu(k->type)")):
            with self.subTest(patch=name):
                self.check_exact_source_patch(name, marker, context)

    @unittest.skipUnless((UPSTREAM / "CMakeLists.txt").is_file(),
                         "third_party/llama.cpp is not checked out")
    def test_kleidiai_guard_applies_only_to_the_exact_source_and_retires_when_fixed(self) -> None:
        self.check_exact_source_patch(
            "0011-kleidiai-f16-reject-4d-batch.patch", "llamadart KleidiAI F16 4D guard",
            "std::array<ggml_kleidiai_kernels *, GGML_KLEIDIAI_MAX_KERNEL_SLOTS> kernel_chain;",
            upstream_fix="    // Synthetic upstream 4-D F16 matmul fix.")

    @unittest.skipUnless((UPSTREAM / "CMakeLists.txt").is_file(),
                         "third_party/llama.cpp is not checked out")
    def test_ngram_cache_log_redaction_applies_only_to_the_exact_source(self) -> None:
        self.check_exact_source_patch(
            "0012-ngram-cache-log-path-redaction.patch", "<ngram-cache-path>",
            "common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);")

    @unittest.skipUnless((UPSTREAM / "CMakeLists.txt").is_file(),
                         "third_party/llama.cpp is not checked out")
    def test_auto_fa_kv_layout_patch_applies_and_retires_when_fixed(self) -> None:
        name = "0014-auto-fa-recreate-kv-cache.patch"
        marker = "flash attention disabled, recreating the memory with transposed V"
        context = "resolve_fused_ops(mctx.get(), n_seqs);"
        entry = next(entry for entry in patches.load_series() if entry["file"] == name)
        patch_text = (patches.PATCHES_DIR / name).read_text(encoding="utf-8")
        parsed = patches.parse_patch(name, patch_text)
        original = (UPSTREAM / parsed.path).read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory)
            source = fixture / "upstream" / parsed.path
            source.parent.mkdir(parents=True)
            source.write_text(original, encoding="utf-8")
            patch_dir = fixture / "patches"
            patch_dir.mkdir()
            (patch_dir / name).write_text(patch_text, encoding="utf-8")
            (patch_dir / "series.json").write_text(
                json.dumps({"patches": [entry]}), encoding="utf-8")
            result = patches.apply_series(fixture / "upstream", patch_dir)
            self.assertEqual([parsed.path], list(result))
            self.assertNotIn(marker, original)
            self.assertIn(marker, result[parsed.path])
            self.assertEqual(original, source.read_text(encoding="utf-8"))
            bundle = fixture / "bundle"
            bundle.mkdir()
            (bundle / "libllama.so").write_bytes(b"unpatched")
            (bundle / "libllamadart.dylib").write_bytes(b"unpatched")
            self.assertIn(name, patches.android_marker_errors(
                bundle, patch_dir, fixture / "upstream")[0])
            self.assertIn(name, patches.apple_marker_errors(
                bundle, patch_dir, fixture / "upstream")[0])
            source.write_text(original.replace(context, "changed_" + context),
                              encoding="utf-8")
            rejected = source.read_text(encoding="utf-8")
            applied, skipped = patches.apply_available(fixture / "upstream", patch_dir)
            self.assertEqual({}, applied)
            self.assertEqual(1, len(skipped))
            self.assertIn(name, skipped[0])
            with self.assertRaises(patches.PatchError):
                patches.apply_series(fixture / "upstream", patch_dir)
            source.write_text(rejected + "\n" + entry["upstream_fix"] + "\n",
                              encoding="utf-8")
            self.assertEqual([], patches.required_series(fixture / "upstream", patch_dir))
            self.assertEqual(({}, []), patches.apply_available(fixture / "upstream", patch_dir))
            self.assertEqual([], patches.android_marker_errors(
                bundle, patch_dir, fixture / "upstream"))
            self.assertEqual([], patches.apple_marker_errors(
                bundle, patch_dir, fixture / "upstream"))
        self.assertEqual(original, (UPSTREAM / parsed.path).read_text(encoding="utf-8"))

    def check_exact_source_patch(
        self, name: str, marker: str, context: str, *, upstream_fix: str | None = None,
    ) -> None:
        entry = next(entry for entry in patches.load_series() if entry["file"] == name)
        patch_text = (patches.PATCHES_DIR / name).read_text(encoding="utf-8")
        parsed = patches.parse_patch(name, patch_text)
        original = (UPSTREAM / parsed.path).read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory)
            source = fixture / "upstream" / parsed.path
            source.parent.mkdir(parents=True)
            source.write_text(original, encoding="utf-8")
            patch_dir = fixture / "patches"
            patch_dir.mkdir()
            (patch_dir / name).write_text(patch_text, encoding="utf-8")
            (patch_dir / "series.json").write_text(
                json.dumps({"patches": [entry]}), encoding="utf-8")
            result = patches.apply_series(fixture / "upstream", patch_dir)
            self.assertEqual([parsed.path], list(result))
            self.assertNotIn(marker, original)
            self.assertIn(marker, result[parsed.path])
            self.assertEqual(original, source.read_text(encoding="utf-8"))
            source.write_text(original.replace(context, "changed_" + context),
                              encoding="utf-8")
            rejected = source.read_text(encoding="utf-8")
            applied, skipped = patches.apply_available(fixture / "upstream", patch_dir)
            self.assertEqual({}, applied)
            self.assertEqual(1, len(skipped))
            self.assertIn(name, skipped[0])
            with self.assertRaises(patches.PatchError):
                patches.apply_series(fixture / "upstream", patch_dir)
            self.assertEqual(rejected, source.read_text(encoding="utf-8"))
            if upstream_fix:
                entry["upstream_fix"] = upstream_fix
                (patch_dir / "series.json").write_text(
                    json.dumps({"patches": [entry]}), encoding="utf-8")
                bundle = fixture / "bundle"
                bundle.mkdir()
                (bundle / "libggml-cpu-android_armv8.0_1.so").write_bytes(b"unpatched")
                self.assertIn(name, patches.android_marker_errors(
                    bundle, patch_dir, fixture / "upstream", cpu_arch="arm64")[0])
                source.write_text(rejected + "\n" + upstream_fix + "\n", encoding="utf-8")
                self.assertEqual([], patches.required_series(fixture / "upstream", patch_dir))
                self.assertEqual(({}, []), patches.apply_available(fixture / "upstream", patch_dir))
                self.assertEqual([], patches.android_marker_errors(
                    bundle, patch_dir, fixture / "upstream", cpu_arch="arm64"))
        self.assertEqual(original, (UPSTREAM / parsed.path).read_text(encoding="utf-8"))

    @unittest.skipUnless((UPSTREAM / "CMakeLists.txt").is_file(),
                         "third_party/llama.cpp is not checked out")
    def test_the_required_text_of_each_carried_patch_is_upstream(self) -> None:
        for entry in patches.required_series(UPSTREAM):
            required = entry.get("required_text")
            if required is not None:
                self.assertIn(required["text"],
                              (UPSTREAM / required["path"]).read_text(encoding="utf-8"))

    @unittest.skipUnless((UPSTREAM / "CMakeLists.txt").is_file(),
                         "third_party/llama.cpp is not checked out")
    def test_the_series_applies_to_the_checked_out_llama_cpp(self) -> None:
        patched = patches.apply_series(UPSTREAM)
        for entry in patches.required_series(UPSTREAM):
            path = patches.parse_patch(entry["file"], (patches.PATCHES_DIR / entry["file"])
                                       .read_text(encoding="utf-8")).path
            original = (UPSTREAM / path).read_text(encoding="utf-8")
            for marker in entry.get("android_markers", []) + entry.get("apple_markers", []):
                # A marker tells a patched library from an unpatched one only
                # if the patch is what introduces it.
                self.assertNotIn(marker["text"], original, entry["file"])
                self.assertIn(marker["text"], patched[path], entry["file"])
        status = subprocess.run(
            ["git", "-C", str(UPSTREAM), "status", "--porcelain"],
            capture_output=True, text=True, check=True)
        self.assertEqual("", status.stdout, "applying must not modify the submodule")


if __name__ == "__main__":
    unittest.main()
