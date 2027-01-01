import io
import json
import os
import struct
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import android_hexagon as hexagon
import build
from android_elf_note import android_note, note_dump


def elf(elf_class, machine, flags=0):
    data = bytearray(64)
    data[:6] = b"\x7fELF" + bytes((elf_class, 1))
    struct.pack_into("<HH", data, 16, 3, machine)
    struct.pack_into("<I", data, 36 if elf_class == 1 else 48, flags)
    return data


class AndroidHexagonFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sdk = self.root / hexagon.SDK_VERSION
        self.variants = build.android_arm64_cpu_variant_libs()
        self.runtime_names = hexagon.CORE_LIBRARIES | set(self.variants)
        self.out = self.root / "bundle"
        self.out.mkdir()
        notice_files = {}
        for name in hexagon.NOTICE_FILES:
            notice = f"{name}\r\n\xff\r\n".encode("latin-1")
            path = self.sdk / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(notice)
            notice_files[name] = hexagon.digest(notice)
        patch = mock.patch.object(hexagon, "NOTICE_FILES", notice_files)
        patch.start()
        self.addCleanup(patch.stop)

        for name in self.runtime_names:
            (self.out / name).write_bytes(elf(2, 183))
        self.stamp = (
            b"llamadart-native-build/1;owner=0123;llama.cpp=1234;ggml=2345;patches=3456;"
            b"config=Release;compiler=Clang-21.0.0,Clang-21.0.0;"
            b"target=Android-aarch64-arm64-v8a;backends=cpu,"
        )
        identity = self.stamp + b"hexagon;options=1111\0"
        (self.out / hexagon.PRIMARY_LIBRARY).write_bytes(elf(2, 183) + identity)
        (self.out / hexagon.HOST_LIBRARY).write_bytes(elf(2, 183) + b"libcdsprpc.so\0" + identity)

        self.build = self.root / "build"
        self.dsp = self.build / "third_party/llama.cpp/ggml/src/ggml-hexagon"
        self.dsp.mkdir(parents=True)
        for name, flags in hexagon.SKELETONS.items():
            (self.dsp / name).write_bytes(elf(1, 164, flags))
        hexagon.stage_assets(self.build, self.out, self.sdk)
        self.symbols = {name: ({"ggml_backend_init", "ggml_backend_score"}, set())
                        for name in self.runtime_names}
        self.dependencies = {name: ({"libc.so"}, name) for name in self.runtime_names}
        self.dependencies[hexagon.HOST_LIBRARY] = ({"libc.so", "libggml-base.so"}, None)
        self.dependencies.update({name: (hexagon.DSP_LIBRARIES, name) for name in hexagon.SKELETONS})
        self.notes = {}
        self.extra_dynamic_tags = {}
        patcher = mock.patch.object(hexagon.subprocess, "run", side_effect=self.readelf)
        patcher.start()
        self.addCleanup(patcher.stop)

    def readelf(self, command, **kwargs):
        path = Path(command[-1])
        if command[1] == "-x":
            return mock.Mock(stdout=note_dump(self.notes.get(path, android_note())))
        if command[1] != "-dW":
            raise AssertionError(f"unexpected readelf command: {command[1:]}")
        needed, soname = self.dependencies[path.name]
        tags = [f"  0x0000000000000001 (NEEDED) Shared library: [{name}]" for name in sorted(needed)]
        if soname is not None:
            tags.append(f"  0x000000000000000e (SONAME) Library soname: [{soname}]")
        tags.extend(self.extra_dynamic_tags.get(path, []))
        return mock.Mock(stdout="\n".join(tags))

    def validate(self, out=None):
        hexagon.validate(out or self.out, Path("readelf"), self.variants, self.symbols,
                         lambda tool, path: ({"htp_iface_skel_handle_invoke"}, set()))

    def refresh_manifest(self):
        (self.out / hexagon.MANIFEST).write_text(json.dumps(hexagon.asset_manifest(self.out)))


class AndroidHexagonTests(AndroidHexagonFixture):
    def test_opt_in_archive_round_trips_with_exact_notices_and_assets(self):
        archive = self.root / "bundle.tar.gz"
        hexagon.pack_archive(self.out, archive, self.variants)
        extracted = self.root / "extracted"
        hexagon.unpack_archive(archive, extracted, self.variants)
        self.validate(extracted)
        self.assertEqual(
            (self.out / hexagon.NOTICES).read_bytes(), (extracted / hexagon.NOTICES).read_bytes()
        )

    def test_restaging_refreshes_skeletons_and_manifest(self):
        name = next(iter(hexagon.SKELETONS))
        skeleton = self.dsp / name
        skeleton.write_bytes(skeleton.read_bytes() + b"rebuilt")

        hexagon.stage_assets(self.build, self.out, self.sdk)

        self.assertEqual((self.out / hexagon.ASSET_DIR / name).read_bytes(), skeleton.read_bytes())
        self.validate()

    def test_rejects_skeleton_in_host_library_directory(self):
        name = next(iter(hexagon.SKELETONS))
        (self.out / hexagon.ASSET_DIR / name).rename(self.out / name)
        with self.assertRaisesRegex(ValueError, "bundle contents differ"):
            self.validate()

    def test_rejects_stale_skeleton(self):
        name = next(iter(hexagon.SKELETONS))
        (self.out / hexagon.ASSET_DIR / name).write_bytes(elf(1, 164, 0x75))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.validate()

        self.refresh_manifest()
        with self.assertRaisesRegex(ValueError, "expected Hexagon ELF32 with flags 0x73"):
            self.validate()

    def test_standalone_rejects_differently_built_host(self):
        host = self.out / hexagon.HOST_LIBRARY
        host.write_bytes(host.read_bytes().replace(b"options=1111", b"options=9999"))
        self.refresh_manifest()
        with self.assertRaisesRegex(ValueError, "host/candidate build identity mismatch: options"):
            self.validate()

    def test_rejects_non_aarch64_host(self):
        (self.out / hexagon.HOST_LIBRARY).write_bytes(elf(2, 62))
        self.refresh_manifest()
        with self.assertRaisesRegex(ValueError, "expected Android AArch64 ELF64"):
            self.validate()

    def test_checks_transitive_dependencies_in_core(self):
        self.dependencies["libggml-base.so"] = ({"libc++_shared.so"}, "libggml-base.so")
        with self.assertRaisesRegex(ValueError, "dependencies outside the Android runtime set"):
            self.validate()

    def test_requires_host_backend_init_export(self):
        self.symbols[hexagon.HOST_LIBRARY] = (set(), set())
        with self.assertRaisesRegex(ValueError, "missing backend initializer"):
            self.validate()

    def test_rejects_notice_mutation_even_with_updated_bundle_hash(self):
        path = self.out / hexagon.NOTICES
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
        self.refresh_manifest()
        with self.assertRaisesRegex(ValueError, "notice bytes differ"):
            self.validate()

    def test_rejects_extra_archive_entries(self):
        archive = self.root / "unexpected.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            member = tarfile.TarInfo("../wrong.so")
            member.size = 1
            tar.addfile(member, io.BytesIO(b"x"))
        with self.assertRaisesRegex(ValueError, "Unexpected Hexagon archive member"):
            hexagon.unpack_archive(archive, self.root / "extracted", self.variants)

    def test_rejects_modified_sdk_notice_at_build_time(self):
        name = next(iter(hexagon.NOTICE_FILES))
        (self.sdk / name).write_bytes(b"unexpected SDK notice")
        with self.assertRaisesRegex(ValueError, "notice differs from the pinned image"):
            hexagon.notices_bytes(self.sdk)

    def test_rejects_unexpected_skeleton_build_inventory(self):
        (self.dsp / "libggml-htp-v99.so").touch()
        with self.assertRaisesRegex(ValueError, "Unexpected Hexagon skeleton set"):
            hexagon.stage_assets(self.build, self.out, self.sdk)

    def test_rejects_unpinned_sdk_version(self):
        ndk = self.root / "ndk"
        ndk.mkdir()
        (ndk / "source.properties").write_text(f"Pkg.Revision = {hexagon.NDK_VERSION}\n")
        env = {"HEXAGON_SDK_ROOT": str(self.root / "other"), "HEXAGON_TOOLS_ROOT": str(self.sdk / hexagon.TOOLS_DIR)}
        with self.assertRaisesRegex(ValueError, "requires SDK"):
            hexagon.cache_vars(ndk, env)

    def test_requires_the_exact_r29_android_note(self):
        library = self.out / hexagon.HOST_LIBRARY
        expected = android_note()
        with mock.patch.object(hexagon.subprocess, "run") as run:
            run.return_value.stdout = note_dump(expected)
            hexagon.check_android_note(Path("readelf"), library)
            for offset in (20, 24, 27, 88, 96, 151):
                observed = bytearray(expected)
                observed[offset] ^= 1
                with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "API 28 and NDK r29"):
                    run.return_value.stdout = note_dump(observed)
                    hexagon.check_android_note(Path("readelf"), library)

    def test_rejects_forged_ndk_note_with_valid_prefixes(self):
        library = self.out / hexagon.HOST_LIBRARY
        expected = android_note()
        for observed in (expected[:96], android_note(b"r29", b"14206865-extra"),
                         expected + b"\0", expected * 2):
            with self.subTest(length=len(observed)), mock.patch.object(hexagon.subprocess, "run") as run:
                run.return_value.stdout = note_dump(observed)
                with self.assertRaisesRegex(ValueError, "API 28 and NDK r29"):
                    hexagon.check_android_note(Path("readelf"), library)

    def toolchain(self, revision):
        ndk = self.root / "ndk"
        ndk.mkdir()
        (ndk / "source.properties").write_text(f"Pkg.Revision = {revision}\n")
        tools = self.sdk / hexagon.TOOLS_DIR
        clang = tools / "Tools/bin/hexagon-clang"
        clang.parent.mkdir(parents=True, exist_ok=True)
        clang.touch()
        qaic = self.sdk / "ipc/fastrpc/qaic/bin/qaic"
        qaic.parent.mkdir(parents=True)
        return ndk, {"HEXAGON_SDK_ROOT": str(self.sdk), "HEXAGON_TOOLS_ROOT": str(tools)}, qaic

    def test_r29_contract_rejects_r28c_metadata(self):
        ndk, env, qaic = self.toolchain("28.2.13676358")
        qaic.touch()
        with self.assertRaisesRegex(ValueError, "requires Android NDK r29"):
            hexagon.cache_vars(ndk, env)

    def test_r29_contract_requires_qaic(self):
        ndk, env, qaic = self.toolchain("29.0.14206865")
        with self.assertRaisesRegex(ValueError, "QAIC"):
            hexagon.cache_vars(ndk, env)
        qaic.touch()
        self.assertEqual("ON", hexagon.cache_vars(ndk, env)["GGML_HEXAGON"])


class AndroidHexagonSidecarTests(AndroidHexagonFixture):
    def setUp(self):
        super().setUp()
        self.core = self.root / "core"
        self.core.mkdir()
        (self.core / hexagon.PRIMARY_LIBRARY).write_bytes(elf(2, 183) + self.stamp + b"vulkan;options=2222\0")
        (self.core / "libggml-base.so").write_bytes(elf(2, 183))
        host = self.out / hexagon.HOST_LIBRARY
        host.write_bytes(host.read_bytes() + b"startup rollback: dspqueue_close failed\0")
        self.refresh_manifest()
        self.symbols[hexagon.HOST_LIBRARY][1].add("ggml_example")
        self.symbols["libggml-base.so"][0].add("ggml_example")
        self.core_exports = {"ggml_example"}
        self.alignments = [0x4000, 0x10000]
        self.sidecar = self.root / "sidecar"
        self.archive = self.root / "sidecar.tar.gz"

    def read_symbols(self, tool, path):
        if path == self.core / "libggml-base.so":
            return self.core_exports, set()
        if path.name in hexagon.SKELETONS:
            return {"htp_iface_skel_handle_invoke"}, set()
        return self.symbols[path.name]

    def read_load_alignments(self, tool, path):
        return self.alignments

    def package(self, sidecar=None, archive=None):
        hexagon.package_sidecar(
            self.out, self.core, sidecar or self.sidecar, archive or self.archive, Path("readelf"),
            read_symbols=self.read_symbols, read_load_alignments=self.read_load_alignments,
        )

    def validate_pair(self, sidecar=None):
        hexagon.validate_sidecar(
            sidecar or self.sidecar, self.core, Path("readelf"),
            read_symbols=self.read_symbols, read_load_alignments=self.read_load_alignments,
        )

    def test_packages_only_sidecar_files_and_binds_shipped_core(self):
        self.package()
        extracted = self.root / "extracted"
        hexagon.unpack_sidecar_archive(self.archive, extracted)
        self.validate_pair(extracted)
        notices = (extracted / hexagon.NOTICES).read_bytes()
        self.assertIn(b"On 2026-12-01, the maintainer approved SDK use in hosted CI", notices)
        self.assertIn(
            b"On 2026-12-04, the maintainer approved publication of the Hexagon sidecar in v1.1.1"
            b" through the prepared release.",
            notices,
        )
        self.assertIn(
            b"On 2026-12-02, the maintainer approved publication of the Hexagon sidecar in v1.1.0-6.",
            notices,
        )
        with tarfile.open(self.archive) as tar:
            members = tar.getmembers()
            names = [hexagon.HOST_LIBRARY, "HEXAGON-NOTICES.txt", "hexagon-assets.json"]
            names.extend(f"assets/hexagon/{name}" for name in hexagon.SKELETONS)
            self.assertEqual(sorted(names), [member.name for member in members])
            for member in members:
                self.assertTrue(member.isfile())
                self.assertEqual((0, 0, 0, 0o644), (member.uid, member.gid, member.mtime, member.mode))

        manifest = json.loads((self.sidecar / hexagon.MANIFEST).read_text())
        core = self.core / "libllamadart.so"
        self.assertEqual(sorted(hexagon.validate_build_identity.identities(core)), manifest["owner_build_identity"])
        self.assertEqual(hexagon.digest(core.read_bytes()), manifest["files"]["libllamadart.so"])
        self.assertEqual(set(names) - {"hexagon-assets.json"} | {"libllamadart.so"}, manifest["files"].keys())

        os.utime(self.out / hexagon.HOST_LIBRARY, (10, 10))
        another = self.root / "another-name.tar.gz"
        self.package(self.root / "second-sidecar", another)
        self.assertEqual(self.archive.read_bytes(), another.read_bytes())

    def test_rejects_mismatched_core_build_identity_fields(self):
        primary = self.core / "libllamadart.so"
        original = primary.read_bytes()
        for before in (b"owner=0123", b"patches=3456"):
            with self.subTest(field=before):
                primary.write_bytes(original.replace(before, before + b"2"))
                with self.assertRaisesRegex(ValueError, "build identity.*" + before.split(b"=")[0].decode()):
                    self.package()
                self.assertFalse(self.archive.exists())

    def test_rejects_mixed_compiler_pair(self):
        primary = self.core / hexagon.PRIMARY_LIBRARY
        primary.write_bytes(primary.read_bytes().replace(b",Clang-21.0.0;", b",Clang-19.0.0;"))
        with self.assertRaisesRegex(ValueError, "candidate/core build identity mismatch: compiler"):
            self.package()
        self.assertFalse(self.archive.exists())

    def test_rejects_differently_built_host_even_with_refreshed_manifest(self):
        self.package()
        host = self.sidecar / hexagon.HOST_LIBRARY
        host.write_bytes(host.read_bytes().replace(b"owner=0123", b"owner=4321"))
        (self.sidecar / hexagon.MANIFEST).write_text(
            json.dumps(hexagon.sidecar_manifest(self.sidecar, self.core))
        )
        with self.assertRaisesRegex(ValueError, "host/core build identity mismatch: owner"):
            self.validate_pair()

    def test_rejects_host_from_a_different_candidate_configuration(self):
        host = self.out / hexagon.HOST_LIBRARY
        host.write_bytes(host.read_bytes().replace(b"options=1111", b"options=9999"))
        self.refresh_manifest()
        with self.assertRaisesRegex(ValueError, "host/candidate build identity mismatch: options"):
            self.package()
        self.assertFalse(self.archive.exists())

    def test_sidecar_rejects_old_notes_on_both_core_libraries(self):
        self.package()
        # Only the readelf note changes, so the manifest and build identities still match.
        for name in (hexagon.PRIMARY_LIBRARY, hexagon.GGML_BASE):
            path = self.core / name
            self.notes[path] = android_note(b"r28c", b"13676358")
            with self.subTest(name=name), self.assertRaisesRegex(
                ValueError, rf"{path.name}: expected Android API 28 and NDK r29"
            ):
                self.validate_pair()
            del self.notes[path]

    def test_packaging_rejects_old_note_on_candidate_wrapper(self):
        self.notes[self.out / hexagon.PRIMARY_LIBRARY] = android_note(b"r28c", b"13676358")
        with self.assertRaisesRegex(ValueError, "libllamadart.so: expected Android API 28 and NDK r29"):
            self.package()

    def test_sidecar_rejects_old_note_on_host(self):
        self.package()
        self.notes[self.sidecar / hexagon.HOST_LIBRARY] = android_note(b"r28c", b"13676358")
        with self.assertRaisesRegex(ValueError, "libggml-hexagon.so: expected Android API 28 and NDK r29"):
            self.validate_pair()

    def test_sidecar_rejects_android_relr_on_host(self):
        self.package()
        self.extra_dynamic_tags[self.sidecar / hexagon.HOST_LIBRARY] = [
            "  0x000000006fffe000 (ANDROID_RELR) 0x1000",
        ]
        with self.assertRaisesRegex(ValueError, "libggml-hexagon.so:.*ANDROID_RELR"):
            self.validate_pair()

    def test_checks_ggml_imports_against_core_exports(self):
        self.core_exports.clear()
        with self.assertRaisesRegex(ValueError, "unresolved ggml imports.*ggml_example"):
            self.package()

    def test_rejects_core_library_in_sidecar_directory_or_archive(self):
        self.package()
        primary = self.core / "libllamadart.so"
        (self.sidecar / primary.name).write_bytes(primary.read_bytes())
        with self.assertRaisesRegex(ValueError, "bundle contents differ"):
            self.validate_pair()
        with tarfile.open(self.archive, "w:gz") as tar:
            tar.add(primary, arcname=primary.name)
        with self.assertRaisesRegex(ValueError, "Unexpected Hexagon archive member"):
            hexagon.unpack_sidecar_archive(self.archive, self.root / "extracted")

    def test_sidecar_validation_rejects_hexagon_payload_added_to_core(self):
        self.package()
        (self.core / hexagon.HOST_LIBRARY).touch()
        with self.assertRaisesRegex(ValueError, "must exclude Hexagon"):
            self.validate_pair()

    def test_rejects_stale_core_digest_even_with_matching_identity(self):
        self.package()
        primary = self.core / "libllamadart.so"
        primary.write_bytes(primary.read_bytes() + b"relinked")
        with self.assertRaisesRegex(ValueError, "manifest identity or SHA-256"):
            self.validate_pair()

    def test_rejects_corrupt_skeleton_digest(self):
        self.package()
        path = self.sidecar / hexagon.MANIFEST
        manifest = json.loads(path.read_bytes())
        skeleton = hexagon.ASSET_DIR / next(iter(hexagon.SKELETONS))
        manifest["files"][skeleton.as_posix()] = "a" * 64
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "manifest identity or SHA-256"):
            self.validate_pair()

    def test_rejects_under_aligned_host(self):
        self.alignments = [0x4000, 0x1000]
        with self.assertRaisesRegex(ValueError, "LOAD alignments"):
            self.package()

    def test_rejects_host_dependency_on_candidate_runtime(self):
        self.dependencies[hexagon.HOST_LIBRARY][0].add("libggml.so")
        with self.assertRaisesRegex(ValueError, "dependencies outside the Android runtime set"):
            self.package()

    def test_rejects_hexagon_payload_in_core(self):
        for name in (hexagon.HOST_LIBRARY, "assets/hexagon/libggml-htp-v75.so"):
            path = self.core / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "must exclude Hexagon"):
                hexagon.validate_core_layout(self.core)
            path.unlink()

    def test_rejects_sidecar_symlink_on_disk_and_in_archive(self):
        self.package()
        host = self.sidecar / hexagon.HOST_LIBRARY
        host.unlink()
        host.symlink_to(self.out / hexagon.HOST_LIBRARY)
        with self.assertRaisesRegex(ValueError, "Unexpected link or special file"):
            self.validate_pair()
        with tarfile.open(self.archive, "w:gz") as tar:
            tar.add(host, arcname=host.name)
        with self.assertRaisesRegex(ValueError, "Unexpected Hexagon archive member"):
            hexagon.unpack_sidecar_archive(self.archive, self.root / "extracted")

    def test_rejects_host_missing_startup_rollback(self):
        host = self.out / hexagon.HOST_LIBRARY
        host.write_bytes(host.read_bytes().replace(b"startup rollback: dspqueue_close failed", b""))
        with self.assertRaisesRegex(ValueError, "0010-hexagon-startup-rollback"):
            self.package()

    def test_rejects_host_missing_fastrpc_soname(self):
        host = self.out / hexagon.HOST_LIBRARY
        host.write_bytes(host.read_bytes().replace(b"libcdsprpc.so\0", b""))
        with self.assertRaisesRegex(ValueError, "FastRPC soname"):
            self.package()

    def test_rejects_unexpected_dsp_dependency(self):
        name = next(iter(hexagon.SKELETONS))
        self.dependencies[name] = ({"libc.so", "libunavailable.so"}, name)
        with self.assertRaisesRegex(ValueError, "unexpected SONAME or DSP dependencies"):
            self.package()

    def test_rejects_missing_skeleton_export(self):
        symbols = self.read_symbols

        def no_skeleton_symbols(tool, path):
            return (set(), set()) if path.name in hexagon.SKELETONS else symbols(tool, path)

        self.read_symbols = no_skeleton_symbols
        with self.assertRaisesRegex(ValueError, "missing FastRPC skeleton export"):
            self.package()
