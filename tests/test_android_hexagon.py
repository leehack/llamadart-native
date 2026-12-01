import io
import json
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


def elf(elf_class, machine, flags=0):
    data = bytearray(64)
    data[:6] = b"\x7fELF" + bytes((elf_class, 1))
    struct.pack_into("<HH", data, 16, 3, machine)
    struct.pack_into("<I", data, 36 if elf_class == 1 else 48, flags)
    return data


class AndroidHexagonTests(unittest.TestCase):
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
        (self.out / hexagon.HOST_LIBRARY).write_bytes(elf(2, 183) + b"libcdsprpc.so\0")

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

    def validate(self, out=None):
        with mock.patch.object(hexagon, "dynamic_tags", side_effect=lambda tool, path: self.dependencies[path.name]), \
             mock.patch.object(hexagon, "check_android_note"):
            hexagon.validate(out or self.out, Path("readelf"), self.variants, self.symbols,
                             lambda tool, path: ({"htp_iface_skel_handle_invoke"}, set()))

    def refresh_manifest(self):
        (self.out / hexagon.MANIFEST).write_text(json.dumps(hexagon.asset_manifest(self.out)))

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

    def test_rejects_r29_ndk_even_when_sdk_is_installed(self):
        ndk = self.root / "ndk"
        ndk.mkdir()
        (ndk / "source.properties").write_text("Pkg.Revision = 29.0.14206865\n")
        with self.assertRaisesRegex(ValueError, "NDK r28c"):
            hexagon.cache_vars(ndk, {})
