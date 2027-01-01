import importlib.util
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock


SPEC = importlib.util.spec_from_file_location(
    "android_cpu_isa", Path(__file__).resolve().parents[1] / "tools/validate_android_cpu_isa.py"
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def symbol(name="audited", start=0x100, size=8):
    return f" 1: {start:016x} {size} FUNC GLOBAL DEFAULT 14 {name}"


def disassembly(body):
    return "test.so: file format elf64-littleaarch64\nDisassembly of section .text:\n" + body


class AndroidCpuIsaTest(unittest.TestCase):
    def check(self, symbols, body, allowed=frozenset({"audited"})):
        return audit.validate_disassembly(symbols, disassembly(body), allowed)

    def test_exact_function_range_contains_nested_assembly_labels(self):
        result = self.check(symbol(), "100: 04bf5020 rdvl x0, #1\n104 <local_label>:\n104: d65f03c0 ret")
        self.assertEqual(result, (2, 1, 1))

    def test_baseline_without_kleidiai_remains_strictly_valid(self):
        self.assertEqual(self.check(symbol("baseline"), "100: d65f03c0 ret", frozenset()), (1, 0, 0))

    def test_sve_in_baseline_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "escaped"):
            self.check(symbol() + "\n" + symbol("baseline", 0x200),
                       "100: 04bf5020 rdvl x0, #1\n200: 2518e3e0 ptrue p0.b")

    def test_kai_prefix_is_not_an_exception(self):
        with self.assertRaisesRegex(ValueError, "escaped"):
            self.check(symbol() + "\n" + symbol("kai_new_unreviewed", 0x200),
                       "100: 04bf5020 rdvl x0, #1\n200: 2518e3e0 ptrue p0.b")

    def test_range_end_is_exclusive(self):
        with self.assertRaisesRegex(ValueError, "no sized function"):
            self.check(symbol(), "108: 04bf5020 rdvl x0, #1")

    def test_ambiguous_overlapping_function_fails(self):
        with self.assertRaisesRegex(ValueError, "escaped"):
            self.check(symbol() + "\n" + symbol("baseline"), "100: 04bf5020 rdvl x0, #1")

    def test_missing_or_zero_sized_optimized_function_fails(self):
        for symbols in (symbol("baseline"), symbol("audited", size=0), ""):
            with self.subTest(symbols=symbols), self.assertRaises(ValueError):
                self.check(symbols, "100: 04bf5020 rdvl x0, #1")

    def test_optimized_kernel_cannot_disappear(self):
        with self.assertRaisesRegex(ValueError, "lost its scalable"):
            self.check(symbol(), "100: d65f03c0 ret")

    def test_empty_wrong_arch_unknown_or_malformed_disassembly_fails(self):
        for body in ("", "100: 00000000 <unknown>", "100: 00000000 .word 0", "100: rdvl x0, #1"):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.check(symbol(), body)
        with self.assertRaisesRegex(ValueError, "AArch64"):
            audit.validate_disassembly(symbol(), "file format elf64-x86-64")

    def test_scalable_forms_beyond_original_six_mnemonics(self):
        for instruction in ("smstart sm", "smstop", "rdsvl x0, #1", "cntd x0", "incw x0",
                            "addsvl x0, x0, #1", "fmopa za0.s, p0/m, p1/m, z0.s, z1.s",
                            "ldr z0, [x0]", "str p0, [x0]", "zero {za}"):
            with self.subTest(instruction=instruction):
                self.assertTrue(audit.is_scalable(0, instruction))
        self.assertTrue(audit.is_scalable(0x04000000, "future_sve_alias x0"))
        self.assertFalse(audit.is_scalable(0xD65F03C0, "ret"))

    def test_duplicate_instruction_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.check(symbol(), "100: 04bf5020 rdvl x0, #1\n100: d65f03c0 ret")

    def test_dispatch_or_probe_source_mutation_is_rejected(self):
        with mock.patch.object(audit, "tree_digest", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "Unaudited"):
                audit.validate_sources(Path("llama"), Path("kleidiai"))

    def test_tree_hash_binds_names_contents_and_new_callers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "probe.cpp"
            first.write_text("guarded")
            original = audit.tree_digest(root)
            first.write_text("bypassed")
            self.assertNotEqual(original, audit.tree_digest(root))
            first.write_text("guarded")
            first.rename(root / "caller.cpp")
            self.assertNotEqual(original, audit.tree_digest(root))
            (root / "probe.cpp").write_text("guarded")
            self.assertNotEqual(original, audit.tree_digest(root))

    def test_exact_reviewed_source_pairs_are_required(self):
        expected = frozenset({(
            "b571df853210d243a83b1ec34a6936f147916f0369d792f8bb0d17f37fc7894b",
            "deb324dbcf8c952ec149433ab58cbed0b2ab2374a557f0a4eea575b2da761377",
        ), (
            "0b14cd6eac9832e7e50cee546495581c0067e7bca5c0db1dee6c3f7c0f7cf1f3",
            "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
        ), (
            "fead7601e3b35651ee62764c76f28b50ee564160b543ff79be6fcc81837216c4",
            "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
        ), (
            "9eb33398797f3bba473032917ebe0cd017a67ff12eeaf3d88e4c2552bbfa94e1",
            "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
        ), (
            "4556ff74f100cb77202657b26bcc77c715c7321b1a6a0f9f9ed6243f7f2eebd0",
            "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
        ), (
            "551bc4bbfb58b9c587a2e573179709b2a52cb7a4b665db5687e7d7987e441c5a",
            "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
        ), (
            "29e0d5655fc7a5d860d0675abe2e4a1c8cdc53e78494a9c6b645d03f8d66526e",
            "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
        ), (
            "bef3908ecbbf24e2e5237caea84bf015db0106e9e2fd38f8282f97a084da3a1d",
            "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
        )})
        self.assertEqual(audit.SOURCE_PAIRS, expected)
        for ggml, kai in expected:
            with self.subTest(ggml=ggml):
                with mock.patch.object(audit, "tree_digest", side_effect=[ggml, kai]):
                    audit.validate_sources(Path("llama"), Path("kleidiai"))
                for actual in (("changed-ggml", kai), (ggml, "changed-kai")):
                    with mock.patch.object(audit, "tree_digest", side_effect=actual):
                        with self.assertRaisesRegex(ValueError, "Unaudited"):
                            audit.validate_sources(Path("llama"), Path("kleidiai"))

    def test_individually_known_but_unreviewed_pair_is_rejected(self):
        for ggml, kai in audit.SOURCE_PAIRS:
            for other_ggml, other_kai in audit.SOURCE_PAIRS:
                if (ggml, other_kai) in audit.SOURCE_PAIRS:
                    continue
                with self.subTest(ggml=ggml, kai=other_kai), \
                        mock.patch.object(audit, "tree_digest", side_effect=[ggml, other_kai]):
                    with self.assertRaisesRegex(ValueError, "Unaudited"):
                        audit.validate_sources(Path("llama"), Path("kleidiai"))

    def test_cli_binds_exact_function_ranges_to_the_reviewed_source_pair(self):
        args = ["audit", "--objdump", "objdump", "--readelf", "readelf",
                "--llama-source", "llama", "--kleidiai-source", "kleidiai", "test.so"]
        allowed_by_pair = {audit.V070_SOURCE_PAIR: audit.DISPATCHED_FUNCTIONS_V070,
                           audit.V080_SOURCE_PAIR: audit.DISPATCHED_FUNCTIONS_V080,
                           audit.V090_SOURCE_PAIR: audit.DISPATCHED_FUNCTIONS_V080,
                           audit.V100_SOURCE_PAIR: audit.DISPATCHED_FUNCTIONS_V080,
                           audit.V110_SOURCE_PAIR: audit.DISPATCHED_FUNCTIONS_V080,
                           audit.V111_SOURCE_PAIR: audit.DISPATCHED_FUNCTIONS_V080,
                           audit.V120_SOURCE_PAIR: audit.DISPATCHED_FUNCTIONS_V080,
                           audit.V130_SOURCE_PAIR: audit.DISPATCHED_FUNCTIONS_V080}
        for pair in audit.SOURCE_PAIRS:
            allowed = allowed_by_pair[pair]
            for artifact_ranges in (audit.DISPATCHED_FUNCTIONS, audit.DISPATCHED_FUNCTIONS_V070,
                                    audit.DISPATCHED_FUNCTIONS_V080):
                names = sorted(artifact_ranges)
                symbols = "\n".join(symbol(name, 0x100 + i * 8) for i, name in enumerate(names))
                body = "\n".join(f"{0x100 + i * 8:x}: 04bf5020 rdvl x0, #1" for i in range(len(names)))
                with self.subTest(pair=pair, functions=len(names)), mock.patch("sys.argv", args), \
                        mock.patch.object(audit.subprocess, "check_output", side_effect=[symbols, disassembly(body)]), \
                        mock.patch.object(audit, "tree_digest", side_effect=pair), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(audit.main(), 0 if artifact_ranges == allowed else 1)

    def test_v080_adds_only_the_runtime_gated_sve_q8_kernels(self):
        self.assertEqual(audit.DISPATCHED_FUNCTIONS_V080 - audit.DISPATCHED_FUNCTIONS_V070, {
            "kai_kernel_matmul_clamp_f32_qai8dxp1x8_qsi8cxp8x8_1x8_sve_dot",
            "kai_kernel_matmul_clamp_f32_qai8dxp4x8sf32_qsi8cxp4vsx8sf32bf32_16x4vs_sve_i8mm",
        })
        self.assertLess(audit.DISPATCHED_FUNCTIONS_V070, audit.DISPATCHED_FUNCTIONS_V080)

    def test_added_caller_or_mutated_kernel_invalidates_approved_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            ggml = base / "llama" / "ggml" / "src"
            kai = base / "kleidiai" / "kai"
            ggml.mkdir(parents=True)
            kai.mkdir(parents=True)
            (ggml / "selector.cpp").write_text("guarded")
            kernel = kai / "kernel.c"
            kernel.write_text("audited")
            pairs = frozenset({(audit.tree_digest(ggml), audit.tree_digest(kai))})
            with mock.patch.object(audit, "SOURCE_PAIRS", pairs):
                audit.validate_sources(base / "llama", base / "kleidiai")
                caller = ggml / "new_caller.cpp"
                caller.write_text("unguarded")
                with self.assertRaisesRegex(ValueError, "Unaudited"):
                    audit.validate_sources(base / "llama", base / "kleidiai")
                caller.unlink()
                kernel.write_text("mutated")
                with self.assertRaisesRegex(ValueError, "Unaudited"):
                    audit.validate_sources(base / "llama", base / "kleidiai")

    def test_missing_source_tree_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "empty"):
                audit.tree_digest(directory)

    def test_cli_legacy_baseline_does_not_require_kleidiai_source(self):
        args = ["audit", "--objdump", "objdump", "--readelf", "readelf",
                "--llama-source", "absent", "--kleidiai-source", "absent", "test.so"]
        outputs = [symbol("baseline"), disassembly("100: d65f03c0 ret")]
        with mock.patch("sys.argv", args), mock.patch.object(audit.subprocess, "check_output", side_effect=outputs), \
                mock.patch.object(audit, "validate_sources") as validate_sources, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(audit.main(), 0)
            validate_sources.assert_not_called()

    def test_cli_enables_fhm_decoding_without_granting_scalable_exceptions(self):
        args = ["audit", "--objdump", "objdump", "--readelf", "readelf",
                "--llama-source", "absent", "--kleidiai-source", "absent", "test.so"]

        def decode(command, **kwargs):
            if command[0] == "readelf":
                return symbol("ggml_vec_dot_f16", 0x132500)
            # NDK 28.2 emits these as <unknown> without explicit +fp16fml,
            # even with +v9.4a. These are the observed FHM instruction words.
            enabled = any("+fp16fml" in argument for argument in command)
            low = "fmlal v4.4s, v17.4h, v16.4h" if enabled else "<unknown>"
            high = "fmlal2 v7.4s, v17.4h, v16.4h" if enabled else "<unknown>"
            return disassembly(f"132500: 4e30ee24 {low}\n132504: 6e30ce27 {high}")

        with mock.patch("sys.argv", args), \
                mock.patch.object(audit.subprocess, "check_output", side_effect=decode), \
                mock.patch.object(audit, "validate_sources") as validate_sources, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(audit.main(), 0)
            validate_sources.assert_not_called()

    def test_cli_scalable_artifact_requires_dispatch_source_audit(self):
        args = ["audit", "--objdump", "objdump", "--readelf", "readelf",
                "--llama-source", "absent", "--kleidiai-source", "absent", "test.so"]
        outputs = [symbol(), disassembly("100: 04bf5020 rdvl x0, #1")]
        with mock.patch("sys.argv", args), mock.patch.object(audit.subprocess, "check_output", side_effect=outputs), \
                mock.patch.object(audit, "validate_sources", side_effect=ValueError("unaudited")) as validate_sources, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(audit.main(), 1)
            validate_sources.assert_called_once()


if __name__ == "__main__":
    unittest.main()
