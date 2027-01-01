#!/usr/bin/env python3
"""Audit the non-SVE Android armv8.2 CPU artifact, including dispatched KleidiAI.

This is a bounded SVE/SME containment check, not a general ISA verifier or a
proof of runtime reachability. PR qualification runs the compiled selectors and
matmuls; release fingerprints bind the prequalified source. Real-device matmul
evidence is a separate qualification layer.
Source fingerprints deliberately fail closed on upstream changes: do not refresh
them without reviewing feature detection, every selector/table and its callers.
"""

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys


# Bind complete source subtree pairs, not independent hash sets: a new caller
# or a different KleidiAI combination invalidates the dispatch audit.
# Candidate audit evidence: docs/v070_android_isa_qualification.md,
# docs/v080_android_isa_qualification.md, docs/v090_android_isa_qualification.md,
# docs/v100_android_isa_qualification.md, docs/v110_android_isa_qualification.md
# docs/v111_android_isa_qualification.md, docs/v120_qualification.md and
# docs/v130_qualification.md.
V070_SOURCE_PAIR = (
    "b571df853210d243a83b1ec34a6936f147916f0369d792f8bb0d17f37fc7894b",
    "deb324dbcf8c952ec149433ab58cbed0b2ab2374a557f0a4eea575b2da761377",
)
V080_SOURCE_PAIR = (
    "0b14cd6eac9832e7e50cee546495581c0067e7bca5c0db1dee6c3f7c0f7cf1f3",
    "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
)
V090_SOURCE_PAIR = (
    "fead7601e3b35651ee62764c76f28b50ee564160b543ff79be6fcc81837216c4",
    "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
)
V100_SOURCE_PAIR = (
    "9eb33398797f3bba473032917ebe0cd017a67ff12eeaf3d88e4c2552bbfa94e1",
    "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
)
V110_SOURCE_PAIR = (
    "4556ff74f100cb77202657b26bcc77c715c7321b1a6a0f9f9ed6243f7f2eebd0",
    "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
)
V111_SOURCE_PAIR = (
    "551bc4bbfb58b9c587a2e573179709b2a52cb7a4b665db5687e7d7987e441c5a",
    "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
)
V120_SOURCE_PAIR = (
    "29e0d5655fc7a5d860d0675abe2e4a1c8cdc53e78494a9c6b645d03f8d66526e",
    "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
)
V130_SOURCE_PAIR = (
    "bef3908ecbbf24e2e5237caea84bf015db0106e9e2fd38f8282f97a084da3a1d",
    "fd5b9ca98d07b81671eca377c258da74e72173f92f3cab0acdf6c17ab870bd9d",
)
SOURCE_PAIRS = frozenset({
    V070_SOURCE_PAIR,  # llama.cpp v0.7.0 / KleidiAI v1.31.0
    V080_SOURCE_PAIR,  # llama.cpp v0.8.0 8642541b255bfb5dc39cd351a178be09013a55d6 / KleidiAI v1.32.0
    V090_SOURCE_PAIR,  # llama.cpp v0.9.0 cd959bae99ff4bed22bef2604f45241c09bbb8c8 / KleidiAI v1.32.0
    V100_SOURCE_PAIR,  # llama.cpp v1.0.0 b1b770d90d94cad9e9ea5b993bdbc383a522fb28 / KleidiAI v1.32.0
    V110_SOURCE_PAIR,  # llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44 / KleidiAI v1.32.0
    V111_SOURCE_PAIR,  # llama.cpp v1.1.1 1579b02545274244eb159d204218d8dfab37baf0 / KleidiAI v1.32.0
    V120_SOURCE_PAIR,  # llama.cpp v1.2.0 7b923e60af99239b876f33c192b736623ab573cf / KleidiAI v1.32.0
    V130_SOURCE_PAIR,  # llama.cpp v1.3.0 f1abd29bce8675f9c57a8d970e8a520b37f87b2a / KleidiAI v1.32.0
})

# Exact ELF STT_FUNC ranges; never allow by kai_* prefix or disassembly label.
# Assembly kernels have nested local labels, which are NOT function boundaries.
# Vector-length helpers are reached by the selected kernels' size/packing APIs.
DISPATCHED_FUNCTIONS = frozenset("""
kai_get_sme_vector_length_u8
kai_get_sve_vector_length_u8
kai_kernel_lhs_pack_f32p2vlx1_f32_sme
kai_kernel_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme2_mopa
kai_kernel_matmul_clamp_f32_f16p1vlx2_qsi4c32p4vlx2_1vlx4vl_sme2_mopa
kai_kernel_matmul_clamp_f32_f32_f32p2vlx1b_1x16vl_sme2_mla
kai_kernel_matmul_clamp_f32_f32p2vlx1_f32p2vlx1b_2vlx2vl_sme_mopa
kai_kernel_matmul_clamp_f32_f32p2vlx1_f32p2vlx1biasf32_sme2_mopa
kai_kernel_matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme2_mopa
kai_kernel_matmul_clamp_f32_qai8dxp1vlx4_qsi8cxp4vlx4_1vlx4vl_sme_mopa
kai_kernel_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4vlx4_1x4vl_sme2_dot
kai_kernel_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4vlx4_1x4vl_sme_dot
kai_kernel_matmul_clamp_f32_qsi8d32p1x8_qsi4c32p8x8_1x8_sve_dotprod
kai_kernel_matmul_clamp_f32_qsi8d32p4x8_qsi4c32p8x8_16x8_sve_i8mm
kai_kernel_rhs_pack_nxk_f32p2vlx1biasf32_f32_f32_sme
kai_run_lhs_pack_bf16p2vlx2_f32_sme
kai_run_matmul_clamp_f32_qsi8d32p1x4_qsi4c32p4vlx4_1x4vl_sme2_sdot
kai_run_rhs_pack_kxn_bf16p2vlx2b_f32_x32_sme
""".split())

# KleidiAI 1.31 moves BF16 packing into a sized assembly function. The two
# Q4_K kernels are reachable only through the SME2 + FP16 table. Do not grant
# these exceptions to older source pairs or accept older ranges for v0.7.0.
DISPATCHED_FUNCTIONS_V070 = (DISPATCHED_FUNCTIONS - {
    "kai_run_lhs_pack_bf16p2vlx2_f32_sme",
}) | frozenset("""
kai_kernel_lhs_pack_bf16p2vlx2_f32_sme
kai_kernel_matmul_clamp_f32_f16p4vsx2_qai4c32p16vsx4s1s0sf16_4vsx16vs_sme2_mopa
kai_kernel_matmul_clamp_f32_qsi8d32p1x4_qai4c32p16vsx4s1s0sf16_1x16vs_sme2_dot
""".split())

# KleidiAI v1.32.0 adds a Q8_0 table entry reachable only with runtime SVE256,
# SVE I8MM and DOTPROD. v0.9.0 keeps KleidiAI and its ggml callers unchanged, so
# the reviewed v0.8.0 through v1.3.0 pairs grant these two kernels.
DISPATCHED_FUNCTIONS_V080 = DISPATCHED_FUNCTIONS_V070 | frozenset("""
kai_kernel_matmul_clamp_f32_qai8dxp1x8_qsi8cxp8x8_1x8_sve_dot
kai_kernel_matmul_clamp_f32_qai8dxp4x8sf32_qsi8cxp4vsx8sf32bf32_16x4vs_sve_i8mm
""".split())

PAIR_FUNCTIONS = {
    V070_SOURCE_PAIR: DISPATCHED_FUNCTIONS_V070,
    V080_SOURCE_PAIR: DISPATCHED_FUNCTIONS_V080,
    V090_SOURCE_PAIR: DISPATCHED_FUNCTIONS_V080,
    V100_SOURCE_PAIR: DISPATCHED_FUNCTIONS_V080,
    V110_SOURCE_PAIR: DISPATCHED_FUNCTIONS_V080,
    V111_SOURCE_PAIR: DISPATCHED_FUNCTIONS_V080,
    V120_SOURCE_PAIR: DISPATCHED_FUNCTIONS_V080,
    V130_SOURCE_PAIR: DISPATCHED_FUNCTIONS_V080,
}

SCALABLE_REG = re.compile(r"\b(?:z\d+|p\d+|pn\d+|za\d*[hv]?|zt\d+)\b")
SCALABLE_SCALAR = re.compile(
    r"^(?:add(?:s?v|s?p)l|rd(?:s?v)l|cnts?[bhwd]|(?:sq|uq)?(?:inc|dec)[bhwd]|"
    r"setffr|smstart|smstop)$"
)
SYMBOL = re.compile(
    r"\s*\d+:\s+([0-9a-fA-F]+)\s+(\d+)\s+FUNC\s+\S+\s+\S+\s+(\S+)\s+(\S+)"
)
INSTRUCTION = re.compile(r"\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{8})\s+(.+)")


def tree_digest(root):
    root = Path(root)
    paths = sorted(path for path in root.rglob("*") if path.is_file())
    if not paths:
        raise ValueError(f"Missing or empty audited source tree: {root}")
    digest = hashlib.sha256()
    for path in paths:
        if path.is_symlink():
            raise ValueError(f"Symlink in audited source tree: {path}")
        name = path.relative_to(root).as_posix().encode()
        data = path.read_bytes()
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def validate_sources(llama_source, kleidiai_source):
    actual = (tree_digest(Path(llama_source) / "ggml/src"),
              tree_digest(Path(kleidiai_source) / "kai"))
    if actual not in SOURCE_PAIRS:
        raise ValueError(
            f"Unaudited ggml/src + kai source fingerprint pair {actual}; "
            "review dispatch before updating policy")
    return PAIR_FUNCTIONS.get(actual, DISPATCHED_FUNCTIONS)


def function_ranges(symbol_text):
    result = []
    for line in symbol_text.splitlines():
        match = SYMBOL.fullmatch(line)
        if match and match[3] != "UND" and int(match[2]) > 0:
            start, size = int(match[1], 16), int(match[2])
            if start % 4 or size % 4:
                raise ValueError(f"Unaligned AArch64 function: {match[4]}")
            result.append((start, start + size, match[4]))
    if not result:
        raise ValueError("No defined, sized ELF function symbols")
    return result


def is_scalable(word, instruction):
    # Arm's SVE major encoding group catches all SVE forms, including scalar
    # operands and aliases. SME also occupies other groups, so inspect its
    # registers and streaming-mode/vector-length scalar instructions below.
    return ((word & 0x1E000000) == 0x04000000 or
            bool(SCALABLE_REG.search(instruction.split("//", 1)[0])) or
            bool(SCALABLE_SCALAR.fullmatch(instruction.split()[0])))


def validate_disassembly(symbol_text, disassembly, allowed=DISPATCHED_FUNCTIONS):
    if "file format elf64-littleaarch64" not in disassembly:
        raise ValueError("Expected an AArch64 ELF artifact")
    ranges = function_ranges(symbol_text)
    missing = allowed - {name for _, _, name in ranges}
    if missing:
        raise ValueError("Missing audited optimized functions: " + ", ".join(sorted(missing)))
    seen_addresses = set()
    advanced = {}
    failures = []
    for line in disassembly.splitlines():
        match = INSTRUCTION.fullmatch(line)
        if not match:
            # Do not silently ignore changed tool formatting or undecoded data.
            if re.match(r"\s*[0-9a-fA-F]+:", line):
                raise ValueError(f"Unparsed instruction: {line.strip()}")
            continue
        address, word = int(match[1], 16), int(match[2], 16)
        instruction = match[3].strip()
        if address in seen_addresses or address % 4:
            raise ValueError(f"Duplicate or unaligned instruction address: {address:x}")
        seen_addresses.add(address)
        if "<unknown>" in instruction or instruction.startswith("."):
            raise ValueError(f"Undecoded instruction at {address:x}: {instruction}")
        if not is_scalable(word, instruction):
            continue
        owners = [name for start, end, name in ranges if start <= address < end]
        if len(owners) != 1 or owners[0] not in allowed:
            failures.append(f"0x{address:x}: {instruction} ({', '.join(owners) or 'no sized function'})")
        else:
            advanced[owners[0]] = advanced.get(owners[0], 0) + 1
    if not seen_addresses:
        raise ValueError("Empty disassembly")
    if failures:
        raise ValueError("SVE/SME escaped audited dispatch ranges:\n" + "\n".join(failures[:20]))
    if allowed - advanced.keys():
        raise ValueError("Audited optimized function lost its scalable instructions: " +
                         ", ".join(sorted(allowed - advanced.keys())))
    return len(seen_addresses), sum(advanced.values()), len(advanced)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objdump", required=True)
    parser.add_argument("--readelf", required=True)
    parser.add_argument("--llama-source", required=True, type=Path)
    parser.add_argument("--kleidiai-source", required=True, type=Path)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    try:
        symbols = subprocess.check_output([args.readelf, "--dyn-syms", "--wide", str(args.library)], text=True)
        # Decode extensions rather than letting objdump hide them as <unknown>.
        disassembly = subprocess.check_output([
            args.objdump, "-d", "--mattr=+v9.4a,+sve,+sve2,+sme,+sme2,+mte,+fp16fml", str(args.library)
        ], text=True)
        has_scalable = any(
            is_scalable(int(match[2], 16), match[3].strip())
            for line in disassembly.splitlines()
            if (match := INSTRUCTION.fullmatch(line))
        )
        allowed = validate_sources(args.llama_source, args.kleidiai_source) if has_scalable else frozenset()
        total, scalable, functions = validate_disassembly(symbols, disassembly, allowed)
        print(f"PASS: {total} instructions; {scalable} SVE/SME instructions contained in {functions} exact audited functions")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Android CPU ISA audit failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
