#!/usr/bin/env python3
"""Print the TTS model types a wrapper built against a llama.cpp checkout reports.

Reads the upstream headers instead of the CMake probes that gate the same
features, so a broken probe cannot make the expectation wrong with it
(llamadart-native#146).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MINIMUM_MASKS = (
    ((1, 1, 1), 0xFE),
    ((0, 9, 0), 0x3E),
    ((0, 8, 0), 0xE),
)

FEATURES = (
    ("SOPRANO", (("tools/mtmd/mtmd.h", r"^\s*MTMD_GEN_AUDIO_TYPE_SOPRANO\s*[,=]"),)),
    (
        "LFM3_AUDIO",
        (
            ("tools/mtmd/mtmd.h", r"^\s*MTMD_GEN_AUDIO_TYPE_LFM3A\s*[,=]"),
            ("tools/mtmd/mtmd-helper.h", r"\bmtmd_helper_gen_audio_next_is_text\b"),
            ("common/chat.h", r"\bcommon_chat_get_tts_prompt\b"),
        ),
    ),
    (
        "CHATTERBOX",
        (
            ("tools/mtmd/mtmd.h", r"^\s*MTMD_GEN_AUDIO_TYPE_CHATTERBOX\s*[,=]"),
            ("tools/mtmd/mtmd.h", r"\bmtmd_gen_audio_read_tensor\b"),
            ("tools/mtmd/mtmd.h", r"\bmtmd_gen_audio_get_voice\b"),
        ),
    ),
    (
        "POCKET_TTS",
        (
            ("tools/mtmd/mtmd.h", r"^\s*MTMD_GEN_AUDIO_TYPE_POCKETTTS\s*[,=]"),
            ("tools/mtmd/mtmd.h", r"\bmtmd_gen_audio_get_voice\b"),
        ),
    ),
    (
        "KOKORO",
        (
            ("tools/mtmd/mtmd.h", r"^\s*MTMD_GEN_AUDIO_TYPE_KOKORO\s*[,=]"),
            ("tools/mtmd/mtmd.h", r"\bmtmd_gen_audio_get_voice\b"),
            ("common/chat.h", r"\bcommon_chat_get_tts_prompt\b"),
        ),
    ),
    ("VOXCPM2", (("tools/mtmd/mtmd.h", r"^\s*MTMD_GEN_AUDIO_TYPE_VOXCPM2\s*[,=]"),)),
)


def model_type_values(wrapper_header: Path) -> dict[str, int]:
    return {
        name: int(value)
        for name, value in re.findall(
            r"LLAMA_DART_TTS_MODEL_TYPE_(\w+)\s*=\s*(\d+)", wrapper_header.read_text(encoding="utf-8")
        )
    }


def minimum_model_types(llama_cpp: Path, *, require_floor: bool) -> int:
    cmake = llama_cpp / "CMakeLists.txt"
    try:
        source = cmake.read_text(encoding="utf-8")
    except FileNotFoundError:
        if not require_floor:
            return 0
        raise SystemExit(f"{cmake}: cannot determine llama.cpp version") from None

    parts = []
    for part in ("MAJOR", "MINOR", "PATCH"):
        match = re.search(rf"^\s*set\s*\(\s*LLAMA_VERSION_{part}\s+(\d+)\s*\)", source, re.MULTILINE)
        if match is None:
            raise SystemExit(f"{cmake}: cannot determine llama.cpp version (missing {part})")
        parts.append(int(match[1]))
    version = tuple(parts)
    return next((mask for since, mask in MINIMUM_MASKS if version >= since), 0)


def expected_model_types(
    llama_cpp: Path, wrapper_header: Path, *, require_floor: bool = False,
) -> int:
    floor = minimum_model_types(llama_cpp, require_floor=require_floor)
    values = model_type_values(wrapper_header)
    mtmd = (llama_cpp / "tools/mtmd/mtmd.h").read_text(encoding="utf-8")
    # An anchor, so that a moved header cannot pass as "no optional types".
    if "MTMD_GEN_AUDIO_TYPE_QWEN3TTS" not in mtmd:
        raise SystemExit(f"{llama_cpp}: MTMD_GEN_AUDIO_TYPE_QWEN3TTS not found in mtmd.h")
    mask = 1 << values["QWEN3"]
    for name, needles in FEATURES:
        if all(
            re.search(pattern, (llama_cpp / header).read_text(encoding="utf-8"), re.MULTILINE)
            for header, pattern in needles
        ):
            mask |= 1 << values[name]
    if mask & floor != floor:
        raise SystemExit(f"{llama_cpp}: TTS model types 0x{mask:x} below the required floor 0x{floor:x}")
    return mask


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llama_cpp", nargs="?", type=Path, default=ROOT / "third_party/llama.cpp")
    parser.add_argument("--wrapper-header", type=Path, default=ROOT / "src/llama_dart_wrapper.h")
    parser.add_argument("--require-floor", action="store_true", help="Require llama.cpp version metadata")
    args = parser.parse_args(argv)
    mask = expected_model_types(args.llama_cpp, args.wrapper_header, require_floor=args.require_floor)
    print(f"0x{mask:x}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
