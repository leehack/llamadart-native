#!/usr/bin/env python3
"""Validate that a native library exports required C symbols."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import re
import subprocess
import sys
from pathlib import Path


DEFAULT_REQUIRED_SYMBOLS = [
    "llama_dart_build_identity",
    "llama_dart_openvino_api_version",
    "llama_dart_openvino_probe",
    "llama_dart_openvino_open",
    "llama_dart_file_sha256_api_version",
    "llama_dart_file_sha256",
    "llama_dart_last_error",
    "llama_dart_clear_last_error",
    "llama_dart_gpu_device_lost",
    "llama_dart_vulkan_get_device_count",
    "llama_dart_vulkan_get_device_info",
    "llama_dart_owner_api_version",
    "llama_dart_owner_create",
    "llama_dart_owner_activate",
    "llama_dart_owner_abandon",
    "llama_dart_owner_release",
    "llama_dart_owner_count",
    "llama_dart_owner_track",
    "llama_dart_owner_untrack",
    "llama_dart_owner_model_load_from_file",
    "llama_dart_owner_model_load_from_fd",
    "llama_dart_owner_init_from_model",
    "llama_dart_owner_mtmd_init_from_file",
    "llama_dart_exit_track",
    "llama_dart_exit_untrack",
    "llama_dart_exit_free",
    "llama_dart_exit_tracked_count",
    "llama_dart_exit_call_begin",
    "llama_dart_exit_call_end",
    "llama_dart_exit_set_wait_ms",
    "llama_dart_exit_teardown",
    "llama_dart_model_load_from_file",
    "llama_dart_model_load_from_fd",
    "llama_dart_model_fd_api_version",
    "llama_dart_init_from_model",
    "llama_dart_threadpool_api_version",
    "llama_dart_context_attach_threadpool",
    "llama_dart_mtmd_init_from_file",
    "llama_dart_mtmd_supports_image_token_limit",
    "llama_dart_mtmd_supports_image_token_budget",
    "llama_dart_image_token_budget_api_version",
    "llama_dart_fit_api_version",
    "llama_dart_fit_params",
    "llama_dart_decode",
    "llama_dart_process",
    "llama_dart_batch_ext_init",
    "llama_dart_encode",
    "llama_dart_synchronize",
    "llama_dart_sampler_sample",
    "llama_dart_sampler_accept",
    "llama_dart_sampler_init_grammar_lazy_patterns",
    "llama_dart_sampler_init_grammar_top_k",
    "llama_dart_sampler_init_grammar_top_k_p",
    "llama_dart_sampler_init_grammar_lazy_top_k_p",
    "llama_dart_sampler_init_dry",
    "llama_dart_sampler_init_reasoning_budget",
    "llama_dart_sampler_init_reasoning_budget_multi",
    "llama_dart_tokenize",
    "llama_dart_token_to_piece",
    "llama_dart_model_get_eog_tokens",
    "llama_dart_model_decision_label_count",
    "llama_dart_model_decision_label",
    "llama_dart_batch_ext_set_pool_span",
    "llama_dart_batch_ext_set_pool_span_type",
    "llama_dart_context_n_spans_max",
    "llama_dart_get_pool_span_score",
    "llama_dart_memory_clear",
    "llama_dart_state_save_file",
    "llama_dart_state_load_file",
    "llama_dart_state_seq_get_size_ext",
    "llama_dart_state_seq_get_data_ext",
    "llama_dart_state_seq_set_data_ext",
    "llama_dart_adapter_lora_init",
    "llama_dart_set_control_vectors",
    "llama_dart_control_vector_api_version",
    "llama_dart_mtmd_bitmap_init_from_audio",
    "llama_dart_mtmd_bitmap_init_from_buf",
    "llama_dart_mtmd_bitmap_init_from_file",
    "llama_dart_mtmd_tokenize",
    "llama_dart_mtmd_encode_chunk",
    "llama_dart_mtmd_helper_eval_chunks",
    "llama_dart_mtmd_helper_eval_chunk_single",
    "llama_dart_mtmd_helper_decode_image_chunk",
    "llama_dart_ggml_backend_sched_graph_compute",
    "llama_dart_ggml_backend_dev_init",
    "llama_dart_ggml_backend_dev_memory",
    "llama_dart_ggml_backend_dev_get_props",
    "llama_dart_gpu_device_count",
    "llama_dart_gpu_device_get_info",
    "llama_dart_ggml_backend_alloc_ctx_tensors",
    "llama_dart_ggml_backend_tensor_set",
    "llama_dart_ggml_backend_tensor_get",
    "llama_dart_ggml_backend_sched_alloc_graph",
    "llama_dart_ggml_backend_sched_synchronize",
    "llama_dart_tts_api_version",
    "llama_dart_tts_request_default",
    "llama_dart_tts_get_info",
    "llama_dart_tts_init",
    "llama_dart_tts_free",
    "llama_dart_tts_start",
    "llama_dart_tts_step",
    "llama_dart_tts_cancel",
    "llama_dart_tts_set_cancel_flag",
    "llama_dart_tts_eval_callback",
    "llama_dart_tts_reset",
    "llama_dart_tts_get_output_info",
    "llama_dart_tts_read_pcm",
    "llama_dart_tts_last_error",
    "llama_dart_tts_supported_model_types",
    "llama_dart_tts_get_info_ext",
    "llama_dart_tts_get_info_for_context",
    "llama_dart_tts_init_ext",
    "llama_dart_tts_start_with_voice",
    "llama_dart_tts_start_streaming",
    "llama_dart_tts_get_voice_count",
    "llama_dart_tts_get_voice_name",
    "llama_dart_video_api_version",
    "llama_dart_video_params_default",
    "llama_dart_video_get_support",
    "llama_dart_video_open",
    "llama_dart_video_get_info",
    "llama_dart_video_step",
    "llama_dart_video_take_bitmap",
    "llama_dart_video_cancel",
    "llama_dart_video_set_cancel_flag",
    "llama_dart_video_last_error",
    "llama_dart_video_free",
    "llama_dart_asr_stream_api_version",
    "llama_dart_asr_stream_supported_modes",
    "llama_dart_asr_stream_params_default",
    "llama_dart_asr_stream_get_info",
    "llama_dart_asr_stream_init",
    "llama_dart_asr_stream_free",
    "llama_dart_asr_stream_push",
    "llama_dart_asr_stream_finish",
    "llama_dart_asr_stream_step",
    "llama_dart_asr_stream_read_text",
    "llama_dart_asr_stream_cancel",
    "llama_dart_asr_stream_set_cancel_flag",
    "llama_dart_asr_stream_reset",
    "llama_dart_asr_stream_last_error",
    "llama_dart_diffusion_api_version",
    "llama_dart_diffusion_params_default",
    "llama_dart_diffusion_get_info",
    "llama_dart_diffusion_init",
    "llama_dart_diffusion_free",
    "llama_dart_diffusion_step",
    "llama_dart_diffusion_read_tokens",
    "llama_dart_diffusion_cancel",
    "llama_dart_diffusion_set_cancel_flag",
    "llama_dart_diffusion_last_error",
    "llama_dart_cancel_flag_abort_callback",
    "llama_dart_mtmd_eval_callback",
    "llama_dart_mtmd_encode_chunk_cancellable",
    "llama_dart_speculative_init",
    "llama_dart_speculative_init_ext",
    "llama_dart_speculative_free",
    "llama_dart_speculative_get_draft_context",
    "llama_dart_speculative_need_embd_nextn",
    "llama_dart_speculative_begin",
    "llama_dart_speculative_process_batch",
    "llama_dart_speculative_draft",
    "llama_dart_speculative_accept",
    "llama_dart_sampler_sample_and_accept_n",
]


# Obsolete families and the constant-false embedding query must not survive
# a partial consolidation. The meaningful next-token query remains required.
RETIRED_SPECULATIVE_SYMBOLS = [
    "llama_dart_mtp_init",
    "llama_dart_mtp_init_with_draft_model",
    "llama_dart_mtp_free",
    "llama_dart_mtp_get_draft_context",
    "llama_dart_mtp_begin",
    "llama_dart_mtp_process_batch",
    "llama_dart_mtp_draft",
    "llama_dart_mtp_accept",
    "llama_dart_ngram_simple_init",
    "llama_dart_ngram_free",
    "llama_dart_ngram_begin",
    "llama_dart_ngram_process_batch",
    "llama_dart_ngram_draft",
    "llama_dart_ngram_accept",
    "llama_dart_speculative_need_embd",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="Native library to inspect")
    parser.add_argument(
        "--format",
        choices=("readelf", "nm", "dumpbin"),
        required=True,
        help="Symbol tool output format",
    )
    parser.add_argument(
        "--tool",
        required=True,
        help="Symbol inspection executable, such as readelf, nm, or dumpbin",
    )
    parser.add_argument(
        "--symbol",
        action="append",
        dest="symbols",
        help="Required symbol. Defaults to the llamadart wrapper export set.",
    )
    parser.add_argument(
        "--forbid-import",
        action="append",
        dest="forbidden_imports",
        default=[],
        help=(
            "Symbol the library must not import. Supported for --format nm "
            "on Mach-O and --format readelf on ELF, and for "
            "single-architecture files."
        ),
    )
    parser.add_argument(
        "--imports-only",
        action="store_true",
        help=(
            "Check only --forbid-import, for a library that has none of the "
            "required exports, such as a llama.cpp library next to the wrapper."
        ),
    )
    return parser.parse_args()


_UNIVERSAL_MAGICS = (
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
    b"\xca\xfe\xba\xbf",
    b"\xbf\xba\xfe\xca",
)


def is_universal_binary(library: Path) -> bool:
    with library.open("rb") as file:
        return file.read(4) in _UNIVERSAL_MAGICS


def run_tool(args: argparse.Namespace) -> str:
    if not args.library.is_file():
        raise FileNotFoundError(f"Missing native library: {args.library}")

    command = {
        "readelf": [args.tool, "--dyn-syms", "--wide", str(args.library)],
        "nm": [args.tool, "-g", str(args.library)],
        "dumpbin": [args.tool, "/EXPORTS", str(args.library)],
    }[args.format]

    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return completed.stdout


def readelf_dynamic_symbols(output: str) -> Iterator[list[str]]:
    dynamic_table = True
    for line in output.splitlines():
        if line.startswith("Symbol table "):
            dynamic_table = "'.dynsym'" in line
            continue
        parts = line.split()
        if (not dynamic_table or len(parts) < 8
                or not parts[0].removesuffix(":").isdigit()):
            continue
        yield parts


def exported_symbols_from_readelf(output: str) -> set[str]:
    symbols: set[str] = set()
    for parts in readelf_dynamic_symbols(output):
        if (parts[6] == "UND" or parts[4] not in ("GLOBAL", "WEAK")
                or parts[5] not in ("DEFAULT", "PROTECTED")):
            continue
        name = parts[7].split("@", 1)[0]
        symbols.add(name)
    return symbols


def imported_symbols_from_readelf(output: str) -> set[str]:
    symbols: set[str] = set()
    for parts in readelf_dynamic_symbols(output):
        if parts[6] == "UND":
            symbols.add(parts[7].split("@", 1)[0])
    return symbols


def exported_symbols_from_nm(output: str) -> set[str]:
    symbols: set[str] = set()
    for line in output.splitlines():
        parts = line.split()
        if not parts:
            continue
        symbol = parts[-1]
        if len(parts) >= 2 and parts[-2].upper() == "U":
            continue
        symbols.add(symbol.removeprefix("_"))
    return symbols


def imported_symbols_from_nm(output: str) -> set[str]:
    symbols: set[str] = set()
    for line in output.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-2].upper() == "U":
            symbols.add(parts[-1].removeprefix("_"))
    return symbols


_DUMPBIN_EXPORT_RE = re.compile(
    r"^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)"
)


def exported_symbols_from_dumpbin(output: str) -> set[str]:
    symbols: set[str] = set()
    for line in output.splitlines():
        match = _DUMPBIN_EXPORT_RE.match(line)
        if match:
            symbols.add(match.group(1))
    return symbols


def main() -> int:
    args = parse_args()
    # nm names are read as Mach-O ones, without their leading underscore, so
    # an ELF import such as __cxa_atexit would never match.
    if args.forbidden_imports and args.format not in ("nm", "readelf"):
        print("--forbid-import requires --format nm or readelf", file=sys.stderr)
        return 2
    if args.imports_only and not args.forbidden_imports:
        print("--imports-only requires --forbid-import", file=sys.stderr)
        return 2
    # nm lists only the host architecture of a universal file, so the other
    # slices would go unchecked.
    if args.forbidden_imports and is_universal_binary(args.library):
        print(
            f"--forbid-import needs a single-architecture file: {args.library}",
            file=sys.stderr,
        )
        return 2
    output = run_tool(args)
    exported = {
        "readelf": exported_symbols_from_readelf,
        "nm": exported_symbols_from_nm,
        "dumpbin": exported_symbols_from_dumpbin,
    }[args.format](output)
    required = (
        [] if args.imports_only else args.symbols or DEFAULT_REQUIRED_SYMBOLS
    )
    missing = [symbol for symbol in required if symbol not in exported]
    if missing:
        print(f"Missing exports in {args.library}:", file=sys.stderr)
        for symbol in missing:
            print(f"  - {symbol}", file=sys.stderr)
        return 1

    retired = [] if args.imports_only else [
        symbol for symbol in RETIRED_SPECULATIVE_SYMBOLS if symbol in exported
    ]
    if retired:
        print(f"Retired speculative exports in {args.library}:", file=sys.stderr)
        for symbol in retired:
            print(f"  - {symbol}", file=sys.stderr)
        return 1

    imported = (
        imported_symbols_from_readelf(output)
        if args.format == "readelf"
        else imported_symbols_from_nm(output)
    )
    forbidden = [s for s in args.forbidden_imports if s in imported]
    if forbidden:
        print(f"Forbidden imports in {args.library}:", file=sys.stderr)
        for symbol in forbidden:
            print(f"  - {symbol}", file=sys.stderr)
        return 1

    print(
        f"Validated {len(required)} required export(s) in {args.library}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
