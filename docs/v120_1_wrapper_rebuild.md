# v1.2.0-1 wrapper rebuild

Wrapper rebuild for llama.cpp v1.2.0 at
`7b923e60af99239b876f33c192b736623ab573cf`. The upstream pin is unchanged, the
required export inventory stays at 133, and no struct, signature, or ABI
changes.

## Changes since v1.2.0

- Adds carried patch `0014-auto-fa-recreate-kv-cache.patch` for
  [#362](https://github.com/leehack/llamadart-native/issues/362), adapting
  [upstream #26460](https://github.com/ggml-org/llama.cpp/pull/26460)
  (`8f3abefc738d5bd2a69160ec861281716094ece5`, first published in nightly
  `b13516`) to `src/llama-context.cpp` alone without modifying headers.
- When `LLAMA_FLASH_ATTN_TYPE_AUTO` resolves to disabled during the initial
  constructor `sched_reserve()`, the empty memory module is recreated with
  `v_trans = 1` and logs
  `flash attention disabled, recreating the memory with transposed V`, avoiding
  the per-layer `ggml_cont(ggml_transpose(v))` fallback cost.
- `LLAMA_FLASH_ATTN_TYPE_AUTO` with a quantized V cache (for example `Q8_0`) is
  unchanged: `llama_init_from_model` promotes `flash_attn_type` to
  `LLAMA_FLASH_ATTN_TYPE_ENABLED` before constructing `llama_context`, so
  `resolve_fused_ops()` does not run the auto-disable path and no recreation
  occurs. `DISABLED` with quantized V still returns `nullptr`.

## State compatibility and side effects

- Serialized state/session/prompt-cache files written before this rebuild by an
  affected `AUTO`-fallback context store `v_trans = 0` and are rejected on
  restore with `incompatible V transposition`. State interoperability between
  explicit `DISABLED` and `AUTO`-fallback contexts is restored.
- For models with variable V head dimensions across layers, the transposed V
  layout pads V to the largest layer, matching explicit `DISABLED`.
- On the fallback path, the KV cache is allocated once for the probe graph and
  recreated once for inference, so the KV buffer size log lines appear twice.

## Retirement

`0014-auto-fa-recreate-kv-cache.patch` carries `upstream_fix`
`bool llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs)`
in `patches/llama.cpp/series.json` and retires automatically once the pinned
upstream contains #26460.

- [Carried patch 0014](../patches/llama.cpp/README.md#exception-for-native-362)
- [v1.2.0 qualification](v120_qualification.md)
