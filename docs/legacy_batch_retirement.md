# Retiring the deprecated batch API

llama.cpp v1.1.0 deprecates `llama_batch`, `llama_batch_get_one`,
`llama_batch_init`, `llama_batch_free`, `llama_decode` and `llama_encode` in
favour of `llama_batch_ext` and `llama_process`. The wrapper keeps the by-value
`llama_dart_decode` and `llama_dart_encode` exports for the Dart bindings
(llamadart-native#242).

## Now (next wrapper rebuild)

- No build falls back to `llama_decode` for ASR: configuring against an
  upstream without `llama_process` fails, and the `LLAMADART_HAS_BATCH_EXT`
  probe is gone. `LLAMA_DART_PROCESS_STATUS_UNSUPPORTED` stays in the header
  for ABI and is no longer returned.
- `llama_dart_decode` and `llama_dart_encode` evaluate a token batch
  (`token != NULL`, `embd == NULL`) through `llama_batch_ext_*` and
  `llama_process`, inside the same guard, barrier and wait as before. A batch
  that carries `embd` still reaches upstream's `llama_decode` or
  `llama_encode`: upstream reads each embedding row at a width only its
  private headers know (the encoder input of DFlash and EAGLE3, the draft
  state of MTP hook batches), which a public-API conversion cannot reproduce.
- Five deliberate differences from `llama_decode` on a token batch:
  - `n_tokens > n_batch` returns `-1` on decode, not a process abort.
  - A missing `pos` with an out-of-range first sequence id returns `-1`, not
    an out-of-bounds read.
  - `n_seq_id[i] <= 0` returns `-1`.
  - A positive `n_seq_id[i]` with `seq_id[i] == NULL` returns `-1`, where
    upstream dereferences the null pointer.
  - Upstream's `llama_decode: failed to decode, ret = N` log line is replaced
    by `llama_dart_evaluate_token_batch: rejected token batch entry N: invalid
    FIELD` when an entry is refused before evaluation.
- When `llama_process` itself fails (status `2` from the abort callback, `-1`
  from context initialization), upstream's `failed to decode/encode, ret = N`
  line is dropped, not replaced.
- The wrapper's rejection line goes through `common_log` (stderr,
  verbosity-gated), not the `llama_log` callback.
- `tests/token_batch_parity_test.cpp` compares the exports with raw
  `llama_decode` and `llama_encode` on a decoder (one and three sequences,
  split and unified KV, embedding output) and an encoder fixture.

## Before the removal pin (llamadart)

llamadart stops binding `llama_batch_init`, `llama_batch_free` and
`llama_batch_get_one`. The by-value `llama_dart_decode` and `llama_dart_encode`
signatures stay.

## At the first upstream without the deprecated API (new core minor)

1. Declare `struct llama_batch` in `src/llama_dart_wrapper.h`, so the by-value
   ABI of the two exports does not depend on upstream's header.
2. Delete the fallback to `llama_decode` and `llama_encode`. A batch that
   carries `embd` returns `-1` unless upstream exposes the row widths through
   its public API.
3. Migrate `tools/asr_stream_smoke.cpp`, `tools/embedding_smoke.cpp`,
   `tools/tts_lfm3_smoke.cpp` and the test oracles that still call the
   deprecated functions, including the oracle in
   `tests/token_batch_parity_test.cpp`.
4. Native pin bump and the Dart-side pin are one core minor, per
   `AGENTS.md`.

The trigger is `tests/upstream_abi_test.cpp` (llamadart-native#241): it takes
the address of the five deprecated exports, so it fails to build against the
first upstream that removes any of them.
