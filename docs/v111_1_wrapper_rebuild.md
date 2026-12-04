# v1.1.1-1 wrapper rebuild

Additive wrapper exports on upstream v1.1.1, with no change to the pinned
llama.cpp or the carried patches. This document describes the candidate
contract, not a published or qualified release.

## Guarded end-of-generation read (#231)

A binding that suppresses end-of-generation tokens (llamadart's
`ignoreEos`) reads them lazily, possibly long after the model loaded. Read
through `llama_model_get_vocab`, `llama_vocab_n_tokens` and one
`llama_vocab_is_eog` call per token, that is about 248k unguarded calls on a
Qwen3.5 vocabulary, and any of them can race exit teardown freeing the model.

```c
int32_t llama_dart_model_get_eog_tokens(const struct llama_model * model,
                                        int32_t * out_vocab_size,
                                        llama_token * out_tokens,
                                        int32_t out_capacity);
```

- One call in flight covers the vocabulary lookup, its size and the whole
  scan, so teardown waits for it and a call after teardown blocks.
- Writes the vocabulary size to `*out_vocab_size` when it is not `NULL`,
  copies the first `out_capacity` ids in ascending order, and returns the
  total count, which may exceed `out_capacity`. `NULL` and `0` query the
  count; a caller can pass a small buffer (64 ids) and retry only when the
  result is larger.
- `-1`, writing nothing and leaving `llama_dart_last_error` unset: `model` is
  `NULL`, `out_capacity` is negative, or `out_tokens` is `NULL` with a
  positive `out_capacity`.
- `LLAMA_DART_STATUS_EXCEPTION` after a caught exception. The call only reads
  the model, which stays usable outside Windows.

`tests/vocab_eog_test.cpp` covers the scan helper; the `model-eog-tokens`,
`model-eog-teardown-wait` and `model-eog-barrier` scenarios of
`llamadart_exit_teardown_test` compare it with the per-token loop on a
generated vocabulary with three end-of-generation tokens, hold teardown on an
in-flight scan, and catch an exception thrown inside it.

## Consumer ABI delta

127 required exports (was 126). A binding resolves
`llama_dart_model_get_eog_tokens` as optional and keeps its per-token read for
older runtimes.
