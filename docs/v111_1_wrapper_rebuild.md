# v1.1.1-1 wrapper rebuild

Wrapper changes on upstream v1.1.1, with no change to the pinned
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
`eog-after-teardown` checks that a call after teardown blocks even with a
`NULL` model.

## Draft-side logit biases (#230)

A target that suppresses end-of-generation tokens, or carries other logit
biases, rejects every draft token the biases rule out, yet the drafter keeps
proposing them: `common_params_speculative` has no bias, and each upstream
drafter builds its own sampler. `struct llama_dart_speculative_params` has no
`struct_size`, so it cannot grow; the biases come through a new entry point.

```c
struct llama_dart_speculative * llama_dart_speculative_init_ext(
    struct llama_model * target_model, struct llama_model * draft_model,
    struct llama_context * target_context,
    struct llama_context_params context_params,
    const struct llama_dart_speculative_params * params,
    const struct llama_logit_bias * logit_bias, int32_t n_logit_bias,
    bool ignore_eos);
```

- `llama_dart_speculative_init` is this call with `(NULL, 0, false)` and
  behaves as before.
- Biases are validated against the target vocabulary before anything is
  created: a negative count, `NULL` entries with a positive count, an
  out-of-range token, a NaN or `+INFINITY` bias, or biases that add up to
  `+INFINITY` return `NULL` and leave the target untouched. Duplicates add up,
  `-INFINITY` dominates a finite bias, and `ignore_eos` sets every
  `llama_vocab_is_eog` token of the target to `-INFINITY`, over any caller
  bias, as target sampling and the WebGPU bridge's `ignoreEos` do. The merged
  list is sorted and unique, since `llama_sampler_init_logit_bias` asserts
  each token is in range and a GPU writes duplicate rows racily.
- draft-simple, draft-mtp, draft-eagle3, draft-dflash and draft-dspark sample
  draft tokens from the draft context's logits. The session attaches a backend
  chain `[logit_bias, top_k(10)]` to the draft context's sequence 0, replacing
  the top-k chain upstream attaches with `backend_sampling`; tokens past a
  shorter draft vocabulary are dropped from it. Block drafters get
  `n_outputs_max_per_seq` for the whole block, as with `backend_sampling`.
  The session owns the chain: freeing it detaches the chain before
  `common_speculative_free` (whose drafters detach sequence 0) and frees it
  after.
- Every strategy cuts a draft before its first `-INFINITY` token. That is all
  the n-gram strategies, draft-dflash2 and draft-lilicorr get, since their
  drafts do not come from logits, and all the others get where the draft
  context refuses a backend sampler (`LLAMA_SPLIT_MODE_TENSOR`). A draft cut
  to nothing is accepted as zero tokens inside `llama_dart_speculative_draft`,
  as a target rejection would be, because the caller accepts nothing after a
  draft of 0.
- The target stays authoritative: a draft token that slips through is still
  verified, including by the non-finite selection guard
  (`docs/sampler_selection_guard.md`).

`--draft-bias` of `llamadart_speculative_api_test` checks on generated models
that a `+1000` bias makes a token the draft-simple and MTP draft (with and
without `backend_sampling`), `-INFINITY` removes the natural draft, and
`ignore_eos` removes end-of-generation tokens over a caller bias; that invalid
biases leave the target empty; and that n-gram drafts are cut before
suppressed tokens, a draft cut to nothing recording zero acceptance. The
`model-speculative-draft-bias` teardown scenario frees a biased session both
directly and by teardown; the macOS lanes run it on Metal. Not covered:
eagle3, dflash and dspark models, and Vulkan or CUDA, which stay a release
qualification gate.

## Context-aware TTS capability probe (#150)

`llama_dart_tts_get_info_for_context` shares the wrapper's initialization
checks for the accepted type mask, the LFM3-Audio `tts` template and the two
sequences Chatterbox Multilingual needs for classifier-free guidance. The
probe reports `UNSUPPORTED` with zero capabilities, sample rate and channels
when the pair fails these checks. It reads the model and projector behind the
exception barrier and exit-teardown guard.

## Live ASR batch migration (#242)

Live ASR uses `llama_process` with an extended embedding batch. It uses the
model's input width, explicit positions, one sequence and final-row logits. Older
headers use the legacy batch path. `llama_dart_decode` and `llama_dart_encode`
remain guarded pass-throughs. The public extended API rejects a null token id
in `add_token` even though a legacy batch can pair it with an embedding, and
the public model getters omit the encoder (DFlash and EAGLE3) and draft-state
embedding widths that legacy evaluation uses. Converting arbitrary legacy
batches would change their contract.

## Consumer ABI delta

129 required exports (was 126). Bindings resolve the additions as optional:

- Without `llama_dart_model_get_eog_tokens`, keep the per-token read.
- Without `llama_dart_speculative_init_ext`, use `llama_dart_speculative_init`.
  The target still verifies its drafts.
- Without `llama_dart_tts_get_info_for_context`, use the projector-only
  `llama_dart_tts_get_info_ext` and keep the consumer's context checks. The
  TTS API version stays at 1.
