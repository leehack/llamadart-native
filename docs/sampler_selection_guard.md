# Sampler selection guard

Issue: [llamadart-native#238](https://github.com/leehack/llamadart-native/issues/238)
(replaces the closed [#235](https://github.com/leehack/llamadart-native/issues/235),
whose closing change [llamadart#2316](https://github.com/leehack/llamadart/pull/2316)
validates only Dart inputs). Consumer follow-up:
[llamadart#2320](https://github.com/leehack/llamadart/pull/2320) and
[llamadart#2295](https://github.com/leehack/llamadart/issues/2295).

## Problem

`llama_sampler_sample` applies the chain, selects a candidate and accepts it in
one call. When every candidate ends the chain at `-inf`, it can still select
one. A grammar sampler that accepts an end-of-generation token before its
grammar is finished reaches `GGML_ABORT` in `llama_grammar_accept_impl`
(`llama-grammar.cpp`), which no exception barrier catches: the process ends
with SIGABRT. A chain that selects nothing reaches the `GGML_ASSERT` on
`selected` in `llama_sampler_sample` the same way.

## Contract

`llama_dart_sampler_sample` and `llama_dart_sampler_sample_and_accept_n` apply
the chain themselves, as `llama_sampler_sample` does at llama.cpp `v1.0.0` and
`v1.1.0`, and check the selection before the sampler accepts it. They fail,
without accepting the token, when the chain selected no candidate or the
selected candidate's logit is not finite (`-inf`, `+inf` or NaN):

| Export | On a rejected selection |
| --- | --- |
| `llama_dart_sampler_sample` | `LLAMA_TOKEN_NULL` |
| `llama_dart_sampler_sample_and_accept_n` | `LLAMA_DART_STATUS_EXCEPTION`; the rejected token is neither accepted nor written to `out_tokens` |

Both also set `llama_dart_last_error` to `The sampler selected no candidate` or
`The sampler selected a candidate with a non-finite logit`. They are the same
failure value and last error as for a caught exception, so existing handling
applies: free the sampler, or `llama_sampler_reset` it and start over. The
batched export stops at the failing step. The tokens of earlier steps were
accepted by the sampler, and their count is not returned.

Unchanged: a token that the context's backend sampler chose is accepted once
and returned without this check, and a valid selection is accepted once and
returned as before. No export, signature or struct changes, so there is no ABI
delta and the Dart bindings do not change.

The internal chains of the TTS and live ASR sessions call `llama_sampler_sample`
directly. They hold no grammar sampler and are unchanged.

## Consumer handling

A binding that wants a typed error must treat a bare `LLAMA_TOKEN_NULL` from
`llama_dart_sampler_sample` as a failure, not only a caught exception: the last
error is set in both cases. `llamadart` does that after it pins an artifact that
contains this guard.

## Strict grammar before top-k

`llama_dart_sampler_init_grammar_top_k(grammar, top_k)` is an optional
consumer ABI addition. Use it with a strict `llama_sampler_init_grammar`
sampler in a CPU chain immediately before ordinary top-k. The wrapper's
`top_k` must be in `[1, 64]` and match the chain's top-k except in the
greedy case below. Bias, penalties and suppression can run before the
grammar. The wrapper owns the grammar after a successful call and forwards
accept, reset, clone and free. A `NULL` result reports a constructor error
through `llama_dart_last_error` and leaves ownership with the caller. The
grammar's vocabulary must outlive the wrapper and its clones.

The wrapper checks the leading candidates on scratch storage. When all
survive and their order and cutoff are unambiguous, the chain's own top-k and
selector run as usual. A rejection, tie, or unsuitable input takes the full
grammar path with the original candidates. Selection, the finite-logit check
and acceptance remain in the guarded sampling call.

A greedy request may pass `top_k = 1` to the wrapper ahead of a longer
chain top-k when the remaining stages preserve and select the highest
logit, for example with optional top-p, temperature at or below zero and
a greedy selector. Top-k truncation retains a unique maximum. If the
grammar accepts that finite candidate, masking lower logits cannot change
the winner. If the grammar rejects it or the highest logits tie, the
wrapper runs the full mask. Keep the chain's configured top-k so the
same upstream ordering breaks ties. Top-k's sort can order equal logits
differently at different values of k, and greedy takes the first maximum
in the resulting order.

Bindings can check for the optional export and keep the ordinary grammar path
on older runtimes.

## Progressive strict grammar before top-k, top-p and min-p

`llama_dart_sampler_init_grammar_top_k_p(grammar, top_k, top_p, min_p,
min_keep)` uses the same ownership, vocabulary lifetime and teardown rules.
Pass the chain's next filter parameters, with `0` for disabled top-k and
min-p, `1` for disabled top-p, and a positive `min_keep`. Pass `1` and `0`
for top-p and min-p if another filter, such as typical sampling, runs
before those filters. A greedy chain that preserves and selects the highest
logit can use `(1, 1, 0, 1)`.

The wrapper checks a unique raw maximum in the greedy case. It then probes
up to 256 and 1,024 high-logit tokens with the strict grammar's read-only
apply. The second probe reuses the first 256 grammar decisions. When the
ordered legal top-k is fixed, it forwards that exact prefix. Otherwise it
can compact a prefix when both bounds on the rounded top-p cumulative sum
give the same cutoff, or when the actual float min-p threshold excludes
the tail and at least `min_keep` legal tokens clear it. The ordinary
samplers still run, and selection and acceptance stay in the guarded
sampling call. A chain that consumes intermediate top-p probabilities
directly needs the full scan because the compact softmax can produce
different probabilities before the next sampler recomputes them.

The top-p bound accounts for float softmax accumulation in both input
orders, omitted tokens tied at the probe cutoff, and rounding of each
normalized prefix weight. For an already sorted array, certification
requires the ordered top-k prefix the upstream sampler would retain.
With top-k and top-p disabled, min-p alone certifies when the threshold is
above the probe cutoff. It emits the survivors in their original order with
`sorted` unset, as the unsorted min-p path does, so tied logits do not matter.
An already sorted array keeps the full scan there.

K up to 1023 certifies for strictly ordered logits, where the bucket sort that
upstream top-k uses above 128 gives the same prefix. K of 1024 or more, logits
outside the bucket sort range (top-p alone, or K above 128), adverse rounding
modes, insufficient legal candidates and ambiguous cutoffs keep the full scan.
An ambiguous top-p cutoff takes the full scan even with min-p enabled.

A selector that reads only the filtered array, such as XTC, dynamic
temperature or adaptive-p, sees the same input either way.

## Lazy grammar

`llama_dart_sampler_init_grammar_lazy_top_k_p` is an optional export with the
same arguments, for a grammar that waits for a trigger. The certificates hold
for any mask that judges each token on its own, including the empty mask of an
untriggered grammar, and accepted tokens are forwarded, so triggering is
unchanged. While it waits, an apply runs the grammar on up to 64 leading finite
candidates and, when none is rejected, on the full array, which returns at
once. The first rejection latches the progressive probe on until reset. A state
that accepts all 64 only delays the latch: both paths give the raw chain's
output in either grammar state. A binding that finds no such export keeps the
raw lazy grammar.

## Strict grammar under a reasoning budget

The wrapper can be the grammar of `llama_dart_sampler_init_reasoning_budget`
(and `_multi`). After a successful init the composite owns the wrapper, and
through it the grammar, and frees both. After a failed init the caller still
owns the wrapper and frees it.

The legacy constructor and its behavior are unchanged. The native export
gate requires every constructor.

## Validation

`llamadart_exit_teardown_model-nonfinite-selection` covers both exports with an
all `-inf` chain under an unfinished grammar that selects the end of
generation, NaN and `+inf` selections, a chain that selects nothing, a failure
at the second step of a batch, and valid sampling afterwards. Without the check
the first case ends the process with SIGABRT.

`llamadart_grammar_top_k_test` compares ordered shortlists, accepted tokens
and seeded samples with a separate grammar-first chain. It also compares
greedy selection with a one-candidate probe ahead of top-k 64, including a
tie that takes the full mask. A generated vocabulary variant covers JSON
escapes, split UTF-8 and EOG through the real grammar.

`llamadart_grammar_top_k_p_test` compares the same against the raw chain for
the progressive constructor, including the `sorted` flag and two applies with
an accept between them, and covers the reasoning budget composite over the
wrapper.

`llamadart_grammar_top_k_p_test` checks both probe stages, fallback
boundaries, ordered shortlist and seeded selection against full-mask
chains. It covers analytical chi-squared checks, randomized candidate
arrays, real-grammar escapes, UTF-8 and EOG, and constructor ownership
through clone, reset, allocation failure and free. The exit teardown
`blocked` scenario checks that the constructor cannot take ownership
after teardown.
