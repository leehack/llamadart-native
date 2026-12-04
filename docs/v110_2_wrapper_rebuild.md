# v1.1.0-2 wrapper rebuild

This proposed wrapper rebuild adds a persistent CPU threadpool for a context,
because Android CPU generation falls to a few tokens per second on Tensor G6.
It keeps upstream v1.1.0 and the carried patches unchanged. This document
describes the candidate contract, not a published or qualified release.

## Cause

llamadart leaves `llama_context.threadpool` unset, so ggml-cpu starts and joins
a pool of worker threads for every graph compute. On Tensor G6 (Linux 6.12,
`sched_pixel`) the fresh workers of each compute stack onto one core and CPU
generation drops to about 4 tok/s. A persistent pool created once and attached
to the context keeps the workers where the scheduler first placed them.

## Contract

```c
uint32_t llama_dart_threadpool_api_version(void);   // 1
int32_t  llama_dart_context_attach_threadpool(struct llama_context * ctx,
                                              uint32_t poll);
```

- A binding checks `llama_dart_threadpool_api_version() >= 1` before use.
- The pools are sized from `llama_n_threads(ctx)` and
  `llama_n_threads_batch(ctx)` when the call is made: one pool when they are
  equal, otherwise one for each, the generation pool created paused, as
  upstream's `common_threadpools::init` does. Call it after the last change to
  either count. `poll` is ggml's polling level in `[0, 100]`; priority, CPU
  mask and strictness stay at `ggml_threadpool_params_default`.
- ggml's threadpool functions are looked up through the CPU backend's
  registration, as upstream does, because a dynamically loaded backend does
  not export them. A backend that has none gives `0` and leaves `ctx`
  unchanged.
- `-1` leaves `ctx` unchanged and sets `llama_dart_last_error`: `ctx` is
  `NULL` or not tracked, `poll` is above 100, a pool cannot be created, or
  teardown has started. A second call for an attached context returns `1`.
- A return of `1` confirms the pools are attached to the context. For CPU-only
  loads, pass `{NULL}` as the model's device list. Explicitly listing a CPU
  device gives the scheduler another CPU backend ahead of the built-in one.
  Compute can select that backend and bypass the pools even when attach succeeds.
- With `GGML_OPENMP=ON`, as in the Linux release presets, attach still returns
  `1`. The pools hold metadata and create no pthread workers. OpenMP manages
  the compute team and ignores `poll`.
- The call is a guarded call in flight: teardown waits for it and later calls
  block after teardown. The pools are created and registered within it, so
  teardown cannot run between the allocation and the registration.

## Lifetime

The pools belong to `ctx` and are never freed by a caller. `llama_dart_exit_free`,
owner release and exit teardown free them after `llama_free(ctx)`, because the
context's graph computes use them until it is gone. A context that is freed
while its pools are being created is not attached and the new pools are freed.

A draft context that `llama_dart_speculative_init` creates for a target with
pools reuses them only when both of its thread counts equal the target's,
since a pool must match its thread count exactly; the two contexts decode one
after the other. Otherwise the draft gets pools of its own with the target's
`poll`. Shared pools are reference counted: the last holder frees them, after
its own `llama_free`. A target without pools gives its draft none. As before,
free the speculative session before the context it was created over.

## ABI delta

Two exports are added: the gate requires 119 surviving exports and the same 15
retired speculative exports stay forbidden. The owner manifest layout and
hook contract version are unchanged.

## Qualification

`llamadart_threadpool_test` (Linux and macOS, with the exit teardown model)
reads the process's thread list: the pool adds the workers of its pool or
pools, no thread appears during repeated decodes, and the list returns to its
baseline after `llama_dart_exit_free`, owner release and teardown. It covers
the draft sharing rule and the free order through a test-only observer that
reports `llama_free` and the pool release in order, and the error cases. The
address-sanitizer build runs it with the other exit teardown tests.
The `device-list` scenario covers both an empty device list and an explicit CPU
device. Linux CI also verifies the loaded backend reports OpenMP, checks
bounded worker counts through repeated decodes, and runs LeakSanitizer on
attachment and disposal of unequal pools.

Device gate (Android arm64, candidate bundle built from this branch, probe
through `llama_dart_init_from_model` and `llama_dart_context_attach_threadpool`,
Qwen3.5-0.8B-Q4_K_M, 4 threads, 32 tokens): `cubs-37` (Pixel 11) and
`grizzly-37` (Pixel 11 Pro) generate at least 30 tok/s with fewer than 1000
involuntary context switches, and `caiman-35` (Pixel 9 Pro) stays at or above
30 tok/s, not below its 21 tok/s disposable baseline. One speculative or
TTS-style run on `cubs-37` checks that spinning workers beside another CPU
graph do not regress. The results are recorded in the pull request.

Publication stays separate: tag `v1.1.0-2` only after the owner CI and the
device gate pass, with `publish_prepared.yml` as for any wrapper rebuild.
Downstream adoption follows owner publication.
