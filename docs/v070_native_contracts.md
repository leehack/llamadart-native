# v0.7.0 native contracts and EmbeddingGemma-2 qualification

Qualification candidate: llama.cpp `v0.7.0`,
`620d2225cc436ab0b001e3200e590e3b286ef9ab`. Production base remains
`d81235049384534c167caea52b85a694f6103d14` (`v0.6.0`, currently distributed
as native `v0.6.0-3`). This work does not change the production submodule,
publish artifacts or update the downstream pin.

Trackers: [native #112](https://github.com/leehack/llamadart-native/issues/112),
[native #113](https://github.com/leehack/llamadart-native/issues/113),
[native #114](https://github.com/leehack/llamadart-native/issues/114),
[Dart #1072](https://github.com/leehack/llamadart/issues/1072),
[Dart #1123](https://github.com/leehack/llamadart/issues/1123).
The Android ISA source-pair audit and hosted candidate lanes are described in
[v070_android_isa_qualification.md](v070_android_isa_qualification.md).

## Draft expert cache

v0.7.0 introduces `llama_context_params.moe_cache_size`. Upstream's
`common_speculative_context_params` clears it for draft contexts. Our generic
speculative and legacy MTP paths construct contexts directly, so both must
apply the same restriction before `llama_init_from_model`. A declaration probe
keeps the helper compatible with older headers. The guard changes only the
draft copy; target parameters and draft `n_batch`/`n_ubatch` remain independent.
Contract assertions cover a nonzero target budget, zero draft budget,
idempotence and preserved batch sizes, with the older-header no-op compiled
in the v0.6.0 lane. An independent compile-time field check rejects a missing
or miswired build probe against headers that contain the budget.

Production-path tests use the generated vocabulary model and CPU-only contexts.
An ordinary context with a nonzero budget must fail upstream's GPU-cache
requirement; generic draft creation with the same parameters must succeed and
preserve batch/microbatch sizes. Legacy MTP creation uses a generated dense
Qwen3.5 MTP-head-only component fixture and must also return a real draft
context. The fixture checks creation policy, not trained MTP generation
quality or GPU cache performance. Both paths preserve caller parameters,
leave the target usable and clean up tracked resources. Removing each
production guard separately must make its corresponding test fail.

This does not expose a new public configuration option. The downstream cache
budget and draft microbatch controls have separate trackers.

## Exports and ABI handoff

ELF validation now reads only `.dynsym` (`--dyn-syms --wide`) and accepts defined
GLOBAL/WEAK symbols with DEFAULT/PROTECTED visibility. A name found only in
`.symtab`, or a LOCAL/HIDDEN/INTERNAL definition, cannot satisfy the export gate.
Negative CLI tests cover private and static-only definitions. Import checks
also use dynamic symbols. Mach-O and PE inspection remain unchanged.

v0.7.0 inserts `size_t moe_cache_size` between `type_v` and `abort_callback` in
`llama_context_params` and adds counters to `llama_perf_context_data`. Therefore
old generated bindings cannot safely consume the candidate's by-value context
parameters. Regenerate from the exact published header bundle and validate
native/Dart size and offset agreement before downstream adoption. The smoke
prints native context size, relevant offsets and performance-struct size for
that handoff. Upstream scheduler callback exports also need bundle-level
qualification; the existing wrapper export list alone does not establish
complete downstream API coverage.

## Dynamic embedding extraction repair

The original v0.7.0 candidate fails the existing `model-session` test with a
CPU segfault. A minimal program using only upstream C calls also crashes:
create a default context, enable embeddings, decode 32 tokens. The same
program built with v0.6.0 headers and library exits successfully. LLDB places
the fault in `ggml_gallocr_alloc_graph`, reached through the scheduler and
`llama_context::decode`; no wrapper or speculative function is needed.

A standalone upstream build isolates this reproduction to
[upstream #30445](https://github.com/ggml-org/llama.cpp/pull/30445),
`cb55ffe6e2147eb15f4bede1f60d11246715754f`. Its immediate parent
`a17e94d229fc7fed1567a799baebd11b771fe5af` exits 0; the commit exits 139 with
the same GGUF and upstream-only C program. Neither build links libllamadart or
applies its patches. Current Dart `embed` and `embedBatch` use extraction
toggles, so this is a real consumer pattern. The repair is separate from the
Android ISA failure and is not required by the published v0.6.0-3 artifact.

Root cause: #30445 expands the LM head in `build_logits()`, after
`build_pooling()`. With pooling NONE and extraction on, `build_pooling()`
expands `t_embd` first, so the graph visits the same tensors in another order:
node and leaf counts stay equal, but leafs change position. In a Debug v0.7.0
build with SmolLM2-135M, enabling extraction moves 8 of 343 leafs, and the
`out_ids` input lands in the slot reserved for a weight, whose buffer id is
-1. `ggml_gallocr_needs_realloc` compares only the leaf count, so
`ggml_gallocr_alloc_graph` reuses the stale slot: `GGML_ASSERT(buft)` in Debug,
a fault at `0xfffffffffffffff8` (`buffers[-1]`) in Release. A context created
with extraction on crashes the same way when it is turned off.
`set_embeddings()` re-reserves only pooled contexts, which is why pooled
EmbeddingGemma passes.

The carried `0003-embedding-mode-scheduler-reserve.patch` (since retired) marks the scheduler
for reservation whenever embedding extraction changes, including pooling
NONE, so the next decode reserves for the current mode's graph. The
unchanged-mode path is untouched. A debug log provides the mandatory Android
bundle marker in `libllama.so`. It fits both v0.6.0 and v0.7.0; the
production submodule stays untouched.

Upstream master `1242be66f` (`b11763`, 2026-10-20) still has the pooled-only
condition and crashes the same way (exit 139 with SmolLM2-135M and
Qwen3.5-0.8B on CPU). Upstream #31086 (`74bca395`, first in b11870) drops the
pooling condition. v0.8.0 contains it, passes without the patch and retires
it through `upstream_fix` ([v080_qualification.md](v080_qualification.md));
v0.7.0 still applies it.

The durable `model-embedding-toggle` test uses direct upstream calls with no
speculative state. It starts from contexts created with extraction off and
on, switches mode twice each way, and requires each output to equal the one
from a context created in that mode, so a stale assignment that does not
crash also fails. The existing session test retains its independent
speculative teardown coverage. Do not skip either test to qualify a
candidate.

## Guarded mixed-batch processing

These exports are part of the v0.7.x wrapper contract:

| Export | Contract |
| --- | --- |
| `int32_t llama_dart_process(struct llama_context *, int32_t type, struct llama_batch_ext *)` | DECODE only; upstream status unchanged; `LLAMA_DART_STATUS_EXCEPTION` after a caught exception |
| `struct llama_batch_ext * llama_dart_batch_ext_init(struct llama_context *)` | caller-owned, untracked batch; `NULL` after a caught exception or when upstream lacks extended batches |

`LLAMA_DART_PROCESS_TYPE_DECODE = 1` matches upstream
`LLAMA_PROCESS_TYPE_DECODE` (checked at compile time). The `int32_t` kind keeps
the public header usable with older upstream headers that lack the process
enum. ENCODE (0) and unknown kinds return the typed
`LLAMA_DART_PROCESS_STATUS_UNSUPPORTED_TYPE = -1`, without touching the context
or batch. This shares upstream's invalid-batch value, so inspect the requested
kind to distinguish them. ENCODE is deliberately left to the existing
`llama_dart_encode`: this addition serves the single mixed DECODE required by
noncausal multimodal embeddings. Builds whose upstream lacks extended batches
retain both exports: DECODE returns `LLAMA_DART_PROCESS_STATUS_UNSUPPORTED = -4`
and batch init returns `NULL`, without a last error. A declaration probe selects
that fallback; callers must check both capability and symbol availability
before adopting a new artifact.

Later wrapper rebuilds drop the fallback: configuring against an upstream
without `llama_process` fails, and `LLAMA_DART_PROCESS_STATUS_UNSUPPORTED`
remains only for ABI compatibility.

Supported processing uses exactly the decode/encode evaluation helper: the
exception barrier surrounds a call in flight, and `llama_synchronize(ctx)` runs
before that call ends, on both success and exception. If processing and waiting
both throw, the processing exception wins. A caught exception returns
`INT32_MIN` and records the calling thread's error; only free the failed
context afterward, as required by the header's exception contract. Successful
calls and ordinary upstream failures clear stale errors. Every new export
blocks on admission after teardown begins, including unsupported requests.
This does not add cancellation, concurrent context use, or ownership transfer.

### Batch construction audit at 620d2225

In `third_party/llama.cpp/src/llama-batch.cpp`, the `llama_batch_ext(ctx)`
constructor reads context parameters, model metadata, batch/sequence limits,
and the memory pointer. **Init does access tracked state** and must use
`llama_dart_batch_ext_init` from Dart; a raw upstream init would race teardown.
The wrapper guards those reads and allocation, but does not register the batch
for exit cleanup. The caller frees it with `llama_batch_ext_free` (also suitable
for a batch finalizer), never `llama_dart_exit_free`.

The `add*`, `set*`, `clear` and `free` implementations use the batch's copied
limits and its own vectors/sets; none dereferences the saved memory pointer or
context. `set_token_embd` copies the caller's embedding values. These functions
need no exit-teardown guard at this upstream revision. Like the existing small
caller-owned allocation APIs, add/set can still throw `std::bad_alloc`; this
addition does not provide allocation-failure barriers for them. Keep the batch
exclusive while processing, use it only with its original live context, and
keep input position/embedding buffers valid until the corresponding add/set
returns. Processing retains caller ownership of the batch.

The helper contract has six deterministic call/wait exception combinations in
`barrier_test`, including a wait that throws while handling an evaluation
exception. Extended-batch exit scenarios mirror decode: output/status forwarding
and no pending work (`model-process`), waiting inside the tracked call
(`model-process-wait`), standard/unknown exceptions and released call counts
(`model-process-barrier`), and blocked late init/DECODE/unsupported calls
(`blocked`). They use generated model fixtures and require no downloads.

The EmbeddingGemma-2 smoke below requires the guarded mixed path to match the
upstream-only reference exactly.

## EmbeddingGemma-2 model smoke

`tools/embedding_smoke.cpp` is an opt-in CPU qualification executable. It:

- Checks input width 512 and pooled output width 768, finite nonzero values,
  and truncate-then-normalize handling for 128/256/512/768 dimensions.
- Compares the guarded wrapper's text decode against direct upstream decode.
- Encodes synthetic images and 16 kHz audio with guarded mtmd calls, builds
  one complete mixed token/embedding batch with guarded init and upstream
  add/set functions, and uses `llama_dart_process` for DECODE. All noncausal
  inputs must fit one microbatch.
- Compares all four normalized 768-component mixed vectors against the direct
  upstream tokenize/encode/init/process reference, requiring exact equality.
  `--upstream-only` preserves the direct mixed path as a diagnostic mode.
- Rejects silently discarded media and checks that different image/audio
  content changes the output. A later text request must match the original.
- Frees tracked models/contexts and checks that the tracking registry is empty.

Do not reuse chat's chunk-by-chunk decode helpers for noncausal mean pooling:
separate forwards do not preserve full-input attention and pooling. Public Dart
media-embedding APIs, artifact capability/version-skew handling, request limits
and cancellation remain part of #112/#1072. Synthetic content sensitivity is a
wiring check, not a retrieval quality or semantic alignment evaluation.

### Exact assets

Public [ggml-org/embeddinggemma-2-GGUF](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF),
revision `bfcd298762cc34d0357ece5ebdd31791a3a374d8`:

| File | SHA-256 |
| --- | --- |
| `embeddinggemma-2-BF16.gguf` | `68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216` |
| `mmproj-embeddinggemma-2-BF16.gguf` | `d2033b3cd0223cfb2e7a2b50dc80a664c78c816d375f5b017ec3ef80ee0bc766` |

Use matching BF16 artifacts. The [model card](https://huggingface.co/google/embeddinggemma-2)
documents task prefixes, output truncation and FP16 precision limitations.
No weights are downloaded by default tests or committed to this repository.

### Reproduce

In a disposable qualification checkout, select the exact candidate above and
initialize submodules. Supply verified local asset paths:

```bash
cmake -S . -B build/embedding-v070 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DLLAMADART_BUILD_TESTS=ON \
  -DLLAMADART_BUILD_EMBEDDING_SMOKE=ON \
  -DGGML_CPU_KLEIDIAI=OFF -DGGML_METAL=OFF -DGGML_NATIVE=OFF -DGGML_CCACHE=OFF \
  -DLLAMADART_EMBEDDING_TEST_MODEL=/path/to/embeddinggemma-2-BF16.gguf \
  -DLLAMADART_EMBEDDING_TEST_MMPROJ=/path/to/mmproj-embeddinggemma-2-BF16.gguf
cmake --build build/embedding-v070 --target llamadart_embedding_smoke -j 8
ctest --test-dir build/embedding-v070 -R '^llamadart_embedding_smoke$' --output-on-failure
```

On other platforms, explicitly disable their GPU backends as well to reproduce
the CPU row. Default CPU dispatch and other backend lanes remain independent.
Restore the production submodule before committing this qualification work.

### Local evidence

2026-10-16, Apple M4 Max, macOS arm64, CPU/Accelerate, KleidiAI and Metal off,
eight threads, context/batch/microbatch 2048, exact candidate and BF16 assets:

| Check | Result |
| --- | --- |
| Python suite, including patch markers and export negatives | PASS; 213 tests, one platform skip |
| v0.6.0 native contracts with the carried repair | PASS; 48/48 |
| v0.7.0 native contracts and opt-in embedding smoke with repair | PASS; 52/52, including generated MTP fixture and both production cache-guard cases |
| Wrapper vs upstream text, normalized 768-vector | PASS; maximum component difference 0 |
| Black vs checkerboard image, mixed text/media reference | PASS; maximum component difference 0.074377097 |
| Silence vs 440 Hz tone, mixed text/media reference | PASS; maximum component difference 0.069904178 |
| 128/256/512/768 prefixes finite and normalized | PASS |
| Text reuse after image/audio requests; tracked cleanup | PASS |

The readiness pass additionally removed each production cache guard in
isolation and rebuilt the wrapper. Generic removal fails the speculative
handle-success assertion; legacy removal fails the MTP handle-success
assertion. Both pass after restoration. The source submodule and production
wrapper calls are restored before committing; mutation logs are qualification
evidence, not carried runtime changes.

Native arm64 ABI report: `sizeof(llama_context_params)=168`, `type_v` offset
108, `moe_cache_size` offset 112, `abort_callback` offset 120;
`sizeof(llama_perf_context_data)=56`. These are measured native values for this
build, not portable constants to copy into generated bindings.

### Hosted evidence

All 50 checks passed on implementation head
`c1a51fe7f08819e7f37d223f9fac4312d72ed368`:

- [Native validation](https://github.com/leehack/llamadart-native/actions/runs/38894738711)
  covers candidate and retained-version Android ISA/Vulkan builds, emulated
  KleidiAI selectors and non-SVE compute, Windows ARM64 CPU/Vulkan, MSVC linkage,
  Linux artifact contracts, and macOS release/sanitizer teardown.
- [Release provenance](https://github.com/leehack/llamadart-native/actions/runs/38894738692)
  covers release contracts, Python 3.10 artifact tooling and Apple packaging.

The local real-weight embedding smoke is separate from these hosted gates.
It does not qualify physical-device Metal/Vulkan/CUDA embeddings, Web, FP16 or
quantized variants. Published artifact validation, retained-patch provenance,
refreshed Dart bindings and consumer model-backed smokes remain gates before
adopting v0.7.0. Later PR heads must pass their own selected checks; the linked
runs are evidence for the implementation head above.
