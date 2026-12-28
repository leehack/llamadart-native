# v1.2.0-5 CPU TTS cancellation

[llamadart-native#379](https://github.com/leehack/llamadart-native/issues/379)
tracks Qwen3-TTS cancellation during its 72-frame audio decoder window on
phone CPUs. This rebuild uses llama.cpp `v1.2.0`
(`7b923e60af99239b876f33c192b736623ab573cf`) with the existing patches and
the same exports, struct layouts, status values and TTS API version.

## Audio decoder

MTMD computes whole scheduler chunks before checking for cancel. On CPU the
first chunk still ends on a matrix multiplication, at an estimated 1.8 billion
operations. This keeps the Qwen3-TTS code predictor in one chunk. Subsequent
chunks target 500 million estimated operations. They count other operations
at 32 times their element count and can end on any compute operation except
`RMS_NORM`, which stays with its fused `MUL`. A single CPU node must finish
before cancellation can take effect, so a large matrix multiplication can
exceed the chunk budget.

The eval callback identifies CPU nodes from their assigned backend buffer
type and device. The plain CPU buffer type has no device. Metal shared
buffers identify Metal, and CUDA and Vulkan buffers identify their GPU or
integrated GPU. Accelerator nodes keep the 2.5 billion matrix-multiplication
budget and boundaries. Reference input setup chunks only CPU work.

## Caller contract

- Attach a caller-owned cancel byte in `IDLE` to cover reference input setup.
  An already raised byte prevents the encode. With either TTS-capable MTMD
  eval callback installed, an in-flight CPU reference encode can stop at a
  chunk boundary. Start returns `CANCELLED` if it observes the request, even
  when the upstream helper also reports an error. Flag attachment after start
  still works. A consumer supporting older wrappers can try attaching in
  `IDLE` and retry after start on `INVALID_STATE`.
- To interrupt CPU prompt decoding, the owner of the llama context can install
  `llama_dart_cancel_flag_abort_callback` with the same byte before the prompt
  step. Keep the flag raised through the step's return. A step that observes
  task cancellation reports `CANCELLED`, including when llama.cpp returns 2
  and the MTMD helper reports prompt failure. An abort without a TTS cancel
  request still reports `UPSTREAM_ERROR`. Reset returns the task to `IDLE`
  for a new pre-start flag attachment.
- TTS leaves the context's abort callback and its data under caller control.
  The caller should restore its callback after the final guarded prompt call
  returns, including on error, before releasing the byte or reusing the
  context. Keep the byte readable for as long as it is attached to either
  the context or the task. The task releases its flag when it ends, is reset,
  or is freed.
- Linux keeps the [GPU exit wait](v120_4_wrapper_rebuild.md). An admitted call
  can observe exit as cancellation. A refused start or step reports
  `UPSTREAM_ERROR` with last error `the process is exiting`, marks the task
  `FAILED`, and keeps its device resources for process exit.

## Verification

The macOS smokes use Qwen3-TTS 12Hz 1.7B Base Q4_K_M and its Q8_0 projector.
The CPU smoke checks a stop after prompt compute with the task flag alone,
a stop inside compute with both hooks, and a decode error with the caller's
callback alone. It checks that the borrowed callback and its data survive
success, cancellation, failure and a thrown prompt error. The reference
probe covers cancellation before and during encode, cleanup of the eval
scope, and byte-identical PCM after reset. CPU and Metal also cover
end-of-speech and frame-window cancellation while streaming.

On an M4 Max, float32 PCM matched the baseline byte for byte in each run.
Five cancels targeted the same elapsed offsets inside the last decoder step
before and after the change. Each result below is the time from raising the
byte to the step's return.

| Backend | Offsets (ms) | Baseline (ms) | v1.2.0-5 candidate (ms) |
| --- | --- | --- | --- |
| CPU, 1 thread | 450, 1125, 1800, 2475, 3150 | 35.5, 227.7, 15.0, 316.7, 377.7 | 13.0, 66.8, 4.7, 23.2, 12.8 |
| CPU, 2 threads | 230, 575, 920, 1265, 1610 | 66.2, 103.4, 60.7, 170.8, 163.3 | 16.4, 7.1, 32.1, 8.7, 2.6 |
| Metal | 37, 92.5, 148, 203.5, 259 | 4.5, 4.0, 32.4, 20.2, 14.5 | 3.5, 3.0, 31.7, 19.0, 14.3 |

The table compares baseline `6fdc6fe827010aeb5924714bdb18c262be6318f0`
with the candidate on the same host and weights. Decode is the median of
five CPU or three Metal trials. Largest chunk is the worst measured,
including the final tail. Eval overhead is the median paired difference
relative to a decode without an eval callback.

| Backend | Decode (ms) | Largest chunk (ms) | Chunks | Eval overhead |
| --- | ---: | ---: | ---: | ---: |
| CPU, 1 thread | 4631.0 → 4524.1 | 438.4 → 139.6 | 20 → 122 | +0.8% → +0.0% |
| CPU, 2 threads | 2331.8 → 2428.6 | 221.9 → 90.5 | 20 → 122 | +0.2% → +2.8% |
| Metal | 377.6 → 375.2 | 51.4 → 50.8 | 20 → 20 | +1.5% → +1.0% |

The Pixel 9 Pro rerun requires the published runtime and the downstream Dart
integration. CUDA and Vulkan buffer type classification was checked in the
pinned source. Their audio decoders were not exercised on hardware here.
