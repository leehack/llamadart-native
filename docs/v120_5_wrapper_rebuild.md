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
budget and boundaries. Reference input setup chunks only Qwen3-TTS CPU work.

## Caller contract

- Attach a caller-owned cancel byte in `IDLE` to cover reference input setup.
  An already raised byte prevents the encode. With either TTS-capable MTMD
  eval callback installed, an in-flight Qwen3-TTS CPU reference encode can
  stop at a chunk boundary. Other models finish reference encoding before
  start reports `CANCELLED`. Chatterbox reads reference tokenizer outputs as
  table indices, so its graphs must finish before readback. Start reports
  `CANCELLED` if it observes the request, even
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
  `FAILED`, and keeps its device resources for process exit. It drops the
  task's cancel-byte pointer.

## Readback after interruption

On the pinned ggml scheduler, stopping a split through the eval callback can
still return success. The wrapper checks cancellation after the upstream call,
so any host read in that call must tolerate payloads from unfinished graphs.
A caller-installed backbone abort instead returns a nonzero decode status.
The TTS helpers check that status before reading that backbone batch's output.

| Family | Reference setup | Prompt | Frame | Audio decode |
| --- | --- | --- | --- | --- |
| Qwen3-TTS | The speaker graph copies fixed-width rows. Upstream's optional transcript path additionally copies codec groups and talker rows based on tensor dimensions. Host setup adds rows to embeddings and copies the codec vector into generation state. It uses no output as an index. The wrapper passes no reference transcript and discards all cancelled input. | Checks decode status before advancing the prompt. | The code predictor copies codes and a feedback embedding. If a frame fills the window, the waveform graph range-checks both sides of each code before lookup. The normal predictor stays below the first chunk boundary. | The waveform and state copies are sized by graph shapes. Tail trimming uses the input frame count. |
| Chatterbox | A tokenizer converts the FSQ output to table indices, with only an upper-bound check in the pinned code. The wrapper lets reference graphs finish. Voice data and conditioning rows also pass through this setup. | Checks backbone status before reading CFG logits. | The sampled token and position are bounded before embedding lookup. Both CFG decodes check status before consuming logits. | Reads mel and pitch as float payloads for the source and vocoder. Loop limits and offsets derive from graph shapes. Pitch values never supply table offsets. |
| Pocket TTS | Copies speaker or cached voice rows. The wrapper lets reference graphs finish. | Backbone checks status before the flow decoder reads its output. | Reads float latents and compares a scalar end-of-speech score. Neither supplies host offsets. | Copies floating-point waveform samples and codec state with graph-sized reads and input-derived framing. |
| VoxCPM2 | AudioVAE latents are split into fixed-width patches for LocEnc, then copied to prompt rows. The wrapper lets reference graphs finish. | Checks backbone status. The projector copies fixed-width residual input rows and checks residual decode status. | Compacts projector rows by known dimensions, reads a scalar stop score, and copies a fixed-width patch and embedding. | Copies patch payloads and waveform samples. The stream uses the input patch count for framing. |
| LFM3-Audio | No speaker reference. The template supplies the voice name. | Checks backbone status before consuming output. | The depthformer copies fixed-size logits and derives codes with a bounded vocabulary. The existing top-k `nth_element` assumes an ordered comparison of those logits. See below. | Checks codec indices before lookup and consumes graph-shaped spectral floats in the ISTFT. |
| Kokoro | No speaker encode. Setup selects rows from a predefined voice table. | Checks the noncausal backbone status before copying embeddings. | No projector graph or generation-frame output. | Reads text-CNN rows, pitch, energy, and spectrum. The host duration predictor uses the completed backbone embeddings and voice style. Readback from the cancelled projector contributes payloads, while frame counts and offsets come from the duration predictor and tensor shapes. |
| Soprano | No speaker encode. | Checks backbone status before advancing the prompt. | Collects fixed-size backbone embeddings only after a successful batch. | Copies the waveform or spectral floats through fixed-size buffers and shape-based ISTFT framing. |
| Unknown | Rejected before synthesis. | Unavailable. | Unavailable. | Unavailable. |

An interrupted LFM3-Audio depthformer could pass NaNs to the top-k
comparison, which `nth_element` does not allow. LFM3-Audio-2B does not reach
this: each frame costs 1.594e9 units, below both the base budget (2.5e9) and
the CPU budget here (1.8e9), and 180 cancel points stopped no frame. A
larger depthformer could reach it.

## Verification

The macOS smokes use Qwen3-TTS 12Hz 1.7B Base Q4_K_M and its Q8_0 projector.
The CPU smoke checks a stop after prompt compute with the task flag alone,
a stop inside compute with both hooks, and a decode error with the caller's
callback alone. It checks that the borrowed callback and its data survive
success, cancellation, failure and a thrown prompt error. The reference
probe covers cancellation before and during encode, cleanup of the eval
scope, and byte-identical PCM after reset. CPU and Metal also cover
end-of-speech and frame-window cancellation while streaming.

Run the Chatterbox Turbo regression with two CPU threads through the voice
smoke's `--reference-cancel` option. It cancels at eval node 5079 and at eight
elapsed offsets with the task flag and with `llama_dart_tts_cancel`.

```bash
build/tts-smoke/llamadart_tts_voice_smoke \
  /path/to/chatterbox-turbo-Q8_0.gguf \
  /path/to/mmproj-chatterbox-turbo-F16.gguf \
  /tmp/chatterbox-cancel --speaker /path/to/reference.wav --reference-cancel
```

On an M4 Max, float32 PCM matched the baseline byte for byte in each run.
Five cancels targeted the same elapsed offsets inside the last decoder step
before and after the change. Each result below is the time from raising the
byte to the step's return.

| Backend | Offsets (ms) | Baseline (ms) | v1.2.0-5 candidate (ms) |
| --- | --- | --- | --- |
| CPU, 1 thread | 450, 1125, 1800, 2475, 3150 | 35.5, 227.7, 15.0, 316.7, 377.7 | 12.9, 10.4, 34.1, 7.7, 20.4 |
| CPU, 2 threads | 230, 575, 920, 1265, 1610 | 66.2, 103.4, 60.7, 170.8, 163.3 | 7.3, 16.1, 21.4, 10.2, 18.4 |
| Metal | 37, 92.5, 148, 203.5, 259 | 4.5, 4.0, 32.4, 20.2, 14.5 | 4.0, 4.1, 30.9, 20.3, 14.6 |

The table compares baseline `6fdc6fe827010aeb5924714bdb18c262be6318f0`
with the candidate on the same host and weights. The baseline uses five CPU
trials and three Metal trials. The candidate uses three in each lane. Decode
times are medians. Largest chunk is the worst observed, including the final
tail. Eval overhead is the median paired percentage difference from a decode
without an eval callback. A separate paired comparison with the base on two
CPU threads measured a 3.4% longer audio decode.

| Backend | Decode (ms) | Largest chunk (ms) | Chunks | Eval overhead |
| --- | ---: | ---: | ---: | ---: |
| CPU, 1 thread | 4631.0 → 4383.9 | 438.4 → 128.6 | 20 → 122 | +0.8% → -0.1% |
| CPU, 2 threads | 2331.8 → 2360.0 | 221.9 → 72.6 | 20 → 122 | +0.2% → +0.9% |
| Metal | 377.6 → 375.1 | 51.4 → 50.7 | 20 → 20 | +1.5% → +1.0% |

The Pixel 9 Pro rerun requires the published runtime and the downstream Dart
integration. CUDA and Vulkan buffer type classification was checked in the
pinned source. Their audio decoders were not exercised on hardware here.
