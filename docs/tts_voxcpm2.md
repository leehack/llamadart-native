# VoxCPM2 text-to-speech

VoxCPM2 is an opt-in TTS generator on the llama.cpp v1.1.1 pin
(`1579b02545274244eb159d204218d8dfab37baf0`). It generates 48 kHz mono float
PCM with 7,680 samples per frame (160 ms).
See [llamadart-native#219](https://github.com/leehack/llamadart-native/issues/219).

## ABI delta

| Change | Detail |
| --- | --- |
| `LLAMA_DART_TTS_MODEL_TYPE_VOXCPM2 = 7` | Opt in with `1u << 7` in the accepted model types mask. A caller without the bit sees `UNKNOWN`. |
| `SPEAKER_REFERENCE` | Available when the projector has the speaker encoder. |
| ABI | TTS API version 1, with the existing exports, structs and statuses. |

## Input and generation

Pass text in the language to be spoken. A prefix such as
`(A calm male narrator)` guides voice design. A speaker-reference request
takes audio bytes. Upstream resamples the reference to 16 kHz and uses at
most 30 seconds. The wrapper returns `UNSUPPORTED` for a named voice, a
request language or reference audio on a projector without the encoder.

VoxCPM2 uses a second llama.cpp context owned by its generation state. It
generates frames from the hidden state. The seed controls flow noise and the
validated request sampler fields have no effect. The model's stop head and
internal frame limit can end generation first. The wrapper sets `truncated`
when its `max_frames` cap ends generation. For example, a cap of 8 frames
produces 61,440 samples when it truncates.

The wrapper uses the model's flow temperature, CFG scale and Euler steps.
This interface does not expose those settings, speaker transcripts,
continuation mode or retries for short prompts that run on. Use a sentence
or more for the local smoke.

## Artifacts and local smoke

[ggml-org/VoxCPM2-GGUF](https://huggingface.co/ggml-org/VoxCPM2-GGUF/tree/7ea3060b0878d56dc14325b24daadd18de7a943c)
at `7ea3060b0878d56dc14325b24daadd18de7a943c`, Apache-2.0.

| File | SHA-256 |
| --- | --- |
| `VoxCPM2-Q8_0.gguf` | `b09cd3afab454f23922632fd474aa0d5d667e128e8bf36e81e77ec7e71fac64b` |
| `mmproj-VoxCPM2-BF16.gguf` | `2d0be367461d11e12a8544487491936a8f1d61d70d5313bb25dd50a4693be2ee` |

Build a Release configuration with `LLAMADART_BUILD_TTS_SMOKE=ON` and
`GGML_METAL=ON`.

```sh
build/tts-smoke/llamadart_tts_voxcpm2_smoke MODEL MMPROJ OUT_PREFIX --speaker REFERENCE.wav --gpu
```

Use a speech WAV of around 10 seconds for the speaker-reference check. The
smoke checks the accepted mask, capabilities, seeded repeats, voice design
and speaker reference, frame truncation, reuse, cancellation, freeing a live
task and sequence cleanup. It writes `OUT_PREFIX-default.wav`.

The weights occupy about 3.6 GB. The upstream CPU-only voice-design control
passed. The CPU-only cloning control was stopped after 20 minutes without
audio. Run the complete wrapper smoke on Metal. The local evidence covers macOS arm64.

On macOS arm64 (Apple M4 Max), the Metal smoke passed with a 10-second
24 kHz mono speaker clip. The default prompt, “Hello from Llama Dart. How
are you today?”, produced 19 frames and 145,920 samples. Start took 0.233 s,
the default synthesis took 2.786 s, and the complete smoke peaked at 4.13 GB
RSS. Qwen3-ASR-0.6B Q8_0 transcribed the default WAV as “Hello from Lama
Dart. How are you today?” The `model-tts-voxcpm2` teardown probe passed with
a live generation state.

## Streamed PCM

The wrapper refuses streaming. On Metal, qualifying the upstream
two-frame decode window produced matching lengths and incrementally readable
PCM. The samples differed from plain synthesis, which decodes in batches of
up to 16 frames.

| Request | Samples in each run | Growth steps | Max absolute sample difference |
| --- | ---: | ---: | ---: |
| Natural stop | 145,920 | 10 | 0.00112342834 |
| Cap of 7 frames | 53,760 | 4 | 0.000622212887 |

Both runs differed at sample 0. Track completed PCM parity in
[llamadart-native#300](https://github.com/leehack/llamadart-native/issues/300).
