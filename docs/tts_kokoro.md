# Kokoro-82M text-to-speech

Kokoro is an opt-in TTS generator on the llama.cpp v1.1.1 pin
(`1579b02545274244eb159d204218d8dfab37baf0`). It encodes a phoneme sequence
and decodes one completed utterance into 24 kHz mono float PCM. Synthesis
reports zero autoregressive frames and no truncation.
See [llamadart-native#210](https://github.com/leehack/llamadart-native/issues/210).

## ABI delta

| Change | Detail |
| --- | --- |
| `LLAMA_DART_TTS_MODEL_TYPE_KOKORO = 6` | Opt in with `1u << 6` in the accepted model types mask. A caller without the bit sees `UNKNOWN`. |
| Projector capabilities | `VOICE` when the projector has predefined voices. The projector-only probe also reports `LANGUAGE`. |
| Context-aware capabilities | `llama_dart_tts_get_info_for_context` and `llama_dart_tts_init_ext` enable `LANGUAGE` only if the backbone embeds a `tts` template. |
| ABI | TTS API version 1, with the existing exports, structs and statuses. |

## Input and voices

The wrapper renders the model's `tts` template with the supplied language and
the resolved voice name. With the published GGUF, the template converts
English text to phonemes using the dictionaries in the backbone. Without a
language, names starting with `a` or `b` select American or British English.
Other voices take phonemes when language is omitted. A backbone without a
`tts` template takes phonemes directly and refuses a language with
`UNSUPPORTED`.

The projector supplies 54 voices and lists `af_heart` first. The first voice
is the default. Names are case insensitive. An unknown voice or a request
with no usable default returns `INVALID_ARGUMENT`. Speaker audio and PCM
streaming return `UNSUPPORTED`.

Each prompt step encodes one segment of up to
`min(n_ctx_seq, n_ubatch, 512) - 2` phonemes. A seed controls vocoder noise.
The wrapper validates the request sampling fields. Kokoro has no
autoregressive sampler or frame cap. Speed and a raw-phoneme override for
English voices are outside this interface.

## Artifacts and local smoke

[ggml-org/Kokoro-82M-GGUF](https://huggingface.co/ggml-org/Kokoro-82M-GGUF/tree/ed4a98eab16351c7d803ff011e88267a5b036666)
at `ed4a98eab16351c7d803ff011e88267a5b036666`, Apache-2.0.

| File | SHA-256 |
| --- | --- |
| `Kokoro-82M-F32.gguf` | `be19298184f1a2577eb20e4689f1e2b315cbf474c39e113f192991fef3c85c6e` |
| `mmproj-Kokoro-82M-F16.gguf` | `071d20f53b7c5d64b08a24bff5dfb77c2ea0df843a7c6c2356998a735ec6929d` |

Build a Release configuration with `LLAMADART_BUILD_TTS_SMOKE=ON`:

```sh
build/tts-smoke/llamadart_tts_kokoro_smoke MODEL MMPROJ OUT_PREFIX [--gpu]
```

Omit `--gpu` to run both the backbone and projector on CPU. Allow up to 20
minutes on CPU for the full smoke, which includes a multi-segment synthesis
and cancellation during final decode. To run on Metal, build with
`GGML_METAL=ON` and pass `--gpu`.

The smoke exercises mask and capability checks, voice listing, seeded repeats,
voice and language selection, streamed and speaker-reference refusal, prompt
segmentation, cancel and reset. It writes `OUT_PREFIX-default.wav`.

On macOS arm64 (Apple M4 Max), the default prompt was “Hello from Llama
Dart. How are you today?” Both smokes passed, including two prompt steps for
the long input. Qwen3-ASR-0.6B Q8_0 transcribed both default WAVs as “Hello
from Lama Dart. How are you today?”

| Backbone and projector | Default samples | Start | Default synthesis | Smoke peak RSS |
| --- | ---: | ---: | ---: | ---: |
| CPU | 67,200 | 0.281 s | 33.008 s | 1.09 GB |
| Metal | 67,800 | 0.093 s | 0.802 s | 0.56 GB |

The opt-in `model-tts-kokoro` exit-teardown scenario passed on Metal.
