# v1.1.1-5 wrapper rebuild

Wrapper rebuild for llama.cpp v1.1.1 at
`1579b02545274244eb159d204218d8dfab37baf0`. It adds carried patch 0011. The
required export inventory stays at 133, and no struct or signature changes.

## Changes since v1.1.1-4

- Model, split-shard, memory-fit, LoRA, projector and bitmap load diagnostics
  keep only the basename of the caller's path ([#338](https://github.com/leehack/llamadart-native/pull/338)).
  This applies to output that goes through the wrapper logger.
  `llama_dart_set_log_level` now installs that logger on MTMD as well as
  llama.cpp and ggml ([#341](https://github.com/leehack/llamadart-native/pull/341)).
  A consumer that sets the upstream loggers itself receives upstream
  diagnostics.
- Patch 0011 declines 4-D F16 x F32 matrix multiplication in KleidiAI, which
  left later batches unwritten on SME2 ([#335](https://github.com/leehack/llamadart-native/pull/335)).
- The build fails when the compiled TTS model types differ from what the
  upstream headers require ([#325](https://github.com/leehack/llamadart-native/pull/325)).

- [Carried patch 0011](../patches/llama.cpp/README.md#kleidiai-f16-batches)
- [Live ASR contract](asr_stream.md)
