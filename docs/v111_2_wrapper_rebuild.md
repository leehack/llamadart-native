# v1.1.1-2 wrapper rebuild

Candidate wrapper contract for llama.cpp v1.1.1
(`1579b02545274244eb159d204218d8dfab37baf0`). The pin and carried patches are
unchanged.

## Consumer ABI delta

| Model type | Opt-in bit | Contract |
| --- | --- | --- |
| `LLAMA_DART_TTS_MODEL_TYPE_KOKORO = 6` | `0x40` | [Kokoro text-to-speech](tts_kokoro.md) |

`llama_dart_tts_supported_model_types()` reports `0x7e` at this pin.
Use that export to intersect the build's supported types with the
consumer's accepted types. Existing masks report the new family as
`UNKNOWN`. The required export inventory remains at 129 and the TTS API
version remains at 1. Bindings add the enum value with the existing
function signatures, structs and statuses.
