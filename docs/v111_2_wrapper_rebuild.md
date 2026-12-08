# v1.1.1-2 wrapper rebuild

Candidate wrapper contract for llama.cpp v1.1.1
(`1579b02545274244eb159d204218d8dfab37baf0`). The pin and carried patches are
unchanged.

## Consumer ABI delta

| Model type | Opt-in bit | Contract |
| --- | --- | --- |
| `LLAMA_DART_TTS_MODEL_TYPE_KOKORO = 6` | `0x40` | [Kokoro text-to-speech](tts_kokoro.md) |
| `LLAMA_DART_TTS_MODEL_TYPE_VOXCPM2 = 7` | `0x80` | [VoxCPM2 text-to-speech](tts_voxcpm2.md) |

`llama_dart_tts_supported_model_types()` reports `0xfe` at this pin.
Use that export to intersect the build's supported types with the
consumer's accepted types. Existing masks report the new families as
`UNKNOWN`. The required export inventory remains at 129 and the TTS API
version remains at 1. Bindings add the enum values with the existing
function signatures, structs and statuses.
