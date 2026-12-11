# v1.1.1-3 wrapper rebuild

Candidate wrapper ABI for llama.cpp v1.1.1 at
`1579b02545274244eb159d204218d8dfab37baf0`. The upstream pin and carried patches
are unchanged. The required export inventory grows from 129 to 131.

| Export | ABI additions and binding behavior |
| --- | --- |
| `llama_dart_set_control_vectors` | `struct llama_dart_control_vector` and `enum llama_dart_control_vector_status`. Resolve the symbol optionally. Runtimes without it have no control-vector support through the wrapper. |
| `llama_dart_mtmd_supports_image_token_budget` | `enum llama_dart_image_token_budget_status`. Resolve the symbol optionally. Runtimes without it have no image-token budget support through the wrapper. |

Sync the header and regenerate bindings when adopting the rebuild. Map
`CONTEXT_UNUSABLE` to context disposal and distinguish `OUT_OF_RANGE` from
`UNSUPPORTED`. The existing Gemma 4 maximum-only export keeps its contract.

- [Control-vector contract](control_vectors.md)
- [Image-token budget contract](image_token_budget.md)
