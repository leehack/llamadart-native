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

## Other consumer changes

- Linux ARM64 bundles ship `libggml-cpu.so` and
  `libggml-cpu-linux_armv8.2_2.so`. The separate ARMv8.6 module was retired.
  [CPU variants](linux_arm64_cpu_variants.md) · [#318](https://github.com/leehack/llamadart-native/pull/318)
- The default exit-teardown wait for in-flight guarded calls rose from
  2,000 ms to 5,000 ms. `llama_dart_exit_set_wait_ms` overrides the default.
  [#309](https://github.com/leehack/llamadart-native/pull/309)
- `llama_dart_model_load_from_fd` closes its duplicate descriptor before
  constructing diagnostics for setup failures.
  [Descriptor ownership](model_load_from_fd.md) · [#303](https://github.com/leehack/llamadart-native/pull/303)
