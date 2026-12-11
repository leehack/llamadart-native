# v1.1.1-4 wrapper rebuild

Wrapper candidate for llama.cpp v1.1.1 at
`1579b02545274244eb159d204218d8dfab37baf0`. The upstream pin and carried
patches are unchanged. The required export inventory grows from 131 to 133.

| Export | Return value |
| --- | --- |
| `llama_dart_control_vector_api_version` | `1` |
| `llama_dart_image_token_budget_api_version` | `1` |

When enabling control vectors or image-token budgets, llamadart requires the
corresponding operation and an API version of at least 1, first provided by
this rebuild. The version check rejects v1.1.1-3 for those features.

Control-vector replacement and both projector budget probes open a single
regular-file handle for each GGUF. They refuse pipes without waiting for data.
The control-vector reader preserves the pinned loader's floating-point
accumulation order and requires decimal layer suffixes, including aliases
with leading zeros.

Diagnostics omit the caller's filename argument. The GGUF parser may still
include metadata keys and tensor names from the file contents.

- [Control-vector contract](control_vectors.md)
- [Image-token budget contract](image_token_budget.md)
