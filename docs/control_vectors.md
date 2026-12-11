# Control-vector replacement

`llama_dart_set_control_vectors` loads GGUF directions and applies their
weighted sum to a llama.cpp context. Pass all the files that should contribute
to the sum in one call. Each call replaces the whole set and zeroes layers
that the new files omit. Pass zero files to clear the set.

Bounds are inclusive and 1-based. A nonpositive start defaults to 1 and a
nonpositive end defaults to the model's layer count. llama.cpp steers layers
1 through `n_layer - 1`. It accepts a direction for `n_layer` and ignores it.
A model with fewer than two layers or a range with no steerable layers is
rejected. Clearing ignores the bounds.

| Status | Effect |
| --- | --- |
| `OK` (0) | The new vectors are active, or the set is cleared. |
| `REJECTED` (-1) | The previous vectors stay active and the context stays usable. `llama_dart_last_error` describes the rejection and identifies a bad file by its 1-based vector index. |
| `CONTEXT_UNUSABLE` (-2) | The native apply step failed. Free the context. |

Each file's header is checked before its data is loaded: malformed files,
tensor data past the end of the file, tensors that are not F32 directions of at
most `n_embd` elements, and a non-finite scaled sum are `REJECTED`.
The layer suffix uses decimal digits with optional leading zeros.

Require `llama_dart_control_vector_api_version() >= 1` for regular-file
validation and path-argument handling. The wrapper opens each file once and
refuses pipes without waiting for data. Errors and log callbacks omit the
filename argument when a file is missing, unreadable or invalid.

The call is guarded against exit teardown. Concurrent calls on one context, and
calls during a decode on it, are unsupported. Tokens already decoded keep their previous steering. Clear the
context's memory and decode those tokens again to apply the new vectors.

In the synthetic CPU regression, A steers layers 1 and 2 and B steers layer 1.
The maximum logit difference compares B after A with B on a fresh context.

| Replacement | Without zero padding | With zero padding |
| --- | ---: | ---: |
| A, clear, B | 0.0661 | 0 |
| A, B | 0.0661 | 0 |

The native test checks both sequences with a tolerance of `1e-4`. It also
checks clearing, weighted summation, layer bounds, validation before applying,
and the result of an injected apply failure.
