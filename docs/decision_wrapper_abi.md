# Decision labels and scalar pool-span scores

The next wrapper rebuild adds six C exports to
[`llama_dart_wrapper.h`](../src/llama_dart_wrapper.h) on llama.cpp v1.2.0
(`7b923e60af99239b876f33c192b736623ab573cf`). The exports and enum are
additive. Bindings that support older libraries can resolve the two label
exports and four span exports as separate optional groups.

| Export | Contract |
| --- | --- |
| `llama_dart_model_decision_label_count` | Label count, zero for a model without labels, or `-1` for an invalid argument or unrepresentable count. |
| `llama_dart_model_decision_label` | Length in bytes, excluding NUL. Query with zero capacity. A positive capacity copies at most capacity minus one bytes and appends NUL. Retry with length plus one to get a complete UTF-8 string. Invalid input or an absent index returns `-1` without writing. |
| `llama_dart_batch_ext_set_pool_span` | Assigns a positive ID to an existing batch entry. Zero clears the assignment. |
| `llama_dart_batch_ext_set_pool_span_type` | Assigns a wrapper span role to a positive ID. An option belongs to the preceding question. |
| `llama_dart_context_n_spans_max` | Count limit per microbatch. IDs may be sparse. Zero means a null context or caught exception. |
| `llama_dart_get_pool_span_score` | Copies one float from a stored span. Returns `OK` (0), `INVALID_ARGUMENT` (-1), `UNSUPPORTED` (-2), `MISSING` (-3), or `LLAMA_DART_STATUS_EXCEPTION`. Only `OK` writes to the destination. |

The batch setters return `false` for invalid arguments or caught exceptions.
The model and context reads block after exit teardown. A label or score read
that catches an exception returns `LLAMA_DART_STATUS_EXCEPTION` and records
the last error. Ordinary validation failures do not set a last error.

The score getter requires `llama_model_n_embd_out(model) == 1` and
`LLAMA_POOLING_TYPE_NONE`. Under NONE pooling at this pin, the Clef family
and vLLM Decision 2 are the only graph producers of stored span rows, and
they each store one float per row. Model metadata alone does not establish
that a span exists or that its storage matches the declared width. General
vector pooling is outside this ABI. Each llama.cpp upgrade must recheck the
producers of stored span rows under NONE pooling as well as the staging
declarations checked at configure time. The score read holds the exit work
guard through the upstream synchronization and copy.

Use a live context exclusively for a batch and its results. Mark its tokens
for embedding output, assign each span to one contiguous run in a sequence,
keep the batch within one microbatch, and decode. The getter returns
`MISSING` for zero or a positive ID with no stored row. A span count limit is
independent of the numeric value of an ID.

## Tests

The wrapper contract targets cover the C header, generated GGUF labels,
argument checks and exit teardown without downloading a model. An opt-in
real-model run exercises all six exports with the tiny Nemotron, Clef and
vLLM Decision 2 GGUFs:

```sh
path/to/build/llamadart_decision_api_test cpu nemotron.gguf clef.gguf kai.gguf
path/to/build/llamadart_decision_api_test metal nemotron.gguf clef.gguf kai.gguf
```

The Metal run selects the Metal device for offload. The CPU run supplies
an empty device list. Both use two CPU threads.
