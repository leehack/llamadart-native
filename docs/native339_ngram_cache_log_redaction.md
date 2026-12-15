# N-gram cache path redaction

Patch 0012 covers [native #339](https://github.com/leehack/llamadart-native/issues/339)
on llama.cpp v1.1.1 (`1579b02545274244eb159d204218d8dfab37baf0`).
The common logger formats speculative cache paths before it queues the
messages. Those messages go directly to its worker, bypassing the wrapper's
llama.cpp log callback.

The patch replaces the static and dynamic paths in the configuration trace,
the static and dynamic open errors, the missing dynamic cache warning, and
the dynamic save message with `<ngram-cache-path>`. The trace still shows
`none` for an unset path. Cache loads and saves use the caller's original paths,
and fatal cache-open errors keep their existing behavior.

The model-free `llamadart_speculative_ngram_cache_log_*` CTest cases cover
unset paths, creation of a missing dynamic cache, a missing static cache, and a
dynamic cache whose path cannot be resolved. Run them with:

```sh
ctest --test-dir <build> -R '^llamadart_speculative_ngram_cache_log_' --output-on-failure
```

The pinned unpatched build exposed the synthetic paths in the three configured
cases. The patched build passed all four. Removing patch 0012 from the build
restored the same leaks. The CMake patch series also checks for the replacement
literal in Android's `libllama-common.so` and Apple's `libllamadart.dylib`.

Retire 0012 when unpatched pinned upstream passes the same privacy cases.
If upstream uses a different replacement, update the expected diagnostics
while retaining the checks that paths stay private and the cache file is
created at the requested location.
