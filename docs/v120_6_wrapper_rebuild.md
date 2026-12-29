# v1.2.0-6 diffusion language model sessions

[llamadart-native#299](https://github.com/leehack/llamadart-native/issues/299)
adds denoising sessions for diffusion language models. This rebuild uses
llama.cpp `v1.2.0` (`7b923e60af99239b876f33c192b736623ab573cf`) with the
existing patches.

## Consumer ABI delta

The change is additive. Existing exports, struct layouts and status values are
unchanged.

- `LLAMA_DART_DIFFUSION_API_VERSION` 1.
- Opaque `struct llama_dart_diffusion`.
- Enums `llama_dart_diffusion_status`, `llama_dart_diffusion_algorithm`,
  `llama_dart_diffusion_schedule` and `llama_dart_diffusion_state`.
- Structs `llama_dart_diffusion_info`, `llama_dart_diffusion_params` and
  `llama_dart_diffusion_progress`, each starting with `struct_size`.
- Exports `llama_dart_diffusion_api_version`, `_params_default`, `_get_info`,
  `_init`, `_step`, `_read_tokens`, `_cancel`, `_set_cancel_flag`,
  `_last_error` and `_free`.

A consumer resolves these optionally and reports diffusion generation as
unsupported on older runtimes. See
[diffusion language model sessions](diffusion_generation.md).
