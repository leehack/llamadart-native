# v1.2.0-7 cleanup after a Vulkan device loss

[llamadart-native#385](https://github.com/leehack/llamadart-native/issues/385):
freeing a context after the Vulkan device was lost, for example to a Windows
GPU timeout, ended the process. This rebuild uses llama.cpp `v1.2.0`
(`7b923e60af99239b876f33c192b736623ab573cf`) with patches 0016 to 0018 added
([details](../patches/llama.cpp/README.md#cleanup-after-a-vulkan-device-loss)).

## Consumer ABI delta

One new export; existing exports, struct layouts and status values are
unchanged.

- `bool llama_dart_gpu_device_lost(void)`: whether a Vulkan device was lost
  since the process started. A consumer resolves it optionally.

A model load or context creation that fails because of the loss returns `NULL`
without a last error, and a projector evaluation returns mtmd's own error
status, since upstream catches the exception itself. The new export tells such
a failure apart once `llama_dart_set_log_level` was called,
at any level.

## After a loss

| Object or work | Result |
| --- | --- |
| Decode, encode, projector evaluation, result reads | Fail as before |
| Contexts, models, projectors, speculative drafts, backends | Can be freed |
| New Vulkan contexts | Fail until the process restarts |
| New CPU-only models and contexts | Work |

A loss during the rollback probe of a new MTP draft session returns `NULL` with
the loss as last error; `v1.2.0-6` ended the process there. A loss while its
draft context is created returns `NULL` without one, like any other context.

Not covered: several Vulkan GPUs in tensor split mode, where ggml aborts on
its own worker threads.

Windows builds compile the two patched llama.cpp sources with `/EHsc-`. Under
the default `/EHsc`, MSVC and clang-cl drop a catch around an `extern "C"`
call, as [v0.6.0-1](v060_1_wrapper_rebuild.md) describes for the wrapper.
