# v1.2.0-4 GPU exit wait and device queries

[llamadart-native#375](https://github.com/leehack/llamadart-native/issues/375)
tracks a crash when C `exit()` runs an NVIDIA driver's teardown while
llama.cpp still uses that driver. The rebuild keeps llama.cpp `v1.2.0`
(`7b923e60af99239b876f33c192b736623ab573cf`) and adds two wrapper exports
for [llamadart-native#376](https://github.com/leehack/llamadart-native/issues/376).

## Linux host contract

The wrapper arms after discovering a GPU device and entering a guarded
creator or device query, or tracking an object. C exit then waits for guarded
work on other threads, including a GPU batch and frees. From then on it
refuses new guarded GPU work, also after the wait. The device query reports
`LLAMA_DART_GPU_EXITING`, and the other guarded calls report the last error
`the process is exiting`. A speech session refused this way keeps its device
resources, because releasing them would use the driver again. Model progress
and supported evaluation cancellation callbacks can stop their work sooner. A
GPU batch that cannot cancel runs to completion within the wait.

The handler waits for a quiet interval of 250 ms after the last waited call
ends, including any guard that enters during this interval. The maximum
delay is the configured wait plus 250 ms, 5.25 s by default. With a
configured wait of zero the quiet interval still applies. The handler
returns at the deadline even if work is still in flight. It leaves live
objects to the host and lets libc run host callbacks, flush output and
return the original exit status.

A context created from a model with an explicit empty device list, no buffer
overrides and no paired context can decode, encode or process without being
waited for or cancelled. A native host's enclosing begin/end scope still
counts toward the wait. A default device list with zero offloaded layers
can use driver-owned host memory for weights, the CPU scheduler and outputs.

The wrapper registers again after tracked device-object creation and during
the first 16 guarded evaluations per context, projector, scheduler, speech
session and speculative session. Sessions count input, generation and output
graphs apart, because they can reach the later ones after many evaluations of
the first. Speech input counts only the steps that can reach a new encoder
graph, because most steps just buffer audio. It also registers after guarded
work if a library has been loaded or at least 10 seconds have passed since
the last registration. This puts the wrapper ahead of driver handlers already
registered at those points, without registering on every steady-state decode.

Hosts still stop and join their workers, shut down Dart isolates or Flutter,
and await finalizers before calling C exit. The wait covers guarded work
after arming, up to the deadline. It cannot cover a newer driver handler
registered during the in-flight batch, a late driver registration before
the wrapper's next registration, or work outside its guards and settle
window. A free started after the wait returns and an unguarded raw C scope
opened during shutdown remain outside the guarantee.

Calling C `exit()` from a Dart isolate via FFI can abort the VM while another
isolate in the same group runs Dart code. In Dart 3.13.1, the thread-local
`OSThreadPtr` destructor frees the calling isolate's `dart::Thread` while the
isolate still references it. Another isolate's garbage collection can then
visit freed handles and abort at `runtime/vm/handles_impl.h:39`. Thread-local
destructors run before the exit handlers, so reordering handlers cannot help.
The 250 ms settle interval gives garbage collection more time to hit the bug.
Parking guarded calls still leaves isolates free to run Dart code and hangs
hosts whose exit handlers join a parked worker.

This shutdown limit was reproduced without llama.cpp on macOS arm64 with
Dart 3.13.1 in JIT and AOT. The original Linux failure matches the Dart source
and the macOS results. The standalone reproduction was run only on macOS,
outside Flutter.
[llamadart-native #384](https://github.com/leehack/llamadart-native/issues/384)
[llamadart #977](https://github.com/leehack/llamadart/issues/977).

Linux without an admitted GPU, Android, Apple, and Windows keep their existing
exit behavior for previously exported calls. Explicit teardown still has its
own object-freeing contract.

## Guarded GPU device queries

`llama_dart_gpu_device_count` counts discrete and integrated GPUs in ggml
registry order. `llama_dart_gpu_device_get_info` copies the indexed GPU's
name and description as bounded UTF-8 strings, its type and memory into a
caller-sized struct. A zero-device GPU registration is reported separately
from an absent GPU registration.

The queries do not load backend modules. A first registry read can initialize
statically linked backends such as Metal. On Linux, the existing exit admission
probe reads cached Vulkan and CUDA types before arming. The query reads and
copies device details while counted by the exit guard. Vulkan memory reads
query the physical device without creating a logical device. On Apple the
guard also holds teardown during the first registry read, with no model or
context tracked. That wait ends at the configured limit, 5 s by default.

## Verification

The glibc arm64 stand-in runs through the production registry and uses a
synthetic GGUF. It checks registration order, per-object registration,
late-call refusal, nested work, preserved host callbacks and buffering,
CPU-only evaluations, the wait deadline, a free entering during settling, and
speech and draft sessions.

Hardware runs used one NVIDIA L4 with driver 580.196.07 on x86-64 Ubuntu,
Qwen text generation, and C `exit()` while another thread was inside
llama.cpp. The fixed build is `d7552faa`. The later commits add the device
queries, which were not run on this hardware, and change speech input
tracking and this document.

| Case | Before | Fixed |
| --- | --- | --- |
| Vulkan decode, warmed up | 3 of 3 crashed | 5 of 5 clean |
| Vulkan decode, zero offloaded layers, default devices | 3 of 3 crashed | 3 of 3 clean |
| Vulkan loaded, explicit empty device list | 3 of 3 clean | 3 of 3 clean |
| Vulkan during model load | 2 of 2 crashed | 6 of 6 clean |
| Vulkan first decode | not run | 3 of 3 clean |
| Vulkan idle | not run | 3 of 3 clean |
| CUDA decode and model load | 8 of 8 clean | 14 of 14 clean |
| CUDA first decode | not run | 3 of 3 clean |
| Dart app, Vulkan, C exit during generation | not run | 8 of 8 clean |
| Dart app, CUDA, C exit during generation | not run | 3 of 3 clean |
| Dart app, idle, Dart `exit`, and dispose first | not run | 3 of 3 clean |

CUDA did not crash without the fix, so those rows only show no regression.
Exit during a warmed-up Vulkan decode took about 335 ms, and exit with an
explicit empty device list stayed at about 30 ms.

Registration traces on the preceding commit `4e2d0360` show why the wrapper
registers again: the Vulkan driver adds an exit handler inside the first
decode and 1,668 more while a model loads. CUDA added its handlers only when
the backend loaded.

Speech, projector and speculative sessions, other drivers and other GPUs were
not run on hardware. The stand-in covers their registration.
