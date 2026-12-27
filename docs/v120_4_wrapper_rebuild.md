# v1.2.0-4 Linux GPU exit wait

[llamadart-native#375](https://github.com/leehack/llamadart-native/issues/375)
tracks a crash when C `exit()` runs an NVIDIA driver's teardown while
llama.cpp still uses that driver. The rebuild keeps llama.cpp `v1.2.0`
(`7b923e60af99239b876f33c192b736623ab573cf`) and its existing export list.

## Linux host contract

The wrapper arms after discovering a GPU device and entering a guarded
creator or tracking an object. C exit then waits for guarded work on other
threads, including a GPU batch and frees. From then on it refuses new
guarded GPU work with last error `the process is exiting`, also after the
wait. A speech session refused this way keeps its device resources, because
releasing them would use the driver again. Model progress and supported
evaluation cancellation callbacks can stop their work sooner. A GPU batch
that cannot cancel runs to completion within the wait.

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

The wrapper registers again after tracked device-object creation and
during the first 16 guarded evaluations per context, projector, scheduler,
speech session and speculative session. Sessions count input, generation
and output graphs apart, because they can reach the later ones after many
evaluations of the first. It also registers after guarded work if a
library has been loaded or at least 10 seconds have passed since the last
registration. This puts the wrapper ahead of driver handlers already
registered at those points, without registering on every steady-state
decode.

Hosts still stop and join their workers, shut down Dart isolates or Flutter,
and await finalizers before calling C exit. The wait covers guarded work
after arming, up to the deadline. It cannot cover a newer driver handler
registered during the in-flight batch, a late driver registration before
the wrapper's next registration, or work outside its guards and settle
window. A free started after the wait returns and an unguarded raw C scope
opened during shutdown remain outside the guarantee. A direct C exit with
live Dart isolates can independently abort the Dart VM.

Linux without an admitted GPU, Android, Apple, and Windows keep their existing
exit behavior. Explicit teardown still has its own object-freeing contract.

## Verification

The glibc arm64 stand-in runs through the production registry and uses a
synthetic GGUF. It checks registration order, per-object registration,
late-call refusal, nested work, preserved host callbacks and buffering,
CPU-only evaluations, the wait deadline, a free entering during settling, and
speech and draft sessions.

The earlier NVIDIA L4 Vulkan baseline crashed twice during GPU decode and
once with zero offloaded layers and the default device list. Idle, Dart
exit and dispose-then-exit controls were clean. Qualification of this rebuild
on the L4, including the Vulkan and CUDA first-decode, loading, and Dart
consumer cases plus driver registration traces, is pending.
