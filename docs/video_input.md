# Desktop video input

The owner wrapper exposes version 1 of the `llama_dart_video_*` API. It uses
the public decoder hook in llama.cpp v1.2.0. The model's mtmd helper still selects
frames, formats timestamps and groups the LFM3-Omni soundtrack.

## Runtime requirements

`LLAMADART_VIDEO_SUBPROCESS` defaults on for macOS, Linux and Windows desktop
builds. Every build exports the same symbols. A build with the feature off
reports `UNSUPPORTED`. Android and iOS disable it. Web does not use this ABI.

Install `ffmpeg` and `ffprobe` and put their directory on `PATH`. The wrapper
searches absolute PATH entries in order. Native callers may supply a single
absolute UTF-8 directory through `ffmpeg_dir`. `llama_dart_video_get_support`
reports whether subprocesses are compiled in and whether each tool was located.
The probe runs neither tool. Launch failures, including OS permission failures,
are reported separately from missing tools. A projector also needs vision
support. Wrapper builds disable the upstream built-in decoder.
`mtmd_helper_get_capabilities().video` is always false in these builds.
Use `llama_dart_video_get_support` to query the wrapper's video support.

The session takes one regular local file or a nonempty byte buffer. On macOS
and Linux the wrapper copies buffer input into memory and feeds it over a
pipe. On Windows it writes buffer input in cancellable chunks to a single
exclusive file in the session's private temporary directory. The staging
file and directory use an explicit ACL for the current process user. The
wrapper only stages on volumes that support persistent ACLs. FFmpeg runs
with that directory as its working directory and reads `file:input`.
Wide-character paths support Unicode. If the configured temporary path is too
long for the child working directory, the wrapper tries a shorter per-user
location. A staging write failure returns `DECODE_FAILED`. The session rejects
RIFF WebP as video and invokes the resolved tool directly by absolute path.
The `file:<path>` argument selects FFmpeg's local file protocol. FFmpeg's
demuxers still interpret media-specific inputs, including
`%d` patterns in image sequences. Stderr goes to the null device so output
pressure and diagnostics that contain paths stay out of the wrapper. The
installed decoders parse the media with the app's OS permissions.

## WebP images

`llama_dart_mtmd_bitmap_init_from_buf` and `llama_dart_mtmd_bitmap_init_from_file`
recognize WebP by its RIFF/WEBP signature. On desktop they use the same
process handling as video, including Windows private staging of the image
bytes. The decoder reads one frame, with a single 10-second deadline across
staging, probing and frame decoding. The probe rejects dimensions above
16,384 pixels per side before allocating a frame. Animated WebP returns the
first frame when the installed FFmpeg can decode it. Unavailable tools, failed decodes,
timeouts and builds without subprocess support return `NULL`.

Other image and audio formats are decoded in process. Invalid inputs and
video return `NULL` from these constructors without starting a tool. Pass
video to `llama_dart_video_open`.

## Call sequence

Initialize `struct_size` on the input parameters and output structs. The
default builder fills the parameter size and sets 4 fps, a 5 s timestamp
interval, a 10 s no-progress deadline, 256 frames and 256 MiB of decoded data.
A model may override FPS. Decoded bytes count retained RGB and soundtrack PCM.
The byte limit also bounds single frame allocation and the initial soundtrack
read. Set either limit to zero to disable that limit. A limit violation returns
`LIMIT_EXCEEDED`. Session errors never include the input path.

1. Call `llama_dart_video_open` with a vision projector. It probes stream
   metadata, decodes the soundtrack if the model uses it, and starts the frame
   process. Probe values and FFmpeg filters use dot decimals. Upstream
   timestamps use dot decimals on POSIX and the calling locale on Windows.
   Use `llama_dart_video_get_info` for the selected dimensions and FPS.
2. Call `llama_dart_video_step` until `END`. Each successful step keeps one
   helper item (frame, timestamp text or PCM). A partial frame, a stream with
   no frame or a stalled child reports an error instead of `END`.
3. Call `llama_dart_video_take_bitmap` once. Place the lazy bitmap at the
   video's media marker and call `llama_dart_mtmd_tokenize`. Tokenization
   replays in-memory items and consumes the bitmap's contents. A second
   expansion returns mtmd error 2.
4. Free the bitmap with `mtmd_bitmap_free`, then free the session with
   `llama_dart_video_free`. Keep the projector alive through tokenization.

Serialize session use and lifetime operations. `llama_dart_video_cancel` can
request cancellation from another thread while the session is alive. A
caller-owned atomic byte also works inside `open` and `step`. Keep the byte
alive until the session releases it or it is detached between calls. An idle
session observes cancellation at its next step, or releases its child at free.

## Shutdown and limits

An active subprocess wait polls for cancellation every 20 ms. The call on the
decode thread returns within 250 ms of cancellation. At process teardown it
cleans up the child and releases its exit registry slot within 250 ms, then the
thread parks as required by the exit guard. This applies to WebP decoding as
well. Teardown also frees sessions idle between steps. The timing budget
applies to wrapper-controlled pipe waits and cleanup. OS scheduling, process
creation, filesystem operations, and a child
stuck in an uninterruptible kernel operation can extend completion. POSIX reaps
for up to 200 ms in the guarded call and retries outstanding reaps on later
spawns and frees. Windows assigns the suspended process to a job before
resuming it and cancels outstanding local pipe requests during cleanup.
Windows attempts to delete the staged input and its private directory after
the last child that can use them exits. The 20 ms retry uses a high-resolution
timer where available and makes a final attempt after waking. If the retry
fails or the host exits with a session open, the input bytes and directory can
remain in the user's temp location. Later decoder launches or session cleanup
in the same process retry a deferred deletion. If no retry succeeds before the
host exits, the remnants stay until the user or operating system removes them.

The child inherits only standard input, output and error. Linux source
builds require `posix_spawn_file_actions_addclosefrom_np` to enable the
subprocess API. Shipped Linux bundles require glibc 2.38 or newer.

POSIX cleanup peeks at the session's own PID without reaping, signals its
process group, and reaps only that PID. On Linux the wrapper uses a pidfd to
signal the leader when the kernel provides one. If another host waiter already
reaped the leader, the wrapper treats `ECHILD` as reaped and sends no numeric
signal. A descendant in that case sees closed pipes at its next I/O. A
concurrent host-wide waiter can still reap the leader between the successful
peek and the numeric group signal. If the old group is empty and the OS reuses
its ID in that window, the group signal may reach the reused group.
This also applies to the direct leader signal on a system without pidfds.

If a Linux host terminates without running teardown, pipe closure reaches
ffmpeg on its next I/O. A child that has stopped doing I/O can outlive the
host. Windows closes the job when the host dies, and macOS runs wrapper
teardown on normal C `exit()`.
