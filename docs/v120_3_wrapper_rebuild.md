# v1.2.0-3 wrapper rebuild

This candidate keeps llama.cpp v1.2.0 at
`7b923e60af99239b876f33c192b736623ab573cf`. It adds 11
`llama_dart_video_*` symbols with API version 1 and extends no existing ABI
types. The subprocess is the user's own desktop FFmpeg installation. The
[video session contract](video_input.md) covers feature detection, input
limits and teardown. The new exports report unsupported on builds where
subprocess launch is disabled.
