#pragma once

#include "llama_dart_wrapper.h"

#if defined(LLAMADART_TESTING)
extern "C" {
LLAMADART_API int llama_dart_test_video_live_children();
LLAMADART_API uint64_t llama_dart_test_video_last_pid();
}
#endif

#if defined(LLAMADART_TESTING)
extern "C" LLAMADART_API void
llama_dart_test_video_item(const llama_dart_video *video, size_t index,
                           const mtmd_bitmap **bitmap, const char **text);
#endif
