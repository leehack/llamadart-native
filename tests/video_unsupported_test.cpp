#include "llama_dart_wrapper.h"
#include "video_test_support.h"

int main() {
  llama_dart_video_support support{sizeof(support), true, true, true};
  VIDEO_CHECK(llama_dart_video_get_support(nullptr, &support) ==
              LLAMA_DART_VIDEO_STATUS_UNSUPPORTED);
  VIDEO_CHECK(!support.process_launch && !support.ffmpeg_found &&
              !support.ffprobe_found);
  llama_dart_video_status status = LLAMA_DART_VIDEO_STATUS_OK;
  VIDEO_CHECK(!llama_dart_video_open(nullptr, "video.y4m", nullptr, 0, nullptr,
                                     &status));
  VIDEO_CHECK(status == LLAMA_DART_VIDEO_STATUS_UNSUPPORTED);
}
