#include "llama_dart_wrapper.h"
#include "video_test_support.h"

int main(int argc, char **argv) {
  using namespace video_test;
  VIDEO_CHECK(argc == 3);
  llama_dart_video_support support{sizeof(support), true, true, true};
  VIDEO_CHECK(llama_dart_video_get_support(nullptr, &support) ==
              LLAMA_DART_VIDEO_STATUS_UNSUPPORTED);
  VIDEO_CHECK(!support.process_launch && !support.ffmpeg_found &&
              !support.ffprobe_found);
  llama_dart_video_status status = LLAMA_DART_VIDEO_STATUS_OK;
  VIDEO_CHECK(!llama_dart_video_open(nullptr, "video.y4m", nullptr, 0, nullptr,
                                     &status));
  VIDEO_CHECK(status == LLAMA_DART_VIDEO_STATUS_UNSUPPORTED);

  const auto dir = fs::u8path(argv[1]);
  const auto log = dir / "argv.log";
  const auto path = dir / "image.webp";
  const std::vector<unsigned char> webp = {
      'R', 'I', 'F', 'F', 4, 0, 0, 0, 'W', 'E', 'B', 'P'};
  fs::create_directories(dir);
  fs::remove(log);
  write(path, webp);
  env("PATH", argv[2]);
  env("FAKE_FFMPEG_ARGV_LOG", log.u8string());
  env("FAKE_FFMPEG_MODE", "probe-invalid");
  VIDEO_CHECK(!llama_dart_mtmd_bitmap_init_from_buf(nullptr, webp.data(),
                                                      webp.size()));
  VIDEO_CHECK(!llama_dart_mtmd_bitmap_init_from_file(nullptr,
                                                       path.u8string().c_str()));
  VIDEO_CHECK(!fs::exists(log));
}
