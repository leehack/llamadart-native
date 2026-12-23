#pragma once

#include "llama_dart_video_process_internal.h"
#include "llama_dart_wrapper.h"

#if LLAMADART_VIDEO_SUBPROCESS
#include "mtmd-helper.h"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string_view>
#ifndef _WIN32
#include <locale.h>
#endif

namespace llama_dart_video_internal {

using video_status = llama_dart_video_status;

inline video_status decode_status(io_status status) noexcept {
  switch (status) {
  case io_status::ok:
    return LLAMA_DART_VIDEO_STATUS_OK;
  case io_status::eof:
    return LLAMA_DART_VIDEO_STATUS_END;
  case io_status::cancelled:
    return LLAMA_DART_VIDEO_STATUS_CANCELLED;
  case io_status::stalled:
    return LLAMA_DART_VIDEO_STATUS_STALLED;
  default:
    return LLAMA_DART_VIDEO_STATUS_DECODE_FAILED;
  }
}

// mtmd formats its timestamps with snprintf. Limit the C numeric locale to
// the current thread and preserve its other categories.
#ifndef _WIN32
class timestamp_locale {
public:
  timestamp_locale() {
    locale_t previous = uselocale(nullptr);
    if (!previous)
      return;
    locale_t copy = duplocale(previous);
    if (!copy)
      return;
    numeric_ = newlocale(LC_NUMERIC_MASK, "C", copy);
    if (!numeric_) {
      freelocale(copy);
      return;
    }
    previous_ = uselocale(numeric_);
  }
  ~timestamp_locale() {
    if (previous_)
      uselocale(previous_);
    if (numeric_)
      freelocale(numeric_);
  }
  timestamp_locale(const timestamp_locale &) = delete;
  timestamp_locale &operator=(const timestamp_locale &) = delete;

private:
  locale_t previous_ = nullptr;
  locale_t numeric_ = nullptr;
};
#endif

struct decoder_state {
  stop_source stop;
  video_status last = LLAMA_DART_VIDEO_STATUS_OK;
  std::string ffmpeg_bin, ffprobe_bin, path;
#ifdef _WIN32
  std::shared_ptr<staged_media> media;
#else
  std::vector<unsigned char> input;
#endif
  uint32_t src_width = 0, src_height = 0;
  double video_start_s = 0;
  bool has_fps_mode = true;
  std::vector<float> pcm;
  child_process frames;
  std::vector<std::string> frame_command;
  const mtmd_context *context = nullptr;
  float target_fps = 4;
  bool no_pixel_aspect = false;
  bool still_image = false;
  size_t byte_limit = SIZE_MAX;
  int32_t frame_limit = INT32_MAX;

  ~decoder_state() { close(); }

  void close() noexcept {
    frames.close();
    release_input();
  }

  bool uses_pipe() const {
#ifdef _WIN32
    return false;
#else
    return !input.empty();
#endif
  }

  void release_input() noexcept {
#ifdef _WIN32
    if (media && media.use_count() == 1)
      media->close();
    media.reset();
#else
    std::vector<unsigned char>().swap(input);
#endif
  }

  std::string input_arg() const {
    return uses_pipe() ? "cache:pipe:0" : "file:" + path;
  }

  video_status launch(child_process &child,
                      const std::vector<std::string> &argv) {
    if (const auto status = stop.check(); status != io_status::ok)
      return decode_status(status);
#ifdef _WIN32
    const bool spawned = child.spawn(argv, media);
#else
    const bool spawned = child.spawn(argv, input.data(), input.size());
#endif
    return spawned ? LLAMA_DART_VIDEO_STATUS_OK
                   : LLAMA_DART_VIDEO_STATUS_LAUNCH_FAILED;
  }

  template <typename Sample>
  video_status run_to_end(const std::vector<std::string> &argv,
                          std::vector<Sample> &out, size_t max_bytes) {
    Sample block[4096];
    child_process child;
    const auto launched = launch(child, argv);
    if (launched != LLAMA_DART_VIDEO_STATUS_OK)
      return launched;
    for (;;) {
      size_t got = 0;
      const auto read = child.read_exact(
          reinterpret_cast<unsigned char *>(block), sizeof(block), stop, got);
      if (read != io_status::ok)
        child.close();
      if (read != io_status::ok && read != io_status::eof &&
          read != io_status::partial) {
        return decode_status(read);
      }
      if (got % sizeof(Sample))
        return LLAMA_DART_VIDEO_STATUS_DECODE_FAILED;
      if (got > max_bytes - out.size() * sizeof(Sample)) {
        return LLAMA_DART_VIDEO_STATUS_LIMIT_EXCEEDED;
      }
      out.insert(out.end(), block, block + got / sizeof(Sample));
      if (read != io_status::ok)
        return LLAMA_DART_VIDEO_STATUS_OK;
    }
  }

  static int32_t parse_int(const char *value, int32_t minimum) {
    int32_t number = 0;
    const auto result =
        std::from_chars(value, value + std::strlen(value), number);
    return result.ec == std::errc{} && number >= minimum ? number : minimum;
  }

  static double parse_decimal(std::string_view value) {
    std::istringstream stream{std::string(value)};
    stream.imbue(std::locale::classic());
    double number = 0;
    return stream >> number ? number : std::numeric_limits<double>::quiet_NaN();
  }

  static float parse_rational(std::string_view value) {
    const auto slash = value.find('/');
    const double numerator = parse_decimal(value.substr(0, slash));
    if (slash != value.npos) {
      const double denominator = parse_decimal(value.substr(slash + 1));
      if (denominator > 0)
        return static_cast<float>(numerator / denominator);
    }
    return static_cast<float>(numerator);
  }

  static bool version_has_fps_mode(const char *version) {
    const char *start = version + (version[0] == 'n');
    const char *end = start + std::strlen(start);
    int major = 0, minor = 0;
    const auto parsed = std::from_chars(start, end, major);
    if (parsed.ec != std::errc{})
      return true;
    if (parsed.ptr != end && *parsed.ptr == '.') {
      std::from_chars(parsed.ptr + 1, end, minor);
    }
    return major > 5 || (major == 5 && minor >= 1);
  }

  video_status probe(mtmd_helper_video_stream_info &info) {
    std::vector<std::string> argv = {
        ffprobe_bin,
        "-v",
        "quiet",
        "-show_program_version",
        "-show_entries",
        "stream=width,height,sample_aspect_ratio,r_frame_rate,nb_frames,"
        "duration,start_time:stream_side_data=rotation",
        "-select_streams",
        "v:0",
        "-of",
        "default=noprint_wrappers=1"};
    if (uses_pipe())
      argv.insert(argv.end(), {"-read_ahead_limit", "-1"});
    argv.push_back(input_arg());
    std::vector<unsigned char> text;
    const auto s = run_to_end(argv, text, 65536);
    if (s != LLAMA_DART_VIDEO_STATUS_OK)
      return s;
    int sar_num = 1, sar_den = 1, rotation = 0;
    std::string all(text.begin(), text.end());
    size_t begin = 0;
    while (begin < all.size()) {
      size_t end = all.find('\n', begin);
      if (end == std::string::npos)
        end = all.size();
      std::string line = all.substr(begin, end - begin);
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      begin = end + 1;
      const size_t eq = line.find('=');
      if (eq == std::string::npos)
        continue;
      const std::string key = line.substr(0, eq);
      const char *val = line.c_str() + eq + 1;
      if (key == "width")
        info.width = parse_int(val, 0);
      else if (key == "height")
        info.height = parse_int(val, 0);
      else if (key == "r_frame_rate")
        info.fps = parse_rational(val);
      else if (key == "nb_frames" && strcmp(val, "N/A") != 0)
        info.n_frames = parse_int(val, -1);
      else if (key == "duration" && strcmp(val, "N/A") != 0)
        info.duration = static_cast<float>(parse_decimal(val));
      else if (key == "start_time" && strcmp(val, "N/A") != 0)
        video_start_s = parse_decimal(val);
      else if (key == "sample_aspect_ratio") {
        const char *colon = std::strchr(val, ':');
        if (colon) {
          sar_num = parse_int(val, 0);
          sar_den = parse_int(colon + 1, 0);
        }
      } else if (key == "rotation")
        rotation = parse_int(val, INT32_MIN);
      else if (key == "version")
        has_fps_mode = version_has_fps_mode(val);
    }
    if (info.width == 0 || info.height == 0 || !std::isfinite(info.fps) ||
        info.fps <= 0 || !std::isfinite(info.duration) ||
        !std::isfinite(video_start_s)) {
      return LLAMA_DART_VIDEO_STATUS_NOT_A_VIDEO;
    }
    src_width = info.width;
    src_height = info.height;
    const double sar = sar_den > 0 ? (double)sar_num / sar_den : 1.0;
    if (sar >= 0.1 && sar <= 10.0) {
      const double width = std::nearbyint(info.width * sar);
      if (width > INT32_MAX)
        return LLAMA_DART_VIDEO_STATUS_NOT_A_VIDEO;
      info.width = static_cast<uint32_t>(width);
    }
    if (rotation % 180 == 90 || rotation % 180 == -90) {
      std::swap(src_width, src_height);
      std::swap(info.width, info.height);
    }
    info.stored_width = src_width;
    info.stored_height = src_height;
    return info.width > 0 && info.height > 0 && info.fps > 0.0f
               ? LLAMA_DART_VIDEO_STATUS_OK
               : LLAMA_DART_VIDEO_STATUS_NOT_A_VIDEO;
  }

  void prepare_frames(uint32_t width, uint32_t height, float fps) {
    std::vector<std::string> argv = {ffmpeg_bin, "-nostdin"};
    if (uses_pipe())
      argv.insert(argv.end(), {"-read_ahead_limit", "-1"});
    argv.insert(argv.end(), {"-i", input_arg()});
    const bool scale = width != src_width || height != src_height;
    if (fps > 0.0f || scale) {
      std::ostringstream filter;
      filter.imbue(std::locale::classic());
      if (fps > 0.0f) {
        filter << "fps=" << std::fixed << std::setprecision(6) << fps;
        if (scale)
          filter << ",scale=" << width << ':' << height;
      } else {
        filter << "format=rgb24,scale=" << width << ':' << height
               << ":flags=bicubic+accurate_rnd+full_chroma_int:param0=0:param1="
                  "0.5";
      }
      argv.insert(argv.end(), {"-vf", filter.str()});
    }
    if (fps <= 0.0f)
      argv.insert(argv.end(),
                  {has_fps_mode ? "-fps_mode" : "-vsync", "passthrough"});
    if (still_image)
      argv.insert(argv.end(), {"-frames:v", "1"});
    argv.insert(argv.end(), {"-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                             "-loglevel", "error"});
    frame_command = std::move(argv);
  }

  video_status start_frames() {
    if (frame_command.empty())
      return last;
    last = launch(frames, frame_command);
    frame_command.clear();
    return last;
  }

  video_status load_audio(int rate) {
    std::vector<std::string> argv = {ffmpeg_bin, "-nostdin"};
    if (uses_pipe())
      argv.insert(argv.end(), {"-read_ahead_limit", "-1"});
    argv.insert(argv.end(), {"-i", input_arg(), "-map", "0:a:0", "-vn", "-ac",
                             "1", "-ar", std::to_string(rate), "-f", "f32le",
                             "pipe:1", "-loglevel", "error"});
    return run_to_end(argv, pcm, byte_limit);
  }
};

inline bool fits_frame(uint32_t width, uint32_t height, size_t bytes) noexcept {
  return width > 0 && height > 0 && bytes / 3 / width >= height;
}

inline void *decoder_open(void *opaque, const char *path,
                          const unsigned char *buf, size_t len,
                          mtmd_helper_video_stream_info *info) noexcept {
  auto &state = *static_cast<decoder_state *>(opaque);
  try {
    if (buf) {
#ifdef _WIN32
      state.media = std::make_shared<staged_media>();
      const auto written = state.media->write(buf, len, state.stop);
      if (written != io_status::ok) {
        state.last = decode_status(written);
        return nullptr;
      }
      state.path =
          "input"; // resolved against the staged file's private directory
#else
      // Chunk the copy so cancel can interrupt a large compressed input.
      state.input.reserve(len);
      while (len != 0 && state.stop.check() == io_status::ok) {
        const size_t size = std::min<size_t>(len, 1 << 20);
        state.input.insert(state.input.end(), buf, buf + size);
        len -= size;
        buf += size;
      }
#endif
    } else {
      state.path = path;
    }
    state.last = state.probe(*info);
    if (state.last != LLAMA_DART_VIDEO_STATUS_OK)
      return nullptr;
    if (state.context) {
      const auto width =
          state.no_pixel_aspect ? info->stored_width : info->width;
      const auto height =
          state.no_pixel_aspect ? info->stored_height : info->height;
      const auto cfg = mtmd_get_video_config(state.context, width, height,
                                             info->n_frames, info->fps);
      const bool resize =
          cfg.n_frames > 0 && cfg.frame_width > 0 && cfg.frame_height > 0 &&
          (info->duration > 0 || (info->duration < 0 && info->n_frames > 0));
      const double duration = info->duration < 0 && info->n_frames > 0
                                  ? double(info->n_frames) / info->fps
                                  : info->duration;
      const double fps = cfg.fps > 0            ? cfg.fps
                         : state.target_fps > 0 ? state.target_fps
                                                : info->fps;
      // Upstream sizes the RGB buffer and converts the estimated frame count
      // before the start callback can enforce a budget.
      if (!fits_frame(resize ? cfg.frame_width : width,
                      resize ? cfg.frame_height : height, state.byte_limit) ||
          (cfg.n_frames <= 0 && duration > 0 &&
           duration * fps >= INT32_MAX - 1)) {
        state.last = LLAMA_DART_VIDEO_STATUS_LIMIT_EXCEEDED;
        return nullptr;
      }
    }
    return &state;
  } catch (...) {
    state.last = LLAMA_DART_VIDEO_STATUS_UPSTREAM_ERROR;
    return nullptr;
  }
}

inline bool decoder_start(void *opaque, uint32_t width, uint32_t height,
                          float fps, bool *picked) noexcept {
  auto &state = *static_cast<decoder_state *>(opaque);
  try {
    *picked = fps > 0;
    state.prepare_frames(width, height, fps);
    return true;
  } catch (...) {
    state.last = LLAMA_DART_VIDEO_STATUS_UPSTREAM_ERROR;
    return false;
  }
}

inline bool decoder_read_frame(void *opaque, unsigned char *rgb, uint32_t width,
                               uint32_t height) noexcept {
  auto &state = *static_cast<decoder_state *>(opaque);
  try {
    if (state.start_frames() != LLAMA_DART_VIDEO_STATUS_OK)
      return false;
  } catch (...) {
    state.last = LLAMA_DART_VIDEO_STATUS_UPSTREAM_ERROR;
    return false;
  }
  if (!fits_frame(width, height, state.byte_limit)) {
    state.last = LLAMA_DART_VIDEO_STATUS_LIMIT_EXCEEDED;
    state.frames.close();
    return false;
  }
  const size_t size = size_t(width) * height * 3;
  unsigned char scratch[4096];
  size_t offset = 0;
  do {
    size_t got = 0;
    const auto read = state.frames.read_exact(
        rgb ? rgb : scratch,
        rgb ? size : std::min(size - offset, sizeof(scratch)), state.stop, got);
    if (read != io_status::ok) {
      state.last = read == io_status::eof && offset != 0
                       ? LLAMA_DART_VIDEO_STATUS_DECODE_FAILED
                       : decode_status(read);
      state.frames.close();
      return false;
    }
    offset += got;
  } while (offset < size);
  return true;
}

inline const float *decoder_read_audio(void *opaque, int rate,
                                       size_t *n) noexcept {
  auto &state = *static_cast<decoder_state *>(opaque);
  *n = 0;
  try {
    state.last = state.load_audio(rate);
    if (state.last != LLAMA_DART_VIDEO_STATUS_OK || state.pcm.empty())
      return nullptr;
    const double aligned = std::nearbyint(state.video_start_s * rate);
    const size_t offset = static_cast<size_t>(
        std::clamp(aligned, 0.0, static_cast<double>(state.pcm.size())));
    *n = state.pcm.size() - offset;
    return *n ? state.pcm.data() + offset : nullptr;
  } catch (...) {
    state.last = LLAMA_DART_VIDEO_STATUS_UPSTREAM_ERROR;
    return nullptr;
  }
}

inline void decoder_close(void *opaque) noexcept {
  static_cast<decoder_state *>(opaque)->frames.close();
}

inline mtmd_helper_video_decoder make_decoder(decoder_state *state) noexcept {
  return {decoder_open,       decoder_start, decoder_read_frame,
          decoder_read_audio, decoder_close, state};
}

} // namespace llama_dart_video_internal
#endif
