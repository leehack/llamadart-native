#include "gguf.h"
#include "llama_dart_exit_test_hooks.h"
#include "llama_dart_video_decoder_internal.h"
#include "llama_dart_video_test_hooks.h"
#include "mtmd.h"
#include "video_test_support.h"

#include <clocale>
#include <memory>
#ifndef _WIN32
#include <sys/stat.h>
#include <sys/wait.h>
#endif

using namespace video_test;

namespace {

using session =
    std::unique_ptr<llama_dart_video, decltype(&llama_dart_video_free)>;
using bitmap = std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>;

void make_projector(const fs::path &file) {
  auto *metadata = gguf_init_empty();
  gguf_set_val_str(metadata, "clip.projector_type", "mlp");
  gguf_set_val_bool(metadata, "clip.has_vision_encoder", true);
  gguf_set_val_u32(metadata, "clip.vision.embedding_length", 4);
  gguf_set_val_u32(metadata, "clip.vision.attention.head_count", 1);
  gguf_set_val_u32(metadata, "clip.vision.feed_forward_length", 4);
  gguf_set_val_u32(metadata, "clip.vision.block_count", 0);
  gguf_set_val_u32(metadata, "clip.vision.projection_dim", 4);
  gguf_set_val_f32(metadata, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
  gguf_set_val_u32(metadata, "clip.vision.image_size", 2);
  gguf_set_val_u32(metadata, "clip.vision.patch_size", 2);
  const float pixels[] = {0.5f, 0.5f, 0.5f};
  gguf_set_arr_data(metadata, "clip.vision.image_mean", GGUF_TYPE_FLOAT32,
                    pixels, 3);
  gguf_set_arr_data(metadata, "clip.vision.image_std", GGUF_TYPE_FLOAT32,
                    pixels, 3);
  auto *weights = ggml_init({4096, nullptr, false});
  auto add = [&](ggml_tensor *tensor, const char *name) {
    ggml_set_name(tensor, name);
    std::memset(tensor->data, 0, ggml_nbytes(tensor));
    gguf_add_tensor(metadata, tensor);
  };
  add(ggml_new_tensor_4d(weights, GGML_TYPE_F32, 2, 2, 3, 4),
      "v.patch_embd.weight");
  for (const char *layer : {"mm.0", "mm.2"}) {
    add(ggml_new_tensor_2d(weights, GGML_TYPE_F32, 4, 4),
        (std::string(layer) + ".weight").c_str());
    add(ggml_new_tensor_1d(weights, GGML_TYPE_F32, 4),
        (std::string(layer) + ".bias").c_str());
  }
  VIDEO_CHECK(gguf_write_to_file(metadata, file.u8string().c_str(), false));
  gguf_free(metadata);
  ggml_free(weights);
}

session open_video(mtmd_context *ctx, const char *file,
                   const std::vector<unsigned char> *bytes,
                   const llama_dart_video_params &params) {
  llama_dart_video_status status{};
  session result(
      llama_dart_video_open(ctx, file, bytes ? bytes->data() : nullptr,
                            bytes ? bytes->size() : 0, &params, &status),
      llama_dart_video_free);
  if (!result)
    std::fprintf(stderr, "video open status %d\n", status);
  VIDEO_CHECK(result && status == LLAMA_DART_VIDEO_STATUS_OK);
  return result;
}

llama_dart_video_status drain(llama_dart_video *video,
                              llama_dart_video_progress &progress) {
  llama_dart_video_status status;
  do {
    status = llama_dart_video_step(video, &progress);
  } while (status == LLAMA_DART_VIDEO_STATUS_OK);
  return status;
}

#if LLAMADART_TEST_BUILTIN_VIDEO
void parity(mtmd_context *ctx, const char *path,
            const std::vector<unsigned char> &bytes, const char *tool_dir,
            const fs::path &argv_log) {
  auto params = llama_dart_video_params_default();
  params.ffmpeg_dir = tool_dir;
  for (bool buffer : {false, true}) {
    fs::remove(argv_log);
    auto video = open_video(ctx, buffer ? nullptr : path,
                            buffer ? &bytes : nullptr, params);
    llama_dart_video_info info{sizeof(info), 0, 0, 0, 0};
    VIDEO_CHECK(llama_dart_video_get_info(video.get(), &info) ==
                LLAMA_DART_VIDEO_STATUS_OK);
    llama_dart_video_progress progress{sizeof(progress), 0, 0, 0};
    VIDEO_CHECK(drain(video.get(), progress) == LLAMA_DART_VIDEO_STATUS_END);
    VIDEO_CHECK(progress.frames > 0);
    const auto actual_argv = lines(argv_log);
    fs::remove(argv_log);

    auto options = mtmd_helper_video_init_params_default();
    options.ffmpeg_bin_dir = tool_dir;
#ifdef _WIN32
    // The built-in buffer path uses FFmpeg's cache protocol. Compare both
    // Windows inputs with the built-in decoder reading the same bytes on disk.
    const bool reference_buffer = false;
#else
    const bool reference_buffer = buffer;
#endif
    std::unique_ptr<mtmd_helper_video, decltype(&mtmd_helper_video_free)>
        reference(reference_buffer
                      ? mtmd_helper_video_init_from_buf(ctx, bytes.data(),
                                                        bytes.size(), options)
                      : mtmd_helper_video_init(ctx, path, options),
                  mtmd_helper_video_free);
    VIDEO_CHECK(reference);
    const auto expected_info = mtmd_helper_video_get_info(reference.get());
    VIDEO_CHECK(info.width == expected_info.width &&
                info.height == expected_info.height &&
                info.fps == expected_info.fps &&
                info.n_frames == expected_info.n_frames);
    for (int i = 0; i < progress.items; ++i) {
      mtmd_bitmap *expected_bitmap = nullptr;
      char *expected_text = nullptr;
      VIDEO_CHECK(mtmd_helper_video_read_next(reference.get(), &expected_bitmap,
                                              &expected_text) == 0);
      const bitmap expected(expected_bitmap, mtmd_bitmap_free);
      const std::unique_ptr<char, decltype(&std::free)> text(expected_text,
                                                             std::free);
      const mtmd_bitmap *actual = nullptr;
      const char *actual_text = nullptr;
      llama_dart_test_video_item(video.get(), i, &actual, &actual_text);
      VIDEO_CHECK(bool(actual) == bool(expected) &&
                  bool(actual_text) == bool(text));
      if (text)
        VIDEO_CHECK(std::strcmp(actual_text, text.get()) == 0);
      if (expected) {
        VIDEO_CHECK(mtmd_bitmap_get_nx(actual) ==
                    mtmd_bitmap_get_nx(expected.get()));
        VIDEO_CHECK(mtmd_bitmap_get_ny(actual) ==
                    mtmd_bitmap_get_ny(expected.get()));
        const auto size = mtmd_bitmap_get_n_bytes(actual);
        VIDEO_CHECK(size == mtmd_bitmap_get_n_bytes(expected.get()));
        VIDEO_CHECK(std::memcmp(mtmd_bitmap_get_data(actual),
                                mtmd_bitmap_get_data(expected.get()),
                                size) == 0);
      }
    }
    mtmd_bitmap *extra_bitmap = nullptr;
    char *extra_text = nullptr;
    VIDEO_CHECK(mtmd_helper_video_read_next(reference.get(), &extra_bitmap,
                                            &extra_text) == -1);
    if (tool_dir) {
      auto normalized = actual_argv;
#ifdef _WIN32
      if (buffer) {
        VIDEO_CHECK(std::count(normalized.begin(), normalized.end(),
                               "file:input") == 2);
        VIDEO_CHECK(std::find(normalized.begin(), normalized.end(),
                              "-read_ahead_limit") == normalized.end());
        std::replace(normalized.begin(), normalized.end(),
                     std::string("file:input"), std::string("file:") + path);
      }
#endif
      for (auto &arg : normalized) {
        if (arg.rfind("file:", 0) == 0)
          arg.erase(0, 5);
      }
      auto expected = lines(argv_log);
      VIDEO_CHECK(!expected.empty());
      VIDEO_CHECK(normalized == expected);
    }
  }
}
#endif

void park(void *data) {
  static_cast<std::atomic<int64_t> *>(data)->store(
      std::chrono::duration_cast<std::chrono::microseconds>(
          clock::now().time_since_epoch())
          .count());
}

void teardown_test(llama_dart_video *video, const std::string &scenario,
                   const fs::path &file) {
  const auto pid = wait_pidfile(file);
  llama_dart_video_progress progress{sizeof(progress), 0, 0, 0};
  while (progress.frames == 0)
    VIDEO_CHECK(llama_dart_video_step(video, &progress) ==
                LLAMA_DART_VIDEO_STATUS_OK);
  std::atomic<int64_t> parked{0};
  if (scenario != "video-idle") {
    std::thread worker([&] {
      llama_dart_test_set_exit_park_hook(park, &parked);
      llama_dart_video_step(video, nullptr);
      std::abort();
    });
    worker.detach();
    while (llama_dart_test_exit_in_flight_calls() != 1)
      std::this_thread::yield();
  }
  llama_dart_exit_set_wait_ms(30000);
  const auto start = clock::now();
  if (scenario == "video-exit-child")
    std::exit(0);
  llama_dart_exit_teardown();
  timing("teardown total", start, 2000);
  VIDEO_CHECK(!alive(pid) && llama_dart_test_video_live_children() == 0);
  VIDEO_CHECK(llama_dart_exit_tracked_count() == 0);
  if (scenario == "video-step") {
    const auto from = std::chrono::duration_cast<std::chrono::microseconds>(
                          start.time_since_epoch())
                          .count();
    const double guard_ms = (parked.load() - from) / 1000.0;
    std::printf("teardown guard release %.2f ms\n", guard_ms);
    VIDEO_CHECK(guard_ms >= 0 && guard_ms < 1000);
  }
  std::fflush(stdout);
  std::_Exit(0);
}

} // namespace

int main(int argc, char **argv) {
  VIDEO_CHECK(argc == 5);
  const std::string scenario = argv[1];
  const fs::path dir = fs::u8path(argv[2]);
  const fs::path pidfile = dir / "child.pid";
  fs::create_directories(dir);
  fs::remove(pidfile);
#if defined(__APPLE__)
  if (scenario == "video-exit") {
    const pid_t test = fork();
    VIDEO_CHECK(test >= 0);
    if (test == 0) {
      execl(argv[0], argv[0], "video-exit-child", argv[2], argv[3], argv[4],
            nullptr);
      std::_Exit(127);
    }
    int status = 0;
    VIDEO_CHECK(waitpid(test, &status, 0) == test && WIFEXITED(status) &&
                WEXITSTATUS(status) == 0);
    VIDEO_CHECK(!alive(wait_pidfile(pidfile)));
    return 0;
  }
#endif

  llama_backend_init();
#ifdef LLAMADART_TEST_CPU_BACKEND
  VIDEO_CHECK(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND));
#endif
  auto model_params = llama_model_default_params();
  model_params.vocab_only = true;
  std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
      llama_model_load_from_file(argv[4], model_params), llama_model_free);
  VIDEO_CHECK(model);
  const auto projector = dir / "projector.gguf";
  make_projector(projector);
  auto mtmd_params = mtmd_context_params_default();
  mtmd_params.use_gpu = false;
  mtmd_params.warmup = false;
  // Keep the projector independent of the exit registry in the teardown tests.
  std::unique_ptr<mtmd_context, decltype(&mtmd_free)> ctx(
      mtmd_init_from_file(projector.u8string().c_str(), model.get(),
                          mtmd_params),
      mtmd_free);
  VIDEO_CHECK(ctx);
  const auto data = y4m();
  const auto path = dir / "space in name.y4m";
  write(path, data);
  auto params = llama_dart_video_params_default();
  llama_dart_video_progress progress{sizeof(progress), 0, 0, 0};

#if LLAMADART_TEST_BUILTIN_VIDEO
  if (scenario == "api_parity" || scenario == "api_argv_parity") {
    const auto log = dir / "argv.txt";
    env("FAKE_FFMPEG_ARGV_LOG", log.u8string());
    env("FAKE_FFMPEG_FRAMES", "8");
    parity(ctx.get(), path.u8string().c_str(), data,
           scenario == "api_argv_parity" ? argv[3] : nullptr, log);
    return 0;
  }
#endif
  if (scenario == "process_path_forms") {
    fs::current_path(dir);
    for (const char *name : {"-x.y4m", "a:b.y4m"}) {
#ifdef _WIN32
      if (std::strchr(name, ':'))
        continue;
#endif
      write(name, data);
      auto video = open_video(ctx.get(), name, nullptr, params);
      VIDEO_CHECK(drain(video.get(), progress) == LLAMA_DART_VIDEO_STATUS_END);
    }
    llama_dart_video_status status;
    VIDEO_CHECK(!llama_dart_video_open(ctx.get(), "concat:-x.y4m|a:b.y4m",
                                       nullptr, 0, &params, &status));
    VIDEO_CHECK(status == LLAMA_DART_VIDEO_STATUS_INVALID_ARGUMENT);
    return 0;
  }

  if (scenario == "api_buffer_real") {
#ifdef _WIN32
    using llama_dart_video_internal::extended_path;
    using llama_dart_video_internal::temporary_roots;
    fs::current_path(dir);
    auto temp = temporary_roots();
    for (auto &root : temp)
      root = fs::path(extended_path(root));
    const auto baseline = cache_entries(temp);
#endif
    const auto bytes = y4m(64, 64, 4000);
    params.timestamp_interval_ms = 0;
    auto video = open_video(ctx.get(), nullptr, &bytes, params);
    // mtmd can emit its video preamble before it decodes the first frame.
    while (progress.frames == 0) {
      const auto status = llama_dart_video_step(video.get(), &progress);
      if (status != LLAMA_DART_VIDEO_STATUS_OK) {
        std::fprintf(stderr,
                     "video returned %d before its first frame (%d items)\n",
                     status, progress.items);
      }
      VIDEO_CHECK(status == LLAMA_DART_VIDEO_STATUS_OK);
    }
    VIDEO_CHECK(progress.frames == 1);
    const auto start = clock::now();
    llama_dart_video_cancel(video.get());
    VIDEO_CHECK(llama_dart_video_step(video.get(), &progress) ==
                LLAMA_DART_VIDEO_STATUS_CANCELLED);
    timing("buffer session cancel and cleanup", start);
    VIDEO_CHECK(llama_dart_test_video_live_children() == 0);
#ifdef _WIN32
    VIDEO_CHECK(cache_entries(temp) == baseline);
#endif
    return 0;
  }
  if (scenario == "api_tokenize") {
    params.timestamp_interval_ms = 0;
    const auto count = llama_dart_exit_tracked_count();
    auto video =
        open_video(ctx.get(), path.u8string().c_str(), nullptr, params);
    VIDEO_CHECK(drain(video.get(), progress) == LLAMA_DART_VIDEO_STATUS_END);
    llama_dart_video_status status;
    bitmap lazy(llama_dart_video_take_bitmap(video.get(), &status),
                mtmd_bitmap_free);
    VIDEO_CHECK(lazy && status == LLAMA_DART_VIDEO_STATUS_OK);
    const char *marker = mtmd_get_marker(ctx.get());
    const mtmd_input_text text{marker, std::strlen(marker), false, true};
    const mtmd_bitmap *media[] = {lazy.get()};
    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)>
        chunks(mtmd_input_chunks_init(), mtmd_input_chunks_free);
    VIDEO_CHECK(llama_dart_mtmd_tokenize(ctx.get(), chunks.get(), &text, media,
                                         1) == 0);
    VIDEO_CHECK(mtmd_input_chunks_size(chunks.get()) > 0);
    VIDEO_CHECK(llama_dart_mtmd_tokenize(ctx.get(), chunks.get(), &text, media,
                                         1) == 2);
    lazy.reset();
    video.reset();
    VIDEO_CHECK(llama_dart_exit_tracked_count() == count);
    return 0;
  }

  params.ffmpeg_dir = argv[3];
  env("FAKE_FFMPEG_PIDFILE", pidfile.u8string());
  if (scenario == "api_cancel_open" || scenario == "api_cancel_step") {
    const bool at_open = scenario == "api_cancel_open";
    std::atomic<int8_t> flag{0};
    params.cancel_flag = reinterpret_cast<const int8_t *>(&flag);
    params.timestamp_interval_ms = 0;
    env("FAKE_FFMPEG_MODE", at_open ? "probe-stall" : "stall");
    llama_dart_video_status status{};
    session video(nullptr, llama_dart_video_free);
    if (!at_open) {
      video = open_video(ctx.get(), path.u8string().c_str(), nullptr, params);
      while (progress.frames == 0) {
        VIDEO_CHECK(llama_dart_video_step(video.get(), &progress) ==
                    LLAMA_DART_VIDEO_STATUS_OK);
      }
    }
    std::thread caller([&] {
      if (at_open) {
        video.reset(llama_dart_video_open(ctx.get(), path.u8string().c_str(),
                                          nullptr, 0, &params, &status));
      } else {
        status = llama_dart_video_step(video.get(), nullptr);
      }
    });
    const auto pid = wait_pidfile(pidfile);
    while (llama_dart_test_exit_in_flight_calls() == 0)
      std::this_thread::yield();
    const auto start = clock::now();
    if (at_open)
      flag = 1;
    else
      llama_dart_video_cancel(video.get());
    caller.join();
    timing(scenario.c_str(), start);
    VIDEO_CHECK(status == LLAMA_DART_VIDEO_STATUS_CANCELLED);
    VIDEO_CHECK(!alive(pid) && llama_dart_test_video_live_children() == 0);
    return 0;
  }

  if (scenario == "api_open_guards") {
    auto refused = [&](const char *local, const unsigned char *buffer,
                       size_t len, llama_dart_video_status expected) {
      llama_dart_video_status status{};
      auto *video = llama_dart_video_open(ctx.get(), local, buffer, len,
                                          &params, &status);
      llama_dart_video_free(video);
      VIDEO_CHECK(!video && status == expected);
      VIDEO_CHECK(llama_dart_test_video_live_children() == 0);
      VIDEO_CHECK(!fs::exists(pidfile)); // frame launcher never ran
    };
    const unsigned char webp[] = "RIFFabcdWEBP";
    const auto webp_path = dir / "photo.webp";
    write(webp_path, {std::begin(webp), std::end(webp)});
    refused(nullptr, webp, sizeof(webp), LLAMA_DART_VIDEO_STATUS_NOT_A_VIDEO);
    refused(webp_path.u8string().c_str(), nullptr, 0,
            LLAMA_DART_VIDEO_STATUS_NOT_A_VIDEO);
#ifdef _WIN32
    auto nonregular = fs::path("NUL");
#else
    auto nonregular = dir / "fifo";
    fs::remove(nonregular);
    VIDEO_CHECK(mkfifo(nonregular.c_str(), 0600) == 0);
#endif
    refused(nonregular.u8string().c_str(), nullptr, 0,
            LLAMA_DART_VIDEO_STATUS_INVALID_ARGUMENT);

    params.max_decoded_bytes = 47;
    refused(path.u8string().c_str(), nullptr, 0,
            LLAMA_DART_VIDEO_STATUS_LIMIT_EXCEEDED);
    params = llama_dart_video_params_default();
    params.ffmpeg_dir = argv[3];
    env("FAKE_FFMPEG_MODE", "frame-estimate");
    refused(path.u8string().c_str(), nullptr, 0,
            LLAMA_DART_VIDEO_STATUS_LIMIT_EXCEEDED);
    env("FAKE_FFMPEG_MODE", "probe-flood");
    refused(path.u8string().c_str(), nullptr, 0,
            LLAMA_DART_VIDEO_STATUS_LIMIT_EXCEEDED);
    return 0;
  }

  if (scenario == "api_bitmap_guards") {
    params.id = "clip";
    env("FAKE_FFMPEG_FRAMES", "2");
    auto video =
        open_video(ctx.get(), path.u8string().c_str(), nullptr, params);
    VIDEO_CHECK(drain(video.get(), progress) == LLAMA_DART_VIDEO_STATUS_END);
    int frames = 0;
    for (int i = 0; i < progress.items; ++i) {
      const mtmd_bitmap *frame = nullptr;
      const char *text = nullptr;
      llama_dart_test_video_item(video.get(), i, &frame, &text);
      if (!frame)
        continue;
      const auto id = "clip+" + std::to_string(frames++);
      VIDEO_CHECK(mtmd_bitmap_get_id(frame) && mtmd_bitmap_get_id(frame) == id);
    }
    VIDEO_CHECK(frames == 2);
    llama_dart_video_status status;
    bitmap first(llama_dart_video_take_bitmap(video.get(), &status),
                 mtmd_bitmap_free);
    VIDEO_CHECK(first && status == LLAMA_DART_VIDEO_STATUS_OK);
    bitmap second(llama_dart_video_take_bitmap(video.get(), &status),
                  mtmd_bitmap_free);
    VIDEO_CHECK(!second && status == LLAMA_DART_VIDEO_STATUS_INVALID_STATE);
    return 0;
  }

  if (scenario == "api_probe_crlf") {
    env("FAKE_FFMPEG_MODE", "probe-crlf");
    using namespace llama_dart_video_internal;
    decoder_state decoder;
    decoder.ffprobe_bin = resolve_tool("ffprobe", argv[3]);
    const auto callbacks = make_decoder(&decoder);
    mtmd_helper_video_stream_info info{0, 0, 0, -1, -1, 0, 0};
    void *state = callbacks.open(callbacks.user_data, path.u8string().c_str(),
                                 nullptr, 0, &info);
    VIDEO_CHECK(state && info.fps == 4 && info.duration == -1 &&
                info.n_frames == -1);
    VIDEO_CHECK(decoder.video_start_s == 0);
    callbacks.close(state);
    return 0;
  }

  if (scenario == "api_locale") {
#ifdef _WIN32
    VIDEO_CHECK(std::setlocale(LC_NUMERIC, "German_Germany.1252") ||
                std::setlocale(LC_NUMERIC, "de-DE"));
#else
    VIDEO_CHECK(std::setlocale(LC_NUMERIC, "de_DE.UTF-8") ||
                std::setlocale(LC_NUMERIC, "de_DE.utf8"));
#endif
    VIDEO_CHECK(std::strcmp(std::localeconv()->decimal_point, ",") == 0);
    const auto log = dir / "argv.txt";
    fs::remove(log);
    env("FAKE_FFMPEG_MODE", "locale");
    env("FAKE_FFMPEG_ARGV_LOG", log.u8string());

    using namespace llama_dart_video_internal;
    decoder_state decoder;
    decoder.ffmpeg_bin = resolve_tool("ffmpeg", argv[3]);
    decoder.ffprobe_bin = resolve_tool("ffprobe", argv[3]);
    const auto callbacks = make_decoder(&decoder);
    mtmd_helper_video_stream_info info{0, 0, 0, -1, -1, 0, 0};
    void *state = callbacks.open(callbacks.user_data, path.u8string().c_str(),
                                 nullptr, 0, &info);
    VIDEO_CHECK(state);
    VIDEO_CHECK(info.fps == 4.125f && info.duration == 2.375f &&
                decoder.video_start_s == 0.125);
    bool picked = false;
    VIDEO_CHECK(callbacks.start(state, 4, 4, 3.25f, &picked) && picked);
    unsigned char rgb[48];
    VIDEO_CHECK(callbacks.read_frame(state, rgb, 4, 4));
    callbacks.close(state);
    const auto args = lines(log);
    VIDEO_CHECK(std::find(args.begin(), args.end(), "fps=3.250000") !=
                args.end());
#ifndef _WIN32
    auto video =
        open_video(ctx.get(), path.u8string().c_str(), nullptr, params);
    VIDEO_CHECK(drain(video.get(), progress) == LLAMA_DART_VIDEO_STATUS_END);
    bool dot_timestamp = false;
    for (int i = 0; i < progress.items; ++i) {
      const mtmd_bitmap *frame = nullptr;
      const char *text = nullptr;
      llama_dart_test_video_item(video.get(), i, &frame, &text);
      if (text && std::strcmp(text, "[0m0.00s]") == 0)
        dot_timestamp = true;
    }
    VIDEO_CHECK(dot_timestamp);
#endif
    VIDEO_CHECK(std::strcmp(std::localeconv()->decimal_point, ",") == 0);
    return 0;
  }

  if (scenario == "api_audio" || scenario == "api_audio_cancel" ||
      scenario == "api_audio_cap") {
    using namespace llama_dart_video_internal;
    decoder_state decoder;
    decoder.ffmpeg_bin = resolve_tool("ffmpeg", argv[3]);
    decoder.ffprobe_bin = resolve_tool("ffprobe", argv[3]);
    const auto callbacks = make_decoder(&decoder);
    mtmd_helper_video_stream_info info{0, 0, 0, -1, -1, 0, 0};
    void *state = callbacks.open(callbacks.user_data, path.u8string().c_str(),
                                 nullptr, 0, &info);
    VIDEO_CHECK(state);
    decoder.video_start_s = 0.125;
    size_t count = 0;
    if (scenario == "api_audio_cancel") {
      env("FAKE_FFMPEG_MODE", "audio-stall");
      const float *pcm = nullptr;
      std::thread caller([&] { pcm = callbacks.read_audio(state, 8, &count); });
      const auto pid = wait_pidfile(pidfile);
      const auto start = clock::now();
      decoder.stop.cancelled = true;
      caller.join();
      timing("soundtrack cancel", start);
      VIDEO_CHECK(!pcm && count == 0 &&
                  decoder.last == LLAMA_DART_VIDEO_STATUS_CANCELLED);
      VIDEO_CHECK(!alive(pid) && live_children == 0);
      callbacks.close(state);
      return 0;
    }
    if (scenario == "api_audio_cap")
      decoder.byte_limit = 8;
    const float *pcm = callbacks.read_audio(state, 8, &count);
    if (scenario == "api_audio_cap") {
      VIDEO_CHECK(!pcm && count == 0 &&
                  decoder.last == LLAMA_DART_VIDEO_STATUS_LIMIT_EXCEEDED);
      VIDEO_CHECK(live_children == 0);
      return 0;
    }
    VIDEO_CHECK(pcm && count == 3 && pcm[0] == -0.5f && pcm[1] == 0.75f &&
                pcm[2] == -1);
    callbacks.close(state);
    return 0;
  }

  if (scenario == "api_limits" || scenario == "api_partial_frame") {
    env("FAKE_FFMPEG_FRAMES", "3");
    if (scenario == "api_partial_frame") {
      env("FAKE_FFMPEG_MODE", "partial");
      auto video =
          open_video(ctx.get(), path.u8string().c_str(), nullptr, params);
      VIDEO_CHECK(drain(video.get(), progress) ==
                  LLAMA_DART_VIDEO_STATUS_DECODE_FAILED);
      VIDEO_CHECK(progress.frames == 3 &&
                  llama_dart_test_video_live_children() == 0);
    } else {
      for (bool frame_limit : {true, false}) {
        params.max_frames = frame_limit ? 1 : 0;
        params.max_decoded_bytes = frame_limit ? 0 : 48;
        auto video =
            open_video(ctx.get(), path.u8string().c_str(), nullptr, params);
        VIDEO_CHECK(drain(video.get(), progress) ==
                    LLAMA_DART_VIDEO_STATUS_LIMIT_EXCEEDED);
        VIDEO_CHECK(progress.frames == 1 &&
                    llama_dart_test_video_live_children() == 0);
        VIDEO_CHECK(!alive(wait_pidfile(pidfile)));
        fs::remove(pidfile);
      }
    }
    return 0;
  }

  VIDEO_CHECK(scenario == "video-step" || scenario == "video-idle" ||
              scenario == "video-exit-child");
  env("FAKE_FFMPEG_MODE", "stall");
  params.timestamp_interval_ms = 0;
  params.stall_timeout_ms = 60000;
  auto video = open_video(ctx.get(), path.u8string().c_str(), nullptr, params);
  teardown_test(video.get(), scenario, pidfile);
}
