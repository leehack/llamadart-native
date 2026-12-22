#include "llama_dart_video_process_internal.h"
#include "video_test_support.h"

using namespace video_test;
using namespace llama_dart_video_internal;

static std::atomic<bool> teardown_requested{false};

#ifdef _WIN32
static int test_buffer(const std::string &scenario, const fs::path &pidfile,
                       const char *tool) {
  const bool real = scenario == "buffer_real";
  auto roots = temporary_roots();
  for (auto &root : roots)
    root = fs::path(extended_path(root));
  const auto before = cache_entries(roots);
  auto media = std::make_shared<staged_media>();
  const auto data = y4m(64, 64, real ? 4000 : 1);
  stop_source stop;
  VIDEO_CHECK(media->write(data.data(), data.size(), stop) == io_status::ok);
  const auto staged = fs::path(media->directory());
  if (scenario == "buffer_unicode")
    VIDEO_CHECK(staged.native().find(L'\u03a9') != std::wstring::npos);
  VIDEO_CHECK(GetFileAttributesW((staged / L"input").c_str()) !=
              INVALID_FILE_ATTRIBUTES);
  child_process child;
  auto argv = std::vector<std::string>{tool, "-nostdin", "-i", "file:input"};

  if (real) {
    argv.insert(argv.end(), {"-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                             "-loglevel", "error"});
  } else {
    env("FAKE_FFMPEG_MODE", "buffer-staging");
  }
  VIDEO_CHECK(child.spawn(argv, media));
  const uint64_t pid = last_pid;
  unsigned char frame[64 * 64 * 3];
  size_t got = 0;
  if (real) {
    VIDEO_CHECK(child.read_exact(frame, sizeof(frame), stop, got) ==
                    io_status::ok &&
                got == sizeof(frame));
  } else {
    VIDEO_CHECK(wait_pidfile(pidfile) == pid);
  }

  const auto start = clock::now();
  stop.cancelled = true;
  VIDEO_CHECK(child.read_exact(frame, sizeof(frame), stop, got) ==
              io_status::cancelled);
  child.close();
  VIDEO_CHECK(media.use_count() == 1);
  media->close();
  media.reset();
  timing("buffer cancel and cleanup", start);
  VIDEO_CHECK(!alive(pid) && live_children == 0);
  VIDEO_CHECK(GetFileAttributesW(staged.c_str()) == INVALID_FILE_ATTRIBUTES);
  VIDEO_CHECK(cache_entries(roots) == before);
  return 0;
}

static int test_custom_directory(bool long_path, const fs::path &dir,
                                 const fs::path &pidfile, const char *tool) {
  auto root = fs::absolute(dir);
  for (int count = 0;
       count == 0 || (long_path && root.native().size() <= MAX_PATH); ++count) {
    root /= std::wstring(L"video-\u03a9-") + std::to_wstring(count) +
            std::wstring(35, L'x');
    const auto storage = extended_path(root);
    VIDEO_CHECK(CreateDirectoryW(storage.c_str(), nullptr) ||
                GetLastError() == ERROR_ALREADY_EXISTS);
  }
  VIDEO_CHECK(SetEnvironmentVariableW(L"TMP", root.c_str()));
  const int result =
      test_buffer(long_path ? "buffer_long" : "buffer_unicode", pidfile, tool);
  VIDEO_CHECK(SetEnvironmentVariableW(L"TMP", nullptr));
  while (root != fs::absolute(dir)) {
    VIDEO_CHECK(RemoveDirectoryW(extended_path(root).c_str()));
    root = root.parent_path();
  }
  return result;
}

static int test_stage_retry() {
  auto media = std::make_shared<staged_media>();
  unsigned char byte = 0;
  VIDEO_CHECK(media->write(&byte, 1, stop_source{}) == io_status::ok);
  const auto directory = media->directory();
  const auto file = fs::path(directory) / L"input";
  handle reader;
  reader.reset(CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, 0, nullptr));
  VIDEO_CHECK(reader);
  media->close();
  media.reset();
  VIDEO_CHECK(GetFileAttributesW(file.c_str()) != INVALID_FILE_ATTRIBUTES);
  reader.reset();
  retry_reaps(reap_list());
  VIDEO_CHECK(GetFileAttributesW(directory.c_str()) == INVALID_FILE_ATTRIBUTES);
  return 0;
}
#endif

int main(int argc, char **argv) {
  VIDEO_CHECK(argc == 5);
  const std::string scenario = argv[1];
  const fs::path dir = fs::u8path(argv[2]);
  const auto file = dir / "child.pid";
  fs::create_directories(dir);
  fs::remove(file);
  env("FAKE_FFMPEG_PIDFILE", file.u8string());
  env("FAKE_FFMPEG_MODE",
      scenario == "stderr_flood"                                ? "stderr-flood"
      : scenario == "partial_frame"                             ? "partial"
      : scenario == "probe_stall" || scenario == "blocked_feed" ? "probe-stall"
      : scenario == "orphan"                                    ? "orphan"
                                                                : "stall");

#ifdef _WIN32
  if (scenario == "buffer_staging" || scenario == "buffer_real") {
    return test_buffer(scenario, file, argv[3]);
  }
  if (scenario == "buffer_long" || scenario == "buffer_unicode")
    return test_custom_directory(scenario == "buffer_long", dir, file, argv[3]);
  if (scenario == "stage_retry")
    return test_stage_retry();
#else
  if (scenario == "sigpipe" || scenario == "close_fds") {
    const bool feed = scenario == "sigpipe";
    env("FAKE_FFMPEG_MODE", feed ? "closed-stdin" : "check-fd");
    fd original, sentinel;
    if (!feed) {
      original.reset(open("/dev/null", O_RDONLY));
      VIDEO_CHECK(original.value >= 0);
      sentinel.reset(fcntl(original.value, F_DUPFD, 199));
      VIDEO_CHECK(sentinel.value >= 199 && fcntl(sentinel.value, F_GETFD) == 0);
      env("FAKE_FFMPEG_SENTINEL_FD", std::to_string(sentinel.value));
    }
    unsigned char byte = 0;
    child_process child;
    VIDEO_CHECK(child.spawn({argv[3]}, &byte, feed ? 1 : 0));
    if (feed)
      wait_pidfile(file);
    unsigned char output = 0;
    size_t got = 0;
    VIDEO_CHECK(child.read_exact(&output, 1, stop_source{}, got) ==
                io_status::ok);
    VIDEO_CHECK(output == 'Y');
    child.close();
    VIDEO_CHECK(live_children == 0);
    return 0;
  }
  if (scenario == "already_reaped") {
    env("FAKE_FFMPEG_MODE", "orphan");
    child_process child;
    VIDEO_CHECK(child.spawn({argv[3]}, nullptr, 0));
    const auto descendant = wait_pidfile(file);
    const auto leader = static_cast<pid_t>(last_pid.load());
    VIDEO_CHECK(waitpid(leader, nullptr, 0) == leader);
    child.close();
    // The unowned group must not receive a signal. Clean up its test member.
    std::this_thread::sleep_for(30ms);
    const bool survived = alive(descendant);
    if (survived)
      kill(static_cast<pid_t>(descendant), SIGKILL);
    VIDEO_CHECK(live_children == 0 && !alive(leader) && survived);
    return 0;
  }
  if (scenario == "retry_reap") {
    env("FAKE_FFMPEG_MODE", "stall");
    child_process child;
    VIDEO_CHECK(child.spawn({argv[3]}, nullptr, 0));
    const auto pid = wait_pidfile(file);
    defer_reap_for_test = true;
    child.close();
    defer_reap_for_test = false;
    VIDEO_CHECK(live_children == 1);
    VIDEO_CHECK(child.spawn({argv[3]}, nullptr, 0));
    VIDEO_CHECK(!alive(pid) && live_children == 1);
    child.close();
    VIDEO_CHECK(live_children == 0);
    return 0;
  }
#endif
  if (scenario == "missing") {
    VIDEO_CHECK(resolve_tool("ffmpeg", dir.u8string().c_str()).empty());
    VIDEO_CHECK(resolve_tool("ffprobe", dir.u8string().c_str()).empty());
    env("PATH", dir.u8string());
    VIDEO_CHECK(resolve_tool("ffmpeg").empty());
    VIDEO_CHECK(resolve_tool("ffprobe").empty());
    const auto tool = fs::u8path(argv[3]);
    fs::copy_file(tool, dir / tool.filename(),
                  fs::copy_options::overwrite_existing);
    VIDEO_CHECK(fs::u8path(resolve_tool("ffmpeg")).is_absolute());
    VIDEO_CHECK(resolve_tool("ffprobe").empty());
    VIDEO_CHECK(live_children == 0);
    fs::current_path(dir);
    env("PATH", ".");
    VIDEO_CHECK(resolve_tool("ffmpeg").empty());
    fs::remove(dir / tool.filename());
    return 0;
  }
  const bool probing = scenario == "probe_stall" || scenario == "blocked_feed";
  child_process child;
#ifdef _WIN32
  VIDEO_CHECK(child.spawn({probing ? argv[4] : argv[3]}));
#else
  const std::vector<unsigned char> feed(
      scenario == "blocked_feed" ? 64u << 20 : 0, 7);
  VIDEO_CHECK(
      child.spawn({probing ? argv[4] : argv[3]}, feed.data(), feed.size()));
#endif
  stop_source stop;
  stop.tearing_down = [] { return teardown_requested.load(); };
  std::atomic<int8_t> flag{0};
  stop.flag = reinterpret_cast<const int8_t *>(&flag);
  unsigned char rgb[48];
  size_t got = 0;

  if (!probing && scenario != "orphan") {
    VIDEO_CHECK(child.read_exact(rgb, sizeof(rgb), stop, got) == io_status::ok);
    VIDEO_CHECK(got == sizeof(rgb) && rgb[0] == 1);
  }
  if (scenario == "stall")
    stop.stall_ms = 700;
  const auto pid = wait_pidfile(file);
  if (scenario == "partial_frame" || scenario == "stderr_flood") {
    VIDEO_CHECK(
        child.read_exact(rgb, sizeof(rgb), stop, got) ==
        (scenario == "partial_frame" ? io_status::partial : io_status::eof));
    VIDEO_CHECK(got == (scenario == "partial_frame" ? 10 : 0));
    child.close();
  } else {
    std::atomic<bool> reading{false}, returned{false};
    io_status status = io_status::failed;
    clock::time_point finished;
    std::thread worker([&] {
      reading = true;
      status = child.read_exact(rgb, sizeof(rgb), stop, got);
      child.close();
      finished = clock::now();
      returned = true;
    });
    while (!reading)
      std::this_thread::yield();
    std::this_thread::sleep_for(100ms);
    VIDEO_CHECK(!returned);
    const auto requested = clock::now();
    if (scenario == "teardown")
      teardown_requested = true;
    else if (scenario == "session_cancel")
      stop.cancelled = true;
    else if (scenario != "stall")
      flag = 1;
    worker.join();
    const double latency =
        std::chrono::duration<double, std::milli>(finished - requested).count();
    std::printf("%s %.2f ms; leader %llu, fake %llu, tracked children %d\n",
                scenario.c_str(), latency,
                static_cast<unsigned long long>(last_pid.load()),
                static_cast<unsigned long long>(pid), live_children.load());
    VIDEO_CHECK(latency < 1000);
    VIDEO_CHECK(status == (scenario == "stall" ? io_status::stalled
                                               : io_status::cancelled));
  }
  if (scenario == "orphan") {
#ifndef _WIN32
    // Allow the system reaper to collect the descendant after group kill.
    const auto deadline = clock::now() + 1s;
    while (alive(pid) && clock::now() < deadline)
      std::this_thread::sleep_for(5ms);
    VIDEO_CHECK(!alive(last_pid) && !alive(pid));
#endif
  } else {
    VIDEO_CHECK(!alive(pid));
  }
  VIDEO_CHECK(live_children == 0);
  return 0;
}
