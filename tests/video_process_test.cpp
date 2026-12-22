#include "llama_dart_video_process_internal.h"
#include "video_test_support.h"

#ifdef _WIN32
#include <aclapi.h>
#include <sddl.h>
#endif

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
using security_descriptor_ptr = std::unique_ptr<void, decltype(&LocalFree)>;

static security_descriptor_ptr read_acl(const fs::path &path, PSID *owner,
                                        PACL &acl) {
  PSECURITY_DESCRIPTOR descriptor = nullptr;
  auto flags =
      DACL_SECURITY_INFORMATION | (owner ? OWNER_SECURITY_INFORMATION : 0);
  VIDEO_CHECK(GetNamedSecurityInfoW(path.c_str(), SE_FILE_OBJECT, flags, owner,
                                    nullptr, &acl, nullptr,
                                    &descriptor) == ERROR_SUCCESS);
  VIDEO_CHECK(acl && acl->AceCount != 0);
  return security_descriptor_ptr(descriptor, LocalFree);
}

static const ACCESS_ALLOWED_ACE &allowed_entry(PACL acl, DWORD index) {
  void *entry = nullptr;
  VIDEO_CHECK(GetAce(acl, index, &entry));
  const auto &ace = *static_cast<ACCESS_ALLOWED_ACE *>(entry);
  VIDEO_CHECK(ace.Header.AceType == ACCESS_ALLOWED_ACE_TYPE);
  return ace;
}

static void assert_owner_acl(const fs::path &path, PSID user) {
  PSID owner = nullptr;
  PACL acl = nullptr;
  const auto descriptor = read_acl(path, &owner, acl);
  SECURITY_DESCRIPTOR_CONTROL control = 0;
  DWORD revision = 0;
  VIDEO_CHECK(
      GetSecurityDescriptorControl(descriptor.get(), &control, &revision));
  // Wine synthesizes a SYSTEM entry and drops the protected bit when reading
  // these descriptors. Still check every principal it reports.
  const bool wine =
      GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version");
  VIDEO_CHECK(EqualSid(owner, user) && (wine || (control & SE_DACL_PROTECTED)));

  int users = 0, systems = 0;
  for (DWORD index = 0; index < acl->AceCount; ++index) {
    const auto &ace = allowed_entry(acl, index);
    VIDEO_CHECK(ace.Mask == FILE_ALL_ACCESS);
    const auto sid = const_cast<DWORD *>(&ace.SidStart);
    if (EqualSid(sid, user))
      ++users;
    else {
      VIDEO_CHECK(wine && IsWellKnownSid(sid, WinLocalSystemSid));
      ++systems;
    }
  }
  VIDEO_CHECK(users == 1 && systems <= 1);
}

static int test_stage_acl(const fs::path &dir) {
  const auto root =
      fs::absolute(dir) / (L"shared-" + std::to_wstring(GetCurrentProcessId()));
  PSECURITY_DESCRIPTOR parent_descriptor = nullptr;
  // Model a shared TMP with an inheritable Everyone ACE using synthetic input.
  VIDEO_CHECK(ConvertStringSecurityDescriptorToSecurityDescriptorW(
      L"D:P(A;OICI;FA;;;WD)", SDDL_REVISION_1, &parent_descriptor, nullptr));
  const std::unique_ptr<void, decltype(&LocalFree)> cleanup(parent_descriptor,
                                                            LocalFree);
  SECURITY_ATTRIBUTES share{sizeof(share), parent_descriptor, FALSE};
  VIDEO_CHECK(CreateDirectoryW(root.c_str(), &share));
  BOOL present = FALSE, defaulted = FALSE;
  PACL shared_acl = nullptr;
  VIDEO_CHECK(GetSecurityDescriptorDacl(parent_descriptor, &present,
                                        &shared_acl, &defaulted));
  VIDEO_CHECK(present && shared_acl);
  auto root_name = root.native();
  VIDEO_CHECK(SetNamedSecurityInfoW(root_name.data(), SE_FILE_OBJECT,
                                    DACL_SECURITY_INFORMATION |
                                        PROTECTED_DACL_SECURITY_INFORMATION,
                                    nullptr, nullptr, shared_acl,
                                    nullptr) == ERROR_SUCCESS);
  PACL actual_parent_acl = nullptr;
  const auto parent = read_acl(root, nullptr, actual_parent_acl);
  bool inherits_everyone = false;
  for (DWORD index = 0; index < actual_parent_acl->AceCount; ++index) {
    const auto &ace = allowed_entry(actual_parent_acl, index);
    if ((ace.Header.AceFlags & OBJECT_INHERIT_ACE) &&
        IsWellKnownSid(const_cast<DWORD *>(&ace.SidStart), WinWorldSid))
      inherits_everyone = true;
  }
  VIDEO_CHECK(inherits_everyone);
  VIDEO_CHECK(SetEnvironmentVariableW(L"TMP", root.c_str()));

  handle token;
  VIDEO_CHECK(OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token.value));
  alignas(TOKEN_USER) unsigned char
      user[sizeof(TOKEN_USER) + SECURITY_MAX_SID_SIZE];
  DWORD size = 0;
  VIDEO_CHECK(
      GetTokenInformation(token.value, TokenUser, user, sizeof(user), &size));
  const auto sid = reinterpret_cast<const TOKEN_USER *>(user)->User.Sid;

  staged_media media;
  const unsigned char byte = 42;
  VIDEO_CHECK(media.write(&byte, 1, stop_source{}) == io_status::ok);
  const fs::path path(media.directory());
  VIDEO_CHECK(path.parent_path() == root);
  assert_owner_acl(path, sid);
  assert_owner_acl(path / L"input", sid);
  media.close();
  VIDEO_CHECK(GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES);
  VIDEO_CHECK(RemoveDirectoryW(root.c_str()));
  return 0;
}

static constexpr size_t staging_chunk = 64 * 1024;

static void check_partial_stage(staged_media &media) {
  const fs::path directory(media.directory());
  VIDEO_CHECK(!directory.empty());
  WIN32_FILE_ATTRIBUTE_DATA attributes{};
  VIDEO_CHECK(GetFileAttributesExW((directory / L"input").c_str(),
                                   GetFileExInfoStandard, &attributes));
  VIDEO_CHECK(attributes.nFileSizeHigh == 0 &&
              attributes.nFileSizeLow == staging_chunk);
  media.close();
  VIDEO_CHECK(GetFileAttributesW(directory.c_str()) == INVALID_FILE_ATTRIBUTES);
  VIDEO_CHECK(live_children == 0);
}

static int test_stage_write_cancel() {
  stop_source stop;
  struct write_progress {
    std::atomic<bool> first_chunk{false};
    stop_source *stop;
  } progress{{false}, &stop};
  const stage_write_test_hooks hooks{
      nullptr,
      [](size_t offset, void *data) {
        auto &progress = *static_cast<write_progress *>(data);
        VIDEO_CHECK(offset == staging_chunk);
        progress.first_chunk = true;
        while (!progress.stop->stopped())
          std::this_thread::yield();
      },
      &progress,
  };
  staged_media media;
  const std::vector<unsigned char> input(3 * staging_chunk, 42);
  io_status result = io_status::failed;
  std::atomic<bool> done{false};
  std::thread writer([&] {
    stage_write_hooks = &hooks;
    result = media.write(input.data(), input.size(), stop);
    stage_write_hooks = nullptr;
    done = true;
  });

  const auto deadline = clock::now() + 5s;
  while (!progress.first_chunk && !done && clock::now() < deadline)
    std::this_thread::sleep_for(1ms);
  const bool had_written = progress.first_chunk;
  const auto start = clock::now();
  stop.cancelled = true;
  writer.join();
  timing("staging write cancellation", start, 250);
  VIDEO_CHECK(had_written && result == io_status::cancelled);
  check_partial_stage(media);
  return 0;
}

static int test_stage_disk_full() {
  const stage_write_test_hooks hooks{
      [](size_t offset, void *) -> DWORD {
        return offset == 0 ? ERROR_SUCCESS : ERROR_DISK_FULL;
      },
  };
  staged_media media;
  const std::vector<unsigned char> input(3 * staging_chunk, 42);
  stage_write_hooks = &hooks;
  const auto result = media.write(input.data(), input.size(), stop_source{});
  stage_write_hooks = nullptr;
  VIDEO_CHECK(result == io_status::failed);
  check_partial_stage(media);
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
  if (scenario == "stage_acl")
    return test_stage_acl(dir);
  if (scenario == "stage_write_cancel")
    return test_stage_write_cancel();
  if (scenario == "stage_disk_full")
    return test_stage_disk_full();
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
