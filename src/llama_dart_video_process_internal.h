#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if LLAMADART_VIDEO_SUBPROCESS
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
extern char **environ;
#endif
#endif

namespace llama_dart_video_internal {

using clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

enum class io_status { ok, eof, partial, cancelled, stalled, failed };

struct stop_source {
  std::atomic<const int8_t *> flag{nullptr};
  std::atomic<bool> cancelled{false};
  bool (*tearing_down)() = nullptr;
  int32_t stall_ms = 10000;
  clock::time_point deadline = clock::time_point::max();

  io_status check() const noexcept {
    if (stopped())
      return io_status::cancelled;
    return clock::now() >= deadline ? io_status::stalled : io_status::ok;
  }

  io_status check_wait(clock::time_point progress) const noexcept {
    const auto status = check();
    if (status != io_status::ok)
      return status;
    return clock::now() - progress >= std::chrono::milliseconds(stall_ms)
               ? io_status::stalled
               : io_status::ok;
  }

  bool stopped() const noexcept {
    static_assert(std::atomic<int8_t>::is_always_lock_free &&
                      sizeof(std::atomic<int8_t>) == sizeof(int8_t) &&
                      alignof(std::atomic<int8_t>) == alignof(int8_t),
                  "The caller-owned cancel byte must be readable atomically");
    const auto *byte = reinterpret_cast<const std::atomic<int8_t> *>(
        flag.load(std::memory_order_relaxed));
    return cancelled.load(std::memory_order_relaxed) ||
           (byte && byte->load(std::memory_order_relaxed) != 0) ||
           (tearing_down && tearing_down());
  }
};

#if defined(LLAMADART_TESTING)
inline std::atomic<int> live_children{0};
inline std::atomic<uint64_t> last_pid{0};
#ifndef _WIN32
inline std::atomic<bool> defer_reap_for_test{false};
#endif
#endif

#if LLAMADART_VIDEO_SUBPROCESS

inline std::string resolve_tool(const char *tool,
                                const char *directory = nullptr) {
#ifdef _WIN32
  constexpr wchar_t separator = L';';
  const std::wstring name = std::filesystem::u8path(tool).wstring() + L".exe";
  const wchar_t *environment = _wgetenv(L"PATH");
  const std::wstring path = environment ? environment : L"";
#else
  constexpr char separator = ':';
  const std::string name = tool;
  const char *environment = std::getenv("PATH");
  const std::string path = environment ? environment : "";
#endif
  if (directory && *directory) {
    const auto dir = std::filesystem::u8path(directory);
    const auto candidate = dir / name;
    std::error_code error;
    return dir.is_absolute() &&
                   std::filesystem::is_regular_file(candidate, error)
               ? candidate.u8string()
               : std::string{};
  }
  for (size_t begin = 0; begin < path.size();) {
    const size_t end = path.find(separator, begin);
    const std::filesystem::path dir(path.substr(begin, end - begin));
    const auto candidate = dir / name;
    std::error_code error;
    if (dir.is_absolute() &&
        std::filesystem::is_regular_file(candidate, error)) {
      return candidate.u8string();
    }
    if (end == path.npos)
      break;
    begin = end + 1;
  }
  return {};
}

inline void child_started(uint64_t pid) noexcept {
#if defined(LLAMADART_TESTING)
  ++live_children;
  last_pid = pid;
#else
  (void)pid;
#endif
}

inline void child_reaped() noexcept {
#if defined(LLAMADART_TESTING)
  --live_children;
#endif
}

#ifndef _WIN32

struct fd {
  int value = -1;
  ~fd() { reset(); }
  fd() = default;
  fd(const fd &) = delete;
  fd &operator=(const fd &) = delete;
  void reset(int next = -1) noexcept {
    if (value >= 0)
      close(value);
    value = next;
  }
  void swap(fd &other) noexcept { std::swap(value, other.value); }
};

inline bool make_pipe(fd &reader, fd &writer) noexcept {
  int ends[2];
#ifdef __linux__
  if (pipe2(ends, O_CLOEXEC) < 0)
    return false;
#else
  if (pipe(ends) < 0)
    return false;
#endif
  reader.reset(ends[0]);
  writer.reset(ends[1]);
  for (fd *end : {&reader, &writer}) {
    if (end->value <= STDERR_FILENO) {
      const int moved = fcntl(end->value, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
      if (moved < 0)
        return false;
      end->reset(moved);
    }
#ifndef __linux__
    if (fcntl(end->value, F_SETFD, FD_CLOEXEC) < 0)
      return false;
#endif
  }
  return true;
}

inline bool nonblocking(int endpoint) noexcept {
  return fcntl(endpoint, F_SETFL, O_NONBLOCK) == 0;
}

inline ssize_t write_pipe(int pipe, const unsigned char *data,
                          size_t size) noexcept {
#ifdef F_SETNOSIGPIPE
  return write(pipe, data, size);
#else
  sigset_t mask, old, pending;
  sigemptyset(&mask);
  sigaddset(&mask, SIGPIPE);
  if (pthread_sigmask(SIG_BLOCK, &mask, &old) != 0) {
    errno = EIO;
    return -1;
  }
  const bool already_pending =
      sigpending(&pending) != 0 || sigismember(&pending, SIGPIPE) == 1;
  const ssize_t count = write(pipe, data, size);
  const int error = errno;
  if (count < 0 && error == EPIPE && !already_pending) {
    const timespec now{};
    while (sigtimedwait(&mask, nullptr, &now) < 0 && errno == EINTR) {
    }
  }
  pthread_sigmask(SIG_SETMASK, &old, nullptr);
  errno = error;
  return count;
#endif
}

struct child_record {
  pid_t pid = -1;
  fd pidfd;
  child_record *next = nullptr;

  bool reap() const noexcept {
#if defined(LLAMADART_TESTING)
    if (defer_reap_for_test.load())
      return false;
#endif
    const pid_t waited = waitpid(pid, nullptr, WNOHANG);
    return waited == pid || (waited < 0 && errno == ECHILD);
  }

  void signal() const noexcept {
    siginfo_t info{};
    int result;
    do {
      result = waitid(P_PID, static_cast<id_t>(pid), &info,
                      WEXITED | WNOHANG | WNOWAIT);
    } while (result < 0 && errno == EINTR);
    if (result != 0)
      return;
    kill(-pid, SIGKILL);
#if defined(__linux__) && defined(SYS_pidfd_send_signal)
    if (pidfd.value >= 0) {
      syscall(SYS_pidfd_send_signal, pidfd.value, SIGKILL, nullptr, 0);
      return;
    }
#endif
    // The child is normally in the group just signalled. Avoid a second
    // numeric signal if the group leader exited and may already be reaped.
    if (info.si_pid == 0)
      kill(pid, SIGKILL);
  }
};

struct pending_reaps {
  std::mutex mutex;
  child_record *head = nullptr;
};

inline pending_reaps &reap_list() {
  static auto *const list = new pending_reaps;
  return *list;
}

inline void retry_reaps(pending_reaps &list) noexcept {
  std::lock_guard<std::mutex> lock(list.mutex);
  for (auto **entry = &list.head; *entry;) {
    auto *child = *entry;
    if (child->reap()) {
      *entry = child->next;
      delete child;
      child_reaped();
    } else {
      entry = &child->next;
    }
  }
}

class child_process {
public:
  ~child_process() { close(); }

  bool spawn(const std::vector<std::string> &argv, const unsigned char *input,
             size_t size) {
    close();
    reaps_ = &reap_list();
    retry_reaps(*reaps_);
    auto record = std::make_unique<child_record>();
    std::vector<char *> args;
    args.reserve(argv.size() + 1);
    for (const auto &arg : argv)
      args.push_back(const_cast<char *>(arg.c_str()));
    args.push_back(nullptr);
    fd out, child_out, child_in, in;
    if (!make_pipe(out, child_out) || !nonblocking(out.value) ||
        (size && (!make_pipe(child_in, in) || !nonblocking(in.value)))) {
      return false;
    }
#ifdef F_SETNOSIGPIPE
    if (size && fcntl(in.value, F_SETNOSIGPIPE, 1) < 0)
      return false;
#endif
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0)
      return false;
    posix_spawnattr_t attr;
    const bool have_attr = posix_spawnattr_init(&attr) == 0;
    const bool stdin_ok =
        size ? posix_spawn_file_actions_adddup2(&actions, child_in.value,
                                                STDIN_FILENO) == 0
             : posix_spawn_file_actions_addopen(&actions, STDIN_FILENO,
                                                "/dev/null", O_RDONLY, 0) == 0;
    short flags =
        POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK;
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
    flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
    sigset_t defaults, mask;
    sigemptyset(&defaults);
    sigaddset(&defaults, SIGPIPE);
    const bool have_mask = pthread_sigmask(SIG_SETMASK, nullptr, &mask) == 0;
    sigdelset(&mask, SIGPIPE);
    const bool ready =
        have_attr && have_mask && stdin_ok &&
        posix_spawn_file_actions_adddup2(&actions, child_out.value,
                                         STDOUT_FILENO) == 0 &&
        posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null",
                                         O_WRONLY, 0) == 0 &&
        posix_spawnattr_setpgroup(&attr, 0) == 0 &&
        posix_spawnattr_setsigdefault(&attr, &defaults) == 0 &&
        posix_spawnattr_setsigmask(&attr, &mask) == 0 &&
        posix_spawnattr_setflags(&attr, flags) == 0;
    const bool descriptors_ok =
#ifdef __linux__
        posix_spawn_file_actions_addclosefrom_np(&actions, STDERR_FILENO + 1) ==
        0;
#else
        true; // POSIX_SPAWN_CLOEXEC_DEFAULT
#endif
    const bool started = ready && descriptors_ok &&
                         posix_spawn(&record->pid, args[0], &actions, &attr,
                                     args.data(), environ) == 0;
    if (have_attr)
      posix_spawnattr_destroy(&attr);
    posix_spawn_file_actions_destroy(&actions);
    if (!started)
      return false;
#if defined(__linux__) && defined(SYS_pidfd_open) &&                           \
    defined(SYS_pidfd_send_signal)
    record->pidfd.reset(
        static_cast<int>(syscall(SYS_pidfd_open, record->pid, 0)));
#endif
    child_started(record->pid);
    child_ = std::move(record);
    output_.swap(out);
    input_.swap(in);
    feed_ = input;
    remaining_ = size;
    return true;
  }

  io_status read_exact(unsigned char *data, size_t size,
                       const stop_source &stop, size_t &got) noexcept {
    got = 0;
    auto progress = clock::now();
    while (got < size) {
      if (const auto status = stop.check_wait(progress); status != io_status::ok)
        return status;
      pollfd endpoints[] = {{output_.value, POLLIN, 0},
                            {input_.value, POLLOUT, 0}};
      if (poll(endpoints, 2, 20) < 0) {
        if (errno == EINTR)
          continue;
        return io_status::failed;
      }
      if (endpoints[1].revents) {
        const auto count = write_pipe(input_.value, feed_,
                                      std::min<size_t>(remaining_, 65536));
        if (count > 0) {
          feed_ += count;
          remaining_ -= count;
          progress = clock::now();
        }
        if (remaining_ == 0 ||
            (count < 0 && errno != EAGAIN && errno != EINTR)) {
          input_.reset();
        }
      }
      if (endpoints[0].revents) {
        const auto count = read(output_.value, data + got,
                                std::min<size_t>(size - got, 65536));
        if (count == 0)
          return got ? io_status::partial : io_status::eof;
        if (count < 0) {
          if (errno == EAGAIN || errno == EINTR)
            continue;
          return io_status::failed;
        }
        got += count;
        progress = clock::now();
      }
    }
    return io_status::ok;
  }

  void close() noexcept {
    if (!child_) {
      if (reaps_)
        retry_reaps(*reaps_);
      return;
    }
    child_->signal();
    input_.reset();
    output_.reset();
    const auto deadline = clock::now() + 200ms;
    while (!child_->reap()) {
      if (clock::now() >= deadline) {
        std::lock_guard<std::mutex> lock(reaps_->mutex);
        child_->next = reaps_->head;
        reaps_->head = child_.release();
        return;
      }
      usleep(1000);
    }
    child_.reset();
    child_reaped();
    retry_reaps(*reaps_);
  }

private:
  fd input_, output_;
  std::unique_ptr<child_record> child_;
  pending_reaps *reaps_ = nullptr;
  const unsigned char *feed_ = nullptr;
  size_t remaining_ = 0;
};

#else

struct handle {
  HANDLE value = nullptr;
  ~handle() { reset(); }
  handle() = default;
  handle(const handle &) = delete;
  handle &operator=(const handle &) = delete;
  explicit operator bool() const noexcept {
    return value && value != INVALID_HANDLE_VALUE;
  }
  void reset(HANDLE next = nullptr) noexcept {
    if (*this)
      CloseHandle(value);
    value = next;
  }
};

inline std::wstring quote(const std::wstring &arg) {
  std::wstring quoted = L"\"";
  size_t slashes = 0;
  for (wchar_t ch : arg) {
    if (ch == L'\\') {
      ++slashes;
    } else {
      quoted.append(ch == L'"' ? 2 * slashes + 1 : slashes, L'\\');
      quoted += ch;
      slashes = 0;
    }
  }
  quoted.append(2 * slashes, L'\\');
  return quoted + L'"';
}

struct pipe_endpoint {
  handle pipe, event;
  OVERLAPPED request{};
  bool pending = false;

  bool create(handle &child, SECURITY_ATTRIBUTES &inherit) {
    static std::atomic<uint64_t> counter{0};
    const std::wstring name = L"\\\\.\\pipe\\llamadart-video-" +
                              std::to_wstring(GetCurrentProcessId()) + L"-" +
                              std::to_wstring(GetTickCount64()) + L"-" +
                              std::to_wstring(++counter);
    pipe.reset(CreateNamedPipeW(name.c_str(),
                                PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED |
                                    FILE_FLAG_FIRST_PIPE_INSTANCE,
                                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE |
                                    PIPE_REJECT_REMOTE_CLIENTS,
                                1, 65536, 65536, 0, nullptr));
    if (!pipe)
      return false;
    child.reset(CreateFileW(name.c_str(), GENERIC_WRITE, 0, &inherit,
                            OPEN_EXISTING, 0, nullptr));
    if (!child)
      return false;
    event.reset(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    if (!event)
      return false;
    request = {};
    request.hEvent = event.value;
    return true;
  }

  DWORD transfer(unsigned char *buffer, DWORD size, DWORD &count) noexcept {
    if (pending) {
      if (GetOverlappedResult(pipe.value, &request, &count, FALSE)) {
        pending = false;
        return ERROR_SUCCESS;
      }
      const DWORD error = GetLastError();
      pending = error == ERROR_IO_INCOMPLETE;
      return pending ? ERROR_IO_PENDING : error;
    }
    ResetEvent(event.value);
    const BOOL ok = ReadFile(pipe.value, buffer, size, &count, &request);
    if (ok)
      return ERROR_SUCCESS;
    const DWORD error = GetLastError();
    pending = error == ERROR_IO_PENDING;
    return error;
  }

  void close() noexcept {
    if (pending) {
      CancelIoEx(pipe.value, &request);
      DWORD count = 0;
      GetOverlappedResult(pipe.value, &request, &count, TRUE);
      pending = false;
    }
    pipe.reset();
    event.reset();
  }
};

class staged_media;

struct staging_cleanup_error {
  const char *operation = nullptr;
  DWORD code = ERROR_SUCCESS;
};

struct windows_cleanup {
  handle process;
  std::shared_ptr<staged_media> media;
  std::wstring directory, file;
  windows_cleanup *next = nullptr;

  bool complete() noexcept {
    if (process) {
      if (WaitForSingleObject(process.value, 0) != WAIT_OBJECT_0)
        return false;
      process.reset();
      child_reaped();
    }
    media.reset();
    return remove_staging().code == ERROR_SUCCESS;
  }

  staging_cleanup_error remove_staging() noexcept {
    if (!file.empty()) {
      if (!DeleteFileW(file.c_str())) {
        const auto error = GetLastError();
        if (error != ERROR_FILE_NOT_FOUND && error != ERROR_PATH_NOT_FOUND)
          return {"DeleteFileW", error};
      }
      file.clear();
    }
    if (!directory.empty() && !RemoveDirectoryW(directory.c_str())) {
      const auto error = GetLastError();
      if (error != ERROR_FILE_NOT_FOUND && error != ERROR_PATH_NOT_FOUND)
        return {"RemoveDirectoryW", error};
    }
    return {};
  }
};

struct pending_reaps {
  std::mutex mutex;
  windows_cleanup *head = nullptr;
};

inline pending_reaps &reap_list() {
  static auto *const list = new pending_reaps;
  return *list;
}

inline void defer_cleanup(pending_reaps &list,
                          std::unique_ptr<windows_cleanup> entry) noexcept {
  std::lock_guard<std::mutex> lock(list.mutex);
  entry->next = list.head;
  list.head = entry.release();
}

inline void retry_reaps(pending_reaps &list) noexcept {
  windows_cleanup *head;
  {
    std::lock_guard<std::mutex> lock(list.mutex);
    head = std::exchange(list.head, nullptr);
  }
  while (head) {
    std::unique_ptr<windows_cleanup> entry(head);
    head = entry->next;
    // Releasing the last media reference can add another cleanup entry.
    if (!entry->complete())
      defer_cleanup(list, std::move(entry));
  }
}

inline std::wstring extended_path(const std::filesystem::path &path) {
  const auto name = path.lexically_normal().native();
  if (name.compare(0, 4, LR"(\\?\)") == 0)
    return name;
  if (name.compare(0, 2, LR"(\\)") == 0)
    return LR"(\\?\UNC\)" + name.substr(2);
  return LR"(\\?\)" + name;
}

inline std::filesystem::path environment_path(const wchar_t *key) {
  const DWORD size = GetEnvironmentVariableW(key, nullptr, 0);
  if (!size)
    return {};
  std::wstring value(size, L'\0');
  const DWORD copied = GetEnvironmentVariableW(key, value.data(), size);
  if (copied == 0 || copied >= size)
    return {};
  value.resize(copied);
  std::filesystem::path root(value);
  return root.is_absolute() ? root : std::filesystem::path{};
}

inline std::vector<std::filesystem::path> temporary_roots() {
  std::vector<std::filesystem::path> roots;
  const auto append = [&](std::filesystem::path root) {
    if (!root.empty() &&
        std::find(roots.begin(), roots.end(), root) == roots.end()) {
      roots.push_back(std::move(root));
    }
  };
  append(environment_path(L"TMP"));
  append(environment_path(L"TEMP"));
  const auto appdata = environment_path(L"LOCALAPPDATA");
  if (!appdata.empty())
    append(appdata / L"Temp");
  append(environment_path(L"USERPROFILE"));
  return roots;
}

class staged_permissions {
public:
  staged_permissions() = default;
  staged_permissions(const staged_permissions &) = delete;
  staged_permissions &operator=(const staged_permissions &) = delete;

  bool initialize() noexcept {
    handle token;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token.value))
      return false;
    DWORD size = 0;
    if (!GetTokenInformation(token.value, TokenUser, user_, sizeof(user_),
                             &size))
      return false;
    const auto sid = reinterpret_cast<const TOKEN_USER *>(user_)->User.Sid;
    auto *acl = reinterpret_cast<ACL *>(acl_);
    // The protected DACL excludes permissions inherited from a shared temp
    // root.
    return InitializeAcl(acl, sizeof(acl_), ACL_REVISION) &&
           AddAccessAllowedAceEx(acl, ACL_REVISION,
                                 OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE,
                                 FILE_ALL_ACCESS, sid) &&
           InitializeSecurityDescriptor(&descriptor_,
                                        SECURITY_DESCRIPTOR_REVISION) &&
           SetSecurityDescriptorOwner(&descriptor_, sid, FALSE) &&
           SetSecurityDescriptorDacl(&descriptor_, TRUE, acl, FALSE) &&
           SetSecurityDescriptorControl(&descriptor_, SE_DACL_PROTECTED,
                                        SE_DACL_PROTECTED);
  }

  SECURITY_ATTRIBUTES *attributes() noexcept { return &attributes_; }

private:
  alignas(TOKEN_USER) unsigned char user_[sizeof(TOKEN_USER) +
                                          SECURITY_MAX_SID_SIZE];
  alignas(ACL) unsigned char acl_[sizeof(ACL) +
                                  offsetof(ACCESS_ALLOWED_ACE, SidStart) +
                                  SECURITY_MAX_SID_SIZE];
  SECURITY_DESCRIPTOR descriptor_{};
  SECURITY_ATTRIBUTES attributes_{sizeof(SECURITY_ATTRIBUTES), &descriptor_,
                                  FALSE};
};

inline bool supports_file_acls(const std::filesystem::path &root) {
  handle directory;
  directory.reset(
      CreateFileW(extended_path(root).c_str(), FILE_READ_ATTRIBUTES,
                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                  nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr));
  DWORD flags = 0;
  return directory &&
         GetVolumeInformationByHandleW(directory.value, nullptr, 0, nullptr,
                                       nullptr, &flags, nullptr, 0) &&
         (flags & FILE_PERSISTENT_ACLS);
}

#if defined(LLAMADART_TESTING)
struct stage_write_test_hooks {
  DWORD (*write_error)(size_t offset, void *data) = nullptr;
  void (*after_chunk)(size_t offset, void *data) = nullptr;
  void *data = nullptr;
};

inline thread_local const stage_write_test_hooks *stage_write_hooks = nullptr;
#endif

inline void wait_for_staging_retry(const handle &timer,
                                   clock::time_point until) noexcept {
  const auto delay = until - clock::now();
  if (delay <= 0ns)
    return;
  if (timer) {
    using timer_ticks = std::chrono::duration<int64_t, std::ratio<1, 10000000>>;
    LARGE_INTEGER due{};
    due.QuadPart = -std::chrono::ceil<timer_ticks>(delay).count();
    const auto timeout = static_cast<DWORD>(
        std::chrono::ceil<std::chrono::milliseconds>(delay).count());
    if (SetWaitableTimer(timer.value, &due, 0, nullptr, nullptr, FALSE) &&
        WaitForSingleObject(timer.value, timeout) == WAIT_OBJECT_0)
      return;
  }
  // Older Windows versions may reject the high-resolution flag. Yield in
  // short intervals rather than depending on the system timer tick.
  while (clock::now() < until)
    SwitchToThread();
}

class staged_media {
public:
  ~staged_media() { cleanup(0ms); }

  void close() noexcept { cleanup(20ms); }

  const std::wstring &directory() const noexcept { return directory_; }

  io_status write(const unsigned char *input, size_t size,
                  const stop_source &stop) {
    if (const auto status = stop.check(); status != io_status::ok)
      return status;
    reaps_ = &reap_list();
    retry_reaps(*reaps_);
    staged_permissions permissions;
    if (!permissions.initialize())
      return io_status::failed;
    auto entry = std::make_unique<windows_cleanup>();
    static std::atomic<uint64_t> counter{0};
    const auto name =
        L"llamadart-video-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
        std::to_wstring(GetTickCount64()) + L"-" + std::to_wstring(++counter);
    std::wstring file_path;
    for (const auto &root : temporary_roots()) {
      if (const auto status = stop.check(); status != io_status::ok)
        return status;
      const auto path = (root / name).lexically_normal();
      // The child opens a relative file through its working directory.
      // Some Windows loaders require a short working directory even when the
      // underlying file APIs support longer paths.
      if (path.native().size() >= MAX_PATH || !supports_file_acls(root))
        continue;
      directory_ = path.native();
      entry->directory = extended_path(path);
      file_path = extended_path(path / L"input");
      if (CreateDirectoryW(entry->directory.c_str(),
                           permissions.attributes())) {
        entry_ = std::move(entry);
        break;
      }
    }
    if (!entry_)
      return io_status::failed;

    handle file, event;
    file.reset(CreateFileW(
        file_path.c_str(), GENERIC_WRITE, 0, permissions.attributes(),
        CREATE_NEW, FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_OVERLAPPED, nullptr));
    if (!file)
      return io_status::failed;
    entry_->file = std::move(file_path);
    event.reset(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    if (!event)
      return io_status::failed;

    for (size_t offset = 0; offset < size;) {
      if (const auto status = stop.check(); status != io_status::ok)
        return status;
      const DWORD bytes =
          static_cast<DWORD>(std::min<size_t>(size - offset, 1 << 16));
      DWORD written = 0;
      OVERLAPPED request{};
      request.hEvent = event.value;
      request.Offset = static_cast<DWORD>(offset);
      request.OffsetHigh =
          static_cast<DWORD>(static_cast<uint64_t>(offset) >> 32);
      ResetEvent(event.value);
      DWORD error = ERROR_SUCCESS;
#if defined(LLAMADART_TESTING)
      if (stage_write_hooks && stage_write_hooks->write_error)
        error = stage_write_hooks->write_error(offset, stage_write_hooks->data);
#endif
      if (error == ERROR_SUCCESS &&
          !WriteFile(file.value, input + offset, bytes, &written, &request))
        error = GetLastError();
      if (error != ERROR_SUCCESS) {
        if (error != ERROR_IO_PENDING)
          return io_status::failed;
        const auto progress = clock::now();
        for (;;) {
          const DWORD done = WaitForSingleObject(event.value, 20);
          if (done == WAIT_OBJECT_0) {
            if (!GetOverlappedResult(file.value, &request, &written, FALSE))
              return io_status::failed;
            break;
          }
          const auto status = stop.check_wait(progress);
          if (status != io_status::ok || done != WAIT_TIMEOUT) {
            CancelIoEx(file.value, &request);
            GetOverlappedResult(file.value, &request, &written, TRUE);
            return status != io_status::ok ? status : io_status::failed;
          }
        }
      }
      if (written != bytes)
        return io_status::failed;
      offset += written;
#if defined(LLAMADART_TESTING)
      if (stage_write_hooks && stage_write_hooks->after_chunk)
        stage_write_hooks->after_chunk(offset, stage_write_hooks->data);
#endif
    }
    return stop.check();
  }

private:
  void cleanup(std::chrono::milliseconds budget) noexcept {
    if (!entry_)
      return;
    const auto start = clock::now();
    const auto deadline = start + budget;
#if defined(LLAMADART_TESTING)
    unsigned attempts = 1;
#endif
    auto error = entry_->remove_staging();
    if (error.code != ERROR_SUCCESS && clock::now() < deadline) {
      handle timer;
      // CREATE_WAITABLE_TIMER_HIGH_RESOLUTION is absent from some SDK headers.
      constexpr DWORD high_resolution_timer = 0x00000002;
      timer.reset(CreateWaitableTimerExW(nullptr, nullptr, high_resolution_timer,
                                        TIMER_MODIFY_STATE | SYNCHRONIZE));
      do {
        wait_for_staging_retry(timer, std::min(deadline, clock::now() + 1ms));
        // Always try once after waking, even if scheduling crossed the deadline.
        error = entry_->remove_staging();
#if defined(LLAMADART_TESTING)
        ++attempts;
#endif
      } while (error.code != ERROR_SUCCESS && clock::now() < deadline);
    }
    if (error.code == ERROR_SUCCESS) {
      entry_.reset();
      return;
    }
#if defined(LLAMADART_TESTING)
    const double elapsed =
        std::chrono::duration<double, std::milli>(clock::now() - start).count();
    std::fprintf(stderr,
                 "llamadart: Windows staging cleanup deferred after %u attempts "
                 "in %.2f ms (%s error %lu)\n",
                 attempts, elapsed, error.operation,
                 static_cast<unsigned long>(error.code));
#endif
    defer_cleanup(*reaps_, std::move(entry_));
  }

  std::unique_ptr<windows_cleanup> entry_;
  std::wstring directory_;
  pending_reaps *reaps_ = nullptr;
};

class child_process {
public:
  ~child_process() { close(); }

  bool spawn(const std::vector<std::string> &argv,
             const std::shared_ptr<staged_media> &media = {}) {
    close();
    reaps_ = &reap_list();
    retry_reaps(*reaps_);
    auto cleanup = std::make_unique<windows_cleanup>();
    cleanup->media = media;
    const auto application = std::filesystem::u8path(argv[0]).wstring();
    std::wstring command;
    for (const auto &arg : argv) {
      if (!command.empty())
        command += L' ';
      command += quote(std::filesystem::u8path(arg).wstring());
    }

    SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
    handle child_in, child_out, child_err;
    child_err.reset(CreateFileW(L"NUL", GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                                OPEN_EXISTING, 0, nullptr));
    child_in.reset(CreateFileW(L"NUL", GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                               OPEN_EXISTING, 0, nullptr));
    if (!child_err || !child_in || !output_.create(child_out, inherit))
      return false;

    job_.reset(CreateJobObjectW(nullptr, nullptr));
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags =
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job_ ||
        !SetInformationJobObject(job_.value, JobObjectExtendedLimitInformation,
                                 &limits, sizeof(limits)))
      return false;
    SIZE_T bytes = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
    std::vector<unsigned char> storage(bytes);
    auto *attributes =
        reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(attributes, 1, 0, &bytes))
      return false;

    HANDLE inherited[] = {child_in.value, child_out.value, child_err.value};
    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = inherited[0];
    startup.StartupInfo.hStdOutput = inherited[1];
    startup.StartupInfo.hStdError = inherited[2];
    startup.lpAttributeList = attributes;
    PROCESS_INFORMATION child{};
    const bool started =
        UpdateProcThreadAttribute(attributes, 0,
                                  PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited,
                                  sizeof(inherited), nullptr, nullptr) &&
        CreateProcessW(
            application.c_str(), command.data(), nullptr, nullptr, TRUE,
            EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW | CREATE_SUSPENDED,
            nullptr, media ? media->directory().c_str() : nullptr,
            &startup.StartupInfo, &child);
    DeleteProcThreadAttributeList(attributes);
    if (!started)
      return false;
    handle thread;
    thread.reset(child.hThread);
    cleanup->process.reset(child.hProcess);
    child_ = std::move(cleanup);
    child_started(child.dwProcessId);
    assigned_ =
        AssignProcessToJobObject(job_.value, child_->process.value) != 0;
    if (!assigned_ || ResumeThread(thread.value) == DWORD(-1)) {
      close();
      return false;
    }
    return true;
  }

  io_status read_exact(unsigned char *data, size_t size,
                       const stop_source &stop, size_t &got) noexcept {
    got = 0;
    auto progress = clock::now();
    while (got < size) {
      if (const auto status = stop.check_wait(progress); status != io_status::ok)
        return status;
      DWORD count = 0;
      const DWORD result = output_.transfer(
          data + got, static_cast<DWORD>(std::min<size_t>(size - got, 65536)),
          count);
      if (result == ERROR_BROKEN_PIPE || result == ERROR_PIPE_NOT_CONNECTED ||
          (result == ERROR_SUCCESS && count == 0)) {
        return got ? io_status::partial : io_status::eof;
      }
      if (result == ERROR_SUCCESS) {
        got += count;
        progress = clock::now();
      } else if (result != ERROR_IO_PENDING) {
        return io_status::failed;
      } else if (WaitForSingleObject(output_.event.value, 20) == WAIT_FAILED) {
        return io_status::failed;
      }
    }
    return io_status::ok;
  }

  void close() noexcept {
    if (child_) {
      const HANDLE process = child_->process.value;
      if (!assigned_ || !TerminateJobObject(job_.value, 1))
        TerminateProcess(process, 1);
      job_.reset();
      output_.close();
      WaitForSingleObject(process, 180);
      if (child_->complete())
        child_.reset();
      else
        defer_cleanup(*reaps_, std::move(child_));
    }
    if (reaps_)
      retry_reaps(*reaps_);
  }

private:
  handle job_;
  pipe_endpoint output_;
  std::unique_ptr<windows_cleanup> child_;
  pending_reaps *reaps_ = nullptr;
  bool assigned_ = false;
};

#endif
#endif

} // namespace llama_dart_video_internal
