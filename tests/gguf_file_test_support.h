#pragma once

#include "ggml.h"
#include "llama_dart_wrapper.h"
#include "llama_dart_gguf_internal.h"

#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace gguf_file_test {

namespace fs = std::filesystem;

class temp_directory {
public:
  explicit temp_directory(const char *name)
      : path(fs::temp_directory_path() /
             (std::string(name) + "-" +
              std::to_string(std::chrono::steady_clock::now()
                                 .time_since_epoch()
                                 .count()))) {
    assert(fs::create_directory(path));
  }

  ~temp_directory() { fs::remove_all(path); }

  const fs::path path;
};

inline void write_bytes(const fs::path &path, const std::string &bytes) {
  std::ofstream file(path, std::ios::binary);
  assert(file.write(bytes.data(), bytes.size()));
}

inline void capture_log(ggml_log_level, const char *text, void *context) {
  *static_cast<std::string *>(context) += text;
}

inline void check_private(const std::string &log, const char *marker,
                          const char *source) {
  if (log.find(marker) != std::string::npos) {
    std::fprintf(stderr, "%s contained the test filename marker\n", source);
    std::abort();
  }
}

template <typename Probe>
void with_unreadable_file(const fs::path &path, Probe probe) {
  write_bytes(path, "test");
#ifdef _WIN32
  const HANDLE lock =
      CreateFileW(path.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING,
                  FILE_ATTRIBUTE_NORMAL, nullptr);
  assert(lock != INVALID_HANDLE_VALUE);
  probe(path.u8string().c_str());
  assert(CloseHandle(lock));
#else
  if (geteuid() != 0) {
    assert(chmod(path.c_str(), 0) == 0);
    probe(path.c_str());
    assert(chmod(path.c_str(), S_IRUSR | S_IWUSR) == 0);
  }
#endif
}

template <typename Probe>
std::string capture_stderr(const fs::path &path, Probe probe) {
  assert(std::fflush(stderr) == 0);
#ifdef _WIN32
  FILE *capture = _wfopen(path.c_str(), L"w+b");
#else
  FILE *capture = std::fopen(path.c_str(), "w+b");
#endif
  assert(capture);
#ifdef _WIN32
  const int fd = _fileno(stderr);
  const int original = _dup(fd);
  assert(original >= 0 && _dup2(_fileno(capture), fd) == 0);
#else
  const int fd = fileno(stderr);
  const int original = dup(fd);
  assert(original >= 0 && dup2(fileno(capture), fd) == fd);
#endif
  probe();
  assert(std::fflush(stderr) == 0);
#ifdef _WIN32
  assert(_dup2(original, fd) == 0 && _close(original) == 0);
#else
  assert(dup2(original, fd) == fd && close(original) == 0);
#endif
  std::rewind(capture);
  std::string log;
  char buffer[4096];
  for (size_t size;
       (size = std::fread(buffer, 1, sizeof(buffer), capture)) != 0;) {
    log.append(buffer, size);
  }
  assert(!std::ferror(capture) && std::fclose(capture) == 0);
  return log;
}

#ifndef _WIN32
inline void exec_probe(const char *exe, const char *mode, const char *arg) {
  char *const args[] = {const_cast<char *>(exe), const_cast<char *>(mode),
                        const_cast<char *>(arg), nullptr};
  execv(exe, args);
  _exit(127);
}

inline std::string capture_child_stderr(const char *exe, const char *mode,
                                        const char *arg) {
  int pipe_fds[2];
  assert(pipe(pipe_fds) == 0);
  const pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    if (close(pipe_fds[0]) != 0 || dup2(pipe_fds[1], STDERR_FILENO) < 0 ||
        close(pipe_fds[1]) != 0) {
      _exit(126);
    }
    exec_probe(exe, mode, arg);
  }
  assert(close(pipe_fds[1]) == 0);
  std::string log;
  char buffer[4096];
  for (;;) {
    const ssize_t size = read(pipe_fds[0], buffer, sizeof(buffer));
    if (size < 0 && errno == EINTR)
      continue;
    assert(size >= 0);
    if (size == 0)
      break;
    log.append(buffer, static_cast<size_t>(size));
  }
  assert(close(pipe_fds[0]) == 0);
  int status = 0;
  pid_t waited;
  do {
    waited = waitpid(child, &status, 0);
  } while (waited < 0 && errno == EINTR);
  if (waited != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    std::fputs(log.c_str(), stderr);
    std::abort();
  }
  return log;
}

inline void check_fifo_probe(const char *exe, const fs::path &path) {
  const pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    exec_probe(exe, "--fifo-probe", path.c_str());
  }
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  int status = 0;
  for (;;) {
    const pid_t waited = waitpid(child, &status, WNOHANG);
    if (waited == child) {
      assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
      return;
    }
    assert(waited == 0 || errno == EINTR);
    if (std::chrono::steady_clock::now() >= deadline)
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  assert(kill(child, SIGKILL) == 0);
  while (waitpid(child, &status, 0) < 0) {
    assert(errno == EINTR);
  }
  std::fputs("Writerless FIFO probe exceeded the 3 second deadline\n", stderr);
  std::abort();
}
#endif

template <typename Reject>
void reject_special_file(const char *path, Reject reject) {
  assert(!llama_dart_open_regular_file(path).file);
  std::string log;
  ggml_log_set(capture_log, &log);
  llama_log_set(capture_log, &log);
  reject(path);
  llama_dart_set_log_level(3);
  assert(log.empty());
}

#ifdef _WIN32
template <typename Probe>
void with_named_pipe(const fs::path &dir, Probe probe) {
  const auto name = L"\\\\.\\pipe\\" + dir.filename().wstring();
  const HANDLE pipe =
      CreateNamedPipeW(name.c_str(), PIPE_ACCESS_OUTBOUND,
                       PIPE_TYPE_BYTE | PIPE_NOWAIT, 1, 1024, 1024, 0, nullptr);
  assert(pipe != INVALID_HANDLE_VALUE);
  probe(fs::path(name).u8string().c_str());
  assert(CloseHandle(pipe));
}
#endif

template <typename Accept, typename Reject>
void check_special_files(const char *exe, const fs::path &dir,
                         const fs::path &regular, Accept accept,
                         Reject reject) {
  const auto reject_path = [&](const fs::path &path) {
    reject_special_file(path.u8string().c_str(), reject);
  };
  const auto accept_path = [&](const fs::path &path) {
    const auto name = path.u8string();
    assert(llama_dart_open_regular_file(name.c_str()).file);
    accept(name.c_str());
  };
  const auto directory = dir / "nonregular-directory";
  assert(fs::create_directory(directory));
  accept_path(regular);
  reject_path(directory);
#ifdef _WIN32
  (void)exe;
  reject_path("NUL");
  with_named_pipe(dir, reject_path);
  with_unreadable_file(dir / "exclusive-lock", reject_path);
  const auto unicode = dir / fs::u8path(u8"llamavecteur-été-猫.gguf");
  assert(fs::copy_file(regular, unicode));
  accept_path(unicode);
  const auto link = dir / "regular-link";
  if (CreateSymbolicLinkW(link.c_str(), regular.c_str(),
                          SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE)) {
    accept_path(link);
  } else {
    assert(GetLastError() == ERROR_PRIVILEGE_NOT_HELD);
  }
#else
  reject_path("/dev/null");
  if (fs::exists("/dev/zero")) {
    reject_path("/dev/zero");
  }
  const auto fifo = dir / "nonregular-fifo";
  assert(mkfifo(fifo.c_str(), 0600) == 0);
  const auto fifo_link = dir / "fifo-link";
  fs::create_symlink(fifo, fifo_link);
  check_fifo_probe(exe, fifo);
  check_fifo_probe(exe, fifo_link);
  const int reader = open(fifo.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  assert(reader >= 0);
  const int writer = open(fifo.c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC);
  assert(writer >= 0);
  reject_path(fifo);
  reject_path(fifo_link);
  assert(close(writer) == 0 && close(reader) == 0);
  const auto directory_link = dir / "directory-link";
  fs::create_symlink(directory, directory_link);
  reject_path(directory_link);
  const auto dangling_link = dir / "dangling-link";
  fs::create_symlink(dir / "absent", dangling_link);
  reject_path(dangling_link);
  const auto regular_link = dir / "regular-link";
  fs::create_symlink(regular, regular_link);
  accept_path(regular_link);
#endif
}

} // namespace gguf_file_test
