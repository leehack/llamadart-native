#pragma once

#include "gguf.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <string>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using llama_dart_file_ptr = std::unique_ptr<FILE, decltype(&std::fclose)>;

struct llama_dart_regular_file {
  llama_dart_file_ptr file{nullptr, std::fclose};
  int64_t size = -1;
};

struct llama_dart_gguf_file {
  llama_dart_file_ptr file{nullptr, std::fclose};
  int64_t size = -1;
  std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf{nullptr, gguf_free};
};

static inline bool llama_dart_seek_file(FILE *file, uint64_t offset) {
#ifdef _WIN32
  using file_offset = int64_t;
#else
  using file_offset = off_t;
#endif
  if (offset > static_cast<uint64_t>(std::numeric_limits<file_offset>::max())) {
    return false;
  }
#ifdef _WIN32
  return _fseeki64(file, static_cast<file_offset>(offset), SEEK_SET) == 0;
#else
  return fseeko(file, static_cast<file_offset>(offset), SEEK_SET) == 0;
#endif
}

static inline llama_dart_regular_file
llama_dart_open_regular_file(const char *path) {
  if (path == nullptr || path[0] == '\0') {
    return {};
  }

#ifdef _WIN32
  const int chars =
      MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, nullptr, 0);
  if (chars <= 0) {
    return {};
  }
  std::wstring wide_path(static_cast<size_t>(chars), L'\0');
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1,
                          wide_path.data(), chars) != chars) {
    return {};
  }
  HANDLE handle =
      CreateFileW(wide_path.c_str(), GENERIC_READ,
                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE) {
    return {};
  }
  BY_HANDLE_FILE_INFORMATION info{};
  LARGE_INTEGER length{};
  if (GetFileType(handle) != FILE_TYPE_DISK ||
      !GetFileInformationByHandle(handle, &info) ||
      (info.dwFileAttributes &
       (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_DEVICE)) != 0 ||
      !GetFileSizeEx(handle, &length) || length.QuadPart < 0) {
    CloseHandle(handle);
    return {};
  }
  const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(handle),
                                 _O_RDONLY | _O_BINARY);
  if (fd < 0) {
    CloseHandle(handle);
    return {};
  }
  llama_dart_file_ptr file(_fdopen(fd, "rb"), std::fclose);
  if (!file) {
    _close(fd);
    return {};
  }
  if (_fseeki64(file.get(), 0, SEEK_END) != 0) {
    return {};
  }
  const int64_t end = _ftelli64(file.get());
#else
  // Check the open descriptor so a path replaced with a FIFO cannot block us.
  int fd;
  do {
    fd = ::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  } while (fd < 0 && errno == EINTR);
  if (fd < 0) {
    return {};
  }
  struct stat st{};
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
    close(fd);
    return {};
  }
  const int flags = fcntl(fd, F_GETFL);
  if (flags < 0 || ((flags & O_NONBLOCK) != 0 &&
                    fcntl(fd, F_SETFL, flags & ~O_NONBLOCK) < 0)) {
    close(fd);
    return {};
  }
  llama_dart_file_ptr file(fdopen(fd, "rb"), std::fclose);
  if (!file) {
    close(fd);
    return {};
  }
  if (fseeko(file.get(), 0, SEEK_END) != 0) {
    return {};
  }
  const off_t end = ftello(file.get());
#endif

  if (end < 0 || !llama_dart_seek_file(file.get(), 0)) {
    return {};
  }
  return {std::move(file), static_cast<int64_t>(end)};
}

static inline llama_dart_gguf_file
llama_dart_open_gguf_metadata(const char *path) {
  auto regular = llama_dart_open_regular_file(path);
  if (!regular.file) {
    return {};
  }
  std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
      gguf_init_from_file_ptr(regular.file.get(), {true, nullptr}), gguf_free);
  if (!gguf) {
    return {};
  }
  return {std::move(regular.file), regular.size, std::move(gguf)};
}
