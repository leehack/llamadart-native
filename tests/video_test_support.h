#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <set>
#include <string_view>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <unistd.h>
#endif

namespace video_test {

using namespace std::chrono_literals;
using clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

#define VIDEO_CHECK(condition)                                                 \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);     \
      std::exit(1);                                                            \
    }                                                                          \
  } while (false)

inline void env(const char *key, const std::string &value) {
#ifdef _WIN32
  VIDEO_CHECK(_putenv_s(key, value.c_str()) == 0);
#else
  VIDEO_CHECK(setenv(key, value.c_str(), 1) == 0);
#endif
}

inline bool alive(uint64_t id) {
#ifdef _WIN32
  const HANDLE child = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(id));
  if (!child)
    return false;
  const bool running = WaitForSingleObject(child, 0) == WAIT_TIMEOUT;
  CloseHandle(child);
  return running;
#else
  return kill(static_cast<pid_t>(id), 0) == 0 || errno != ESRCH;
#endif
}

inline uint64_t wait_pidfile(const fs::path &file) {
  const auto deadline = clock::now() + 5s;
  do {
    uint64_t pid = 0;
    if (std::ifstream(file) >> pid && pid > 0)
      return pid;
    std::this_thread::sleep_for(5ms);
  } while (clock::now() < deadline);
  VIDEO_CHECK(false);
  return 0;
}

inline void timing(const char *label, clock::time_point start,
                   int bound_ms = 1000) {
  const double ms =
      std::chrono::duration<double, std::milli>(clock::now() - start).count();
  std::printf("%s %.2f ms\n", label, ms);
  VIDEO_CHECK(ms < bound_ms);
}

inline std::vector<unsigned char> y4m(int w = 16, int h = 16, int frames = 12) {
  std::string out = "YUV4MPEG2 W" + std::to_string(w) + " H" +
                    std::to_string(h) + " F4:1 Ip A1:1 C420jpeg\n";
  for (int i = 0; i < frames; ++i) {
    out += "FRAME\n";
    out.append(size_t(w) * h, static_cast<char>(16 + i * 16));
    out.append(size_t(w) * h / 2, static_cast<char>(128));
  }
  return {out.begin(), out.end()};
}

inline void write(const fs::path &file,
                  const std::vector<unsigned char> &data) {
  std::ofstream stream(file, std::ios::binary);
  VIDEO_CHECK(
      stream.write(reinterpret_cast<const char *>(data.data()), data.size()));
}

#ifdef _WIN32
inline std::set<fs::path> cache_entries(std::vector<fs::path> roots) {
  std::set<fs::path> result;
  const auto host = fs::current_path();
  roots.insert(roots.end(),
               {host, host.root_path() / "tmp", fs::path(L"C:/tmp")});
  for (const auto &path : roots) {
    WIN32_FIND_DATAW entry{};
    const HANDLE search = FindFirstFileW((path / L"*").c_str(), &entry);
    if (search == INVALID_HANDLE_VALUE) {
      const DWORD error = GetLastError();
      VIDEO_CHECK(error == ERROR_FILE_NOT_FOUND ||
                  error == ERROR_PATH_NOT_FOUND);
      continue;
    }
    do {
      const std::wstring_view name(entry.cFileName);
      if (name.rfind(L"ffcache", 0) == 0 ||
          name.rfind(L"llamadart-video-", 0) == 0) {
        result.insert(path / entry.cFileName);
      }
    } while (FindNextFileW(search, &entry));
    const DWORD error = GetLastError();
    FindClose(search);
    VIDEO_CHECK(error == ERROR_NO_MORE_FILES);
  }
  return result;
}

#endif

inline std::vector<std::string> lines(const fs::path &file) {
  std::ifstream stream(file);
  std::vector<std::string> result;
  for (std::string line; std::getline(stream, line);)
    result.push_back(line);
  return result;
}

} // namespace video_test
