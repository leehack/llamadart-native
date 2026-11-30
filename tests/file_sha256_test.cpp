#ifdef NDEBUG
#error "Wrapper contract tests require active assertions in every configuration"
#endif

#include "llama_dart_file_sha256_test_hooks.h"
#include "llama_dart_wrapper.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using Digest = std::array<uint8_t, 32>;

static std::string hex(const Digest &bytes) {
  const char digits[] = "0123456789abcdef";
  std::string result;
  for (auto byte : bytes) {
    result += digits[byte >> 4];
    result += digits[byte & 15];
  }
  return result;
}

static void verify(const fs::path &path, const char *expected) {
  Digest digest;
  assert(llama_dart_file_sha256(path.u8string().c_str(), digest.data(), nullptr) ==
         LLAMA_DART_FILE_SHA256_OK);
  assert(hex(digest) == expected);
}

static void write_pattern(const fs::path &path, size_t size) {
  std::array<char, 8192> block;
  for (size_t i = 0; i < block.size(); ++i)
    block[i] = static_cast<char>(i % 251);
  std::ofstream file(path, std::ios::binary);
  while (size) {
    const size_t count = std::min(size, block.size());
    file.write(block.data(), count);
    size -= count;
  }
  file.close();
  assert(file);
}

#if defined(__APPLE__) || defined(__linux__)
enum class FaultAt { read, chunk_cancel, eof_cancel, close };

struct Fault {
  size_t remaining;
  FaultAt at;
  std::atomic<int8_t> cancel{0};
};

#if defined(__APPLE__)
using ReadCount = int;
using ReadResult = int;
#else
using ReadCount = size_t;
using ReadResult = ssize_t;
#endif

static ReadResult read_until_fault(void *data, char *buffer, ReadCount size) {
  auto &fault = *static_cast<Fault *>(data);
  if (fault.remaining == 0) {
    if (fault.at == FaultAt::read) {
      errno = EIO;
      return -1;
    }
    if (fault.at == FaultAt::eof_cancel)
      fault.cancel.store(1);
    return 0;
  }
  const size_t count = std::min(fault.remaining, static_cast<size_t>(size));
  std::memset(buffer, 'a', count);
  fault.remaining -= count;
  if (fault.remaining == 0 && fault.at == FaultAt::chunk_cancel)
    fault.cancel.store(1);
  return static_cast<ReadResult>(count);
}

static int close_cookie(void *data) {
  if (static_cast<Fault *>(data)->at == FaultAt::close) {
    errno = EIO;
    return -1;
  }
  return 0;
}

static void check_fault(int64_t reported_size, FaultAt at, llama_dart_file_sha256_status expected) {
  Fault fault{256 * 1024, at};
#if defined(__APPLE__)
  FILE *file = funopen(&fault, read_until_fault, nullptr, nullptr, close_cookie);
#else
  cookie_io_functions_t io{};
  io.read = read_until_fault;
  io.close = close_cookie;
  FILE *file = fopencookie(&fault, "r", io);
#endif
  assert(file);
  Digest digest;
  digest.fill(0xa5);
  const Digest original = digest;
  const auto status = llama_dart_test_sha256_and_close(
      file, reported_size, digest.data(), reinterpret_cast<const int8_t *>(&fault.cancel));
  assert(status == expected);
  assert(digest == original);
}
#endif

static void check_errors(const fs::path &path) {
  Digest digest;
  digest.fill(0xa5);
  const Digest original = digest;
  const auto name = path.u8string();
  assert(llama_dart_file_sha256(nullptr, digest.data(), nullptr) ==
         LLAMA_DART_FILE_SHA256_INVALID_ARGUMENT);
  assert(llama_dart_file_sha256("", digest.data(), nullptr) ==
         LLAMA_DART_FILE_SHA256_INVALID_ARGUMENT);
  assert(llama_dart_file_sha256(name.c_str(), nullptr, nullptr) ==
         LLAMA_DART_FILE_SHA256_INVALID_ARGUMENT);
  std::atomic<int8_t> flag{1};
  assert(llama_dart_file_sha256(name.c_str(), digest.data(),
                                reinterpret_cast<const int8_t *>(&flag)) ==
         LLAMA_DART_FILE_SHA256_CANCELLED);
  assert(llama_dart_file_sha256(name.c_str(), digest.data(), nullptr) ==
         LLAMA_DART_FILE_SHA256_OPEN_FAILED);
  assert(digest == original);
#ifdef _WIN32
  assert(llama_dart_file_sha256(path.parent_path().u8string().c_str(), digest.data(), nullptr) ==
         LLAMA_DART_FILE_SHA256_OPEN_FAILED);
#else
  const auto reject_non_regular = [&](const fs::path &input) {
    assert(llama_dart_file_sha256(input.c_str(), digest.data(), nullptr) ==
           LLAMA_DART_FILE_SHA256_READ_ERROR);
    assert(digest == original);
  };
  reject_non_regular(path.parent_path());
  reject_non_regular("/dev/null");
  const auto fifo = path.parent_path() / "fifo";
  assert(mkfifo(fifo.c_str(), 0600) == 0);
  reject_non_regular(fifo);
  const int reader = open(fifo.c_str(), O_RDONLY | O_NONBLOCK);
  assert(reader >= 0);
  const int writer = open(fifo.c_str(), O_WRONLY | O_NONBLOCK);
  assert(writer >= 0);
  assert(write(writer, "x", 1) == 1);
  reject_non_regular(fifo);
  assert(close(writer) == 0);
  assert(close(reader) == 0);
  fs::remove(fifo);

  const auto check_size = [&](int64_t size, llama_dart_file_sha256_status expected) {
    FILE *file = std::tmpfile();
    assert(file);
    assert(std::fputs("abc", file) >= 0);
    std::rewind(file);
    assert(llama_dart_test_sha256_and_close(file, size, digest.data(), nullptr) == expected);
    assert(digest == original);
  };
  check_size(4, LLAMA_DART_FILE_SHA256_SHORT_READ);
  check_size(2, LLAMA_DART_FILE_SHA256_FILE_GREW);
#endif
  assert(digest == original);
#if defined(__APPLE__) || defined(__linux__)
  constexpr int64_t chunk = 256 * 1024;
  check_fault(chunk, FaultAt::read, LLAMA_DART_FILE_SHA256_READ_ERROR);
  check_fault(chunk + 17, FaultAt::read, LLAMA_DART_FILE_SHA256_READ_ERROR);
  check_fault(2 * chunk, FaultAt::chunk_cancel, LLAMA_DART_FILE_SHA256_CANCELLED);
  check_fault(chunk, FaultAt::eof_cancel, LLAMA_DART_FILE_SHA256_CANCELLED);
  check_fault(chunk, FaultAt::close, LLAMA_DART_FILE_SHA256_READ_ERROR);
#endif
}

static void contract(const fs::path &path) {
  assert(llama_dart_file_sha256_api_version() == 1);
  check_errors(path);
  std::ofstream(path, std::ios::binary).close();
  verify(path, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  std::ofstream(path, std::ios::binary) << "abc";
  verify(path, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  std::ofstream(path, std::ios::binary) << std::string(1000000, 'a');
  verify(path, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
  const struct {
    size_t size;
    const char *digest;
  } cases[] = {
      {55, "463eb28e72f82e0a96c0a4cc53690c571281131f672aa229e0d45ae59b598b59"},
      {56, "da2ae4d6b36748f2a318f23e7ab1dfdf45acdc9d049bd80e59de82a60895f562"},
      {64, "fdeab9acf3710362bd2658cdc9a29e8f9c757fcf9811603a8c447cd1d9151108"},
      {262143, "196dccc11397ed99dd89ef516d2d483ef6a972d0a7e6e68568c33c79e965264d"},
      {262144, "3ff95170f300cd932540858091f015f83bc14a1fb755b28e45b22e1659191a52"},
      {262145, "bf01c537a991ad17343aca67cbd5c1c727caa8cfce4d50fd579806ae49b72b94"},
      {524295, "ec986e5be8467d8ecdfb24ff8883cef45fbc8b355c2e00f8511a054715f9268a"},
  };
  for (const auto &item : cases) {
    write_pattern(path, item.size);
    verify(path, item.digest);
  }
  std::ofstream(path, std::ios::binary).seekp(32 * 1024 * 1024).put('z');
  const char *expected = "20b63966fbf19b73cbf9f9d2103adafa06b8b22063dd8bef9edd3ab95219905a";
  std::thread worker(verify, path, expected);
  verify(path, expected);
  worker.join();
}

int main(int argc, char **argv) {
  using clock = std::chrono::steady_clock;
  const auto dir = fs::temp_directory_path() /
                   ("llamadart-sha256-" + std::to_string(clock::now().time_since_epoch().count()));
  assert(fs::create_directory(dir));
  const auto path = dir / fs::u8path(u8"mod\u00e8le.bin");
  if (argc == 2 && std::strcmp(argv[1], "--benchmark") == 0) {
    constexpr size_t size = 1ULL << 30;
    write_pattern(path, size);
    for (int i = 0; i < 3; ++i) {
      const auto start = clock::now();
      verify(path, "acf95004a24ae06e1d9f80ae37e1cbe3491a20ba839c5926ff7937f81ccd1083");
      const double seconds = std::chrono::duration<double>(clock::now() - start).count();
      std::printf("%.4f s, %.2f MB/s\n", seconds, size / seconds / 1e6);
    }
  } else {
    contract(path);
  }
  fs::remove(path);
  fs::remove(dir);
}
