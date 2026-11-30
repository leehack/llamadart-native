#include "llama_dart_wrapper.h"
#include "llama_dart_cancel_eval_internal.h"
#include "llama_dart_file_sha256_test_hooks.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sys/stat.h>

#if defined(_WIN32)
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#if defined(__aarch64__) && defined(__AARCH64EL__) && (defined(__linux__) || defined(__APPLE__))
#include <arm_neon.h>
#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#define LLAMADART_ARM_SHA2 1
#endif

namespace {
// Keep the upstream public-domain implementation private to the wrapper.
// Its constants, state and padding are shared by both compression paths.
#include "sha256/sha256.c"

constexpr size_t chunk_size = 256 * 1024;

#if defined(LLAMADART_ARM_SHA2)
bool has_arm_sha2() {
#if defined(__linux__)
  return (getauxval(AT_HWCAP) & HWCAP_SHA2) != 0;
#else
  return true; // SHA-256 instructions are baseline on Apple arm64.
#endif
}

__attribute__((target("+crypto"), noinline)) void hash_blocks(sha256_t &ctx, const uint8_t *bytes,
                                                              size_t size) {
  uint32x4_t abcd = vld1q_u32(ctx.state);
  uint32x4_t efgh = vld1q_u32(ctx.state + 4);
  for (size_t offset = 0; offset < size; offset += 64) {
    const auto initial_abcd = abcd;
    const auto initial_efgh = efgh;
    uint32x4_t words[4];
    for (unsigned i = 0; i < 4; ++i) {
      words[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(bytes + offset + 16 * i)));
    }
    // Constant indices keep the four message vectors in registers.
#if defined(__clang__)
#pragma clang loop unroll(full)
#else
#pragma GCC unroll 16
#endif
    for (unsigned group = 0; group < 16; ++group) {
      const unsigned i = group % 4;
      const auto rounds = vaddq_u32(words[i], vld1q_u32(K + 4 * group));
      if (group < 12) {
        words[i] = vsha256su1q_u32(vsha256su0q_u32(words[i], words[(i + 1) % 4]),
                                   words[(i + 2) % 4], words[(i + 3) % 4]);
      }
      const auto old_abcd = abcd;
      abcd = vsha256hq_u32(abcd, efgh, rounds);
      efgh = vsha256h2q_u32(efgh, old_abcd, rounds);
    }
    abcd = vaddq_u32(abcd, initial_abcd);
    efgh = vaddq_u32(efgh, initial_efgh);
  }
  vst1q_u32(ctx.state, abcd);
  vst1q_u32(ctx.state + 4, efgh);
  ctx.count += size;
}
#endif

llama_dart_file_sha256_status hash_stream(FILE *file, uint64_t remaining, uint8_t digest[32],
                                          const int8_t *cancel_flag) {
  std::unique_ptr<uint8_t, decltype(&std::free)> buffer(
      static_cast<uint8_t *>(std::malloc(chunk_size)), std::free);
  if (!buffer)
    return LLAMA_DART_FILE_SHA256_OUT_OF_MEMORY;

  sha256_t ctx;
  sha256_init(&ctx);
#if defined(LLAMADART_ARM_SHA2)
  const bool accelerated = has_arm_sha2();
#endif
  while (remaining > 0) {
    if (llama_dart_cancel_flag_set(cancel_flag))
      return LLAMA_DART_FILE_SHA256_CANCELLED;
    const size_t wanted = static_cast<size_t>(std::min<uint64_t>(remaining, chunk_size));
    const size_t n = std::fread(buffer.get(), 1, wanted, file);
    if (std::ferror(file))
      return LLAMA_DART_FILE_SHA256_READ_ERROR;
    if (n != wanted)
      return LLAMA_DART_FILE_SHA256_SHORT_READ;
    size_t blocks = 0;
#if defined(LLAMADART_ARM_SHA2)
    if (accelerated) {
      blocks = n - n % 64;
      hash_blocks(ctx, buffer.get(), blocks);
    }
#endif
    sha256_update(&ctx, buffer.get() + blocks, n - blocks);
    remaining -= n;
  }
  if (std::fgetc(file) != EOF)
    return LLAMA_DART_FILE_SHA256_FILE_GREW;
  if (std::ferror(file))
    return LLAMA_DART_FILE_SHA256_READ_ERROR;
  if (llama_dart_cancel_flag_set(cancel_flag))
    return LLAMA_DART_FILE_SHA256_CANCELLED;
  sha256_final(&ctx, digest);
  return LLAMA_DART_FILE_SHA256_OK;
}

FILE *open_file(const char *path) {
#ifdef _WIN32
  return ggml_fopen(path, "rb");
#else
  // Inspect the opened object without blocking on a FIFO with no writer.
  const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0)
    return nullptr;
  FILE *file = fdopen(fd, "rb");
  if (!file)
    close(fd);
  return file;
#endif
}

int64_t file_size(FILE *file) {
#ifdef _WIN32
  struct _stat64 info;
  if (_fstat64(_fileno(file), &info) != 0 || (info.st_mode & _S_IFMT) != _S_IFREG)
    return -1;
#else
  struct stat info;
  if (fstat(fileno(file), &info) != 0 || !S_ISREG(info.st_mode))
    return -1;
#endif
  return info.st_size;
}

llama_dart_file_sha256_status hash_and_close(FILE *file, int64_t size, uint8_t out_digest[32],
                                             const int8_t *cancel_flag) {
  uint8_t digest[32];
  auto status = size < 0 ? LLAMA_DART_FILE_SHA256_READ_ERROR
                         : hash_stream(file, static_cast<uint64_t>(size), digest, cancel_flag);
  if (std::fclose(file) != 0 && status == LLAMA_DART_FILE_SHA256_OK) {
    return LLAMA_DART_FILE_SHA256_READ_ERROR;
  }
  if (status == LLAMA_DART_FILE_SHA256_OK)
    std::memcpy(out_digest, digest, sizeof(digest));
  return status;
}
} // namespace

uint32_t llama_dart_file_sha256_api_version(void) { return 1; }

llama_dart_file_sha256_status llama_dart_file_sha256(const char *path, uint8_t out_digest[32],
                                                     const int8_t *cancel_flag) {
  if (!path || !*path || !out_digest)
    return LLAMA_DART_FILE_SHA256_INVALID_ARGUMENT;
  if (llama_dart_cancel_flag_set(cancel_flag))
    return LLAMA_DART_FILE_SHA256_CANCELLED;
  FILE *file = open_file(path);
  if (!file)
    return LLAMA_DART_FILE_SHA256_OPEN_FAILED;
  return hash_and_close(file, file_size(file), out_digest, cancel_flag);
}

#if defined(LLAMADART_TESTING) && !defined(_WIN32)
llama_dart_file_sha256_status llama_dart_test_sha256_and_close(FILE *file, int64_t size,
                                                               uint8_t digest[32],
                                                               const int8_t *cancel_flag) {
  return hash_and_close(file, size, digest, cancel_flag);
}
#endif
