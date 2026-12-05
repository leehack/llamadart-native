#ifdef NDEBUG
#error "Wrapper contract tests require active assertions in every configuration"
#endif

#include "llama_dart_vocab_internal.h"

#include <array>
#include <cassert>
#include <set>
#include <vector>

namespace {

constexpr llama_token kGuard = -7;
constexpr int32_t kUntouched = -11;

struct scan {
  int32_t result;
  int32_t vocab_size;
  std::vector<llama_token> tokens;
};

// Scans a vocabulary of n_vocab tokens whose EOG tokens are eog into a
// buffer of capacity tokens followed by two guards.
scan run(int32_t n_vocab, const std::set<llama_token> &eog, int32_t capacity,
         bool with_buffer = true, bool with_vocab_size = true) {
  scan out{0, kUntouched,
           std::vector<llama_token>(capacity > 0 ? capacity + 2 : 2, kGuard)};
  out.result = llama_dart_collect_eog_tokens(
      n_vocab, [&](llama_token token) { return eog.count(token) != 0; },
      with_vocab_size ? &out.vocab_size : nullptr,
      with_buffer ? out.tokens.data() : nullptr, capacity);
  return out;
}

void test_counts_and_order() {
  const std::set<llama_token> eog = {2, 7, 9};
  scan none = run(16, {}, 4);
  assert(none.result == 0 && none.vocab_size == 16);
  assert(none.tokens == std::vector<llama_token>(6, kGuard));

  scan all = run(16, eog, 4);
  assert(all.result == 3 && all.vocab_size == 16);
  assert((all.tokens ==
          std::vector<llama_token>{2, 7, 9, kGuard, kGuard, kGuard}));

  scan exact = run(16, eog, 3);
  assert(exact.result == 3);
  assert((exact.tokens == std::vector<llama_token>{2, 7, 9, kGuard, kGuard}));

  // A short buffer gets the first ids and the full count, nothing past it.
  scan short_buffer = run(16, eog, 2);
  assert(short_buffer.result == 3);
  assert((short_buffer.tokens ==
          std::vector<llama_token>{2, 7, kGuard, kGuard}));

  scan query = run(16, eog, 0, false);
  assert(query.result == 3 && query.vocab_size == 16);

  scan no_size = run(16, eog, 3, true, false);
  assert(no_size.result == 3 && no_size.vocab_size == kUntouched);

  scan last = run(16, {15}, 1);
  assert(last.result == 1);
  assert((last.tokens == std::vector<llama_token>{15, kGuard, kGuard}));

  scan empty = run(0, eog, 3);
  assert(empty.result == 0 && empty.vocab_size == 0);
  assert(empty.tokens == std::vector<llama_token>(5, kGuard));
}

// Invalid arguments write nothing and never scan.
void test_invalid_arguments() {
  int calls = 0;
  const auto counting = [&](llama_token) {
    ++calls;
    return true;
  };
  std::array<llama_token, 2> buffer = {kGuard, kGuard};
  int32_t vocab_size = kUntouched;
  assert(llama_dart_collect_eog_tokens(4, counting, &vocab_size, buffer.data(),
                                       -1) == -1);
  assert(llama_dart_collect_eog_tokens(4, counting, &vocab_size, nullptr, 1) ==
         -1);
  assert(llama_dart_collect_eog_tokens(-1, counting, &vocab_size,
                                       buffer.data(), 2) == -1);
  assert(calls == 0 && vocab_size == kUntouched);
  assert(buffer[0] == kGuard && buffer[1] == kGuard);
}

} // namespace

int main() {
  test_counts_and_order();
  test_invalid_arguments();
  return 0;
}
