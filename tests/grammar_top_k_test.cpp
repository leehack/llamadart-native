#ifdef NDEBUG
#error "Wrapper contract tests require active assertions in every configuration"
#endif

#include "llama_dart_grammar_top_k_test_hooks.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

using sampler_ptr =
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
using candidates = std::array<llama_token_data, 8>;
using shortlist = std::vector<std::pair<llama_token, float>>;

constexpr float masked = -std::numeric_limits<float>::infinity();

struct trace {
  std::vector<size_t> apply_sizes;
  std::vector<llama_token> accepted;
  std::vector<shortlist> shortlists;
  trace *clone_record = nullptr;
  int resets = 0;
  int clones = 0;
  int frees = 0;
};

struct grammar_state {
  trace &record;
  sampler_ptr child;
  llama_token denied;
};

llama_sampler *recording_grammar(trace &record, llama_token denied,
                                 llama_sampler *child = nullptr) {
  static llama_sampler_i iface = [] {
    llama_sampler_i callbacks{};
    callbacks.name = [](const llama_sampler *) { return "recording-grammar"; };
    callbacks.apply = [](llama_sampler *sampler,
                         llama_token_data_array *array) {
      auto &state = *static_cast<grammar_state *>(sampler->ctx);
      state.record.apply_sizes.push_back(array->size);
      if (state.child) {
        llama_sampler_apply(state.child.get(), array);
      } else {
        for (size_t i = 0; i < array->size; ++i) {
          if (array->data[i].id == state.denied) {
            array->data[i].logit = masked;
          }
        }
      }
    };
    callbacks.accept = [](llama_sampler *sampler, llama_token token) {
      auto &state = *static_cast<grammar_state *>(sampler->ctx);
      state.record.accepted.push_back(token);
      llama_sampler_accept(state.child.get(), token);
    };
    callbacks.reset = [](llama_sampler *sampler) {
      auto &state = *static_cast<grammar_state *>(sampler->ctx);
      ++state.record.resets;
      llama_sampler_reset(state.child.get());
    };
    callbacks.clone = [](const llama_sampler *sampler) {
      const auto &state = *static_cast<const grammar_state *>(sampler->ctx);
      ++state.record.clones;
      trace &record = state.record.clone_record == nullptr
                          ? state.record
                          : *state.record.clone_record;
      return recording_grammar(record, state.denied,
                               llama_sampler_clone(state.child.get()));
    };
    callbacks.free = [](llama_sampler *sampler) {
      auto *state = static_cast<grammar_state *>(sampler->ctx);
      ++state->record.frees;
      delete state;
    };
    return callbacks;
  }();
  return llama_sampler_init(
      &iface, new grammar_state{record, {child, llama_sampler_free}, denied});
}

llama_sampler *recording_shortlist(trace &record) {
  static llama_sampler_i iface = [] {
    llama_sampler_i callbacks{};
    callbacks.name = [](const llama_sampler *) {
      return "recording-shortlist";
    };
    callbacks.apply = [](llama_sampler *sampler,
                         llama_token_data_array *array) {
      auto &captured =
          static_cast<trace *>(sampler->ctx)->shortlists.emplace_back();
      for (size_t i = 0; i < array->size; ++i) {
        captured.emplace_back(array->data[i].id, array->data[i].logit);
      }
    };
    return callbacks;
  }();
  return llama_sampler_init(&iface, &record);
}

sampler_ptr chain(llama_sampler *grammar, trace &record, int32_t k,
                  uint32_t seed, float temperature = 0.8f) {
  sampler_ptr result(
      llama_sampler_chain_init(llama_sampler_chain_default_params()),
      llama_sampler_free);
  llama_sampler_chain_add(result.get(), grammar);
  llama_sampler_chain_add(result.get(), llama_sampler_init_top_k(k));
  llama_sampler_chain_add(result.get(), recording_shortlist(record));
  if (k != 1) {
    llama_sampler_chain_add(result.get(), llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(result.get(), llama_sampler_init_temp(temperature));
  }
  auto *selector = k == 1 || temperature <= 0.0f
                       ? llama_sampler_init_greedy()
                       : llama_sampler_init_dist(seed);
  llama_sampler_chain_add(result.get(), selector);
  return result;
}

llama_sampler *wrap_grammar(llama_sampler *grammar, int32_t k) {
  sampler_ptr owned_grammar(grammar, llama_sampler_free);
  llama_sampler *optimized =
      llama_dart_sampler_init_grammar_top_k(owned_grammar.get(), k);
  assert(optimized != nullptr);
  owned_grammar.release();
  return optimized;
}

struct sample_result {
  llama_token token;
  std::string error;
};

template <size_t N>
sample_result sample(llama_sampler *chain,
                     std::array<llama_token_data, N> input,
                     bool sorted = false) {
  llama_token_data_array array{input.data(), input.size(), -1, sorted};
  const llama_token token = llama_dart_test_sample_candidates(chain, &array);
  const char *error = llama_dart_last_error();
  return {token, error == nullptr ? "" : error};
}

candidates ranked(const std::array<float, 8> &logits) {
  candidates input{};
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = {static_cast<llama_token>(i), logits[i], 0.0f};
  }
  return input;
}

struct comparison {
  trace fast;
  trace full;
  sampler_ptr optimized;
  sampler_ptr oracle;

  comparison(int32_t k, llama_token denied = LLAMA_TOKEN_NULL,
             uint32_t seed = 42, llama_sampler *real_fast = nullptr,
             llama_sampler *real_full = nullptr)
      : optimized(
            chain(wrap_grammar(recording_grammar(fast, denied, real_fast), k),
                  fast, k, seed)),
        oracle(
            chain(recording_grammar(full, denied, real_full), full, k, seed)) {}

  llama_token check(const candidates &input, std::vector<size_t> fast_sizes,
                    bool sorted = false) {
    const size_t accepted = full.accepted.size();
    fast.apply_sizes.clear();
    full.apply_sizes.clear();
    fast.shortlists.clear();
    full.shortlists.clear();
    const auto actual = sample(optimized.get(), input, sorted);
    const auto expected = sample(oracle.get(), input, sorted);
    assert(fast.apply_sizes == fast_sizes);
    assert((full.apply_sizes == std::vector<size_t>{input.size()}));
    assert(fast.shortlists.size() == 1);
    assert(fast.shortlists == full.shortlists);
    assert(actual.token == expected.token);
    assert(actual.error == expected.error);
    if (expected.token == LLAMA_TOKEN_NULL) {
      assert(expected.error.find("non-finite logit") != std::string::npos);
      assert(full.accepted.size() == accepted);
    } else {
      assert(expected.error.empty());
      assert(full.accepted.size() == accepted + 1);
      assert(full.accepted.back() == expected.token);
    }
    assert(fast.accepted == full.accepted);
    return actual.token;
  }
};

void test_greedy() {
  const auto input = ranked({1, 4, 3, 2, 0, -1, -2, masked});
  comparison allowed(1);
  assert(allowed.check(input, {1}) == 1);
  assert(allowed.check(input, {1}) == 1);

  comparison rejected(1, 1);
  assert(rejected.check(input, {1, 8}) == 2);
  assert((rejected.fast.accepted == std::vector<llama_token>{2}));
}

void test_greedy_with_longer_top_k() {
  constexpr int32_t chain_k = 64;
  constexpr llama_token denied = 1;
  trace fast;
  trace full;
  auto optimized = chain(wrap_grammar(recording_grammar(fast, denied), 1), fast,
                         chain_k, 42, 0.0f);
  auto oracle = chain(recording_grammar(full, denied), full, chain_k, 42, 0.0f);

  std::array<llama_token_data, chain_k + 1> input{};
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = {static_cast<llama_token>(i), -static_cast<float>(i), 0.0f};
  }
  const auto check = [&](const std::vector<size_t> &probe_sizes) {
    fast.apply_sizes.clear();
    full.apply_sizes.clear();
    const auto actual = sample(optimized.get(), input);
    const auto expected = sample(oracle.get(), input);
    assert(fast.apply_sizes == probe_sizes);
    assert((full.apply_sizes == std::vector<size_t>{input.size()}));
    assert(fast.shortlists.back().size() == chain_k);
    assert(full.shortlists.back().size() == chain_k);
    assert(actual.error.empty() && expected.error.empty());
    assert(actual.token == expected.token);
    assert(fast.accepted == full.accepted);
    return actual.token;
  };

  input[3].logit = 4.0f;
  input[denied].logit = 3.0f;
  assert(check({1}) == 3);
  assert(fast.shortlists.back()[1].first == denied);
  assert(full.shortlists.back()[1].first != denied);

  std::swap(input[3].logit, input[denied].logit);
  assert(check({1, input.size()}) == 3);

  input[denied].logit = 2.0f;
  input[5].logit = input[3].logit;
  const auto tied = check({input.size()});
  assert(tied == 3 || tied == 5);
  assert(tied == full.shortlists.back().front().first);
  assert((fast.accepted == std::vector<llama_token>{3, 3, tied}));
}

void test_stochastic() {
  const auto weights = ranked(
      {std::log(2.0f), std::log(3.0f), std::log(4.0f), -1, -2, -3, -4, masked});
  auto reversed = weights;
  std::swap(reversed[1].logit, reversed[2].logit);
  for (const uint32_t seed : {1u, 42u, 9001u}) {
    comparison allowed(2, LLAMA_TOKEN_NULL, seed);
    comparison rejected(2, 1, seed);
    for (int step = 0; step < 64; ++step) {
      const auto &input = step % 3 == 0 ? reversed : weights;
      const llama_token fast = allowed.check(input, {2});
      const llama_token fallback = rejected.check(input, {2, 8});
      assert(fast == 1 || fast == 2);
      assert(fallback == 0 || fallback == 2);
      const auto &top = rejected.fast.shortlists.front();
      assert(top[0].first == 2 && top[0].second == input[2].logit);
      assert(top[1].first == 0 && top[1].second == input[0].logit);
    }
    assert(std::count(allowed.fast.accepted.begin(),
                      allowed.fast.accepted.end(), 1) > 0);
    assert(std::count(allowed.fast.accepted.begin(),
                      allowed.fast.accepted.end(), 2) > 0);
  }
}

void test_fallbacks() {
  comparison greedy(1, 1);
  assert(greedy.check(ranked({4, 4, 3, 2, 1, 0, -1, -2}), {8}) == 0);
  comparison stochastic(2);
  stochastic.check(ranked({4, 4, 3, 2, 1, 0, -1, -2}), {8});
  stochastic.check(ranked({4, 3, 3, 2, 1, 0, -1, -2}), {8});
  stochastic.check(ranked({4, 3, 2, 2, 1, 0, -1, -2}), {2});
  // A sorted input skips upstream's sort, even if a preceding filter made
  // the sorted flag stale. A shortlist must preserve that prefix as well.
  stochastic.check(ranked({4, 3, 2, 1, 0, -1, -2, masked}), {2}, true);
  comparison stale(2, 1);
  stale.check(ranked({4, 1, 3, 2, 0, -1, -2, masked}), {8}, true);
  comparison suppressed(1);
  assert(suppressed.check(ranked({masked, masked, masked, masked, masked,
                                  masked, masked, masked}),
                          {8}) == LLAMA_TOKEN_NULL);
  assert(suppressed.check(ranked({-masked, 4, 3, 2, 1, 0, -1, -2}), {8},
                          true) == LLAMA_TOKEN_NULL);
  assert(suppressed.check(ranked({4, 3, 2, 1, 0, -1, -2,
                                  std::numeric_limits<float>::quiet_NaN()}),
                          {8}, true) == 0);
}

void test_ownership() {
  trace record;
  sampler_ptr grammar(recording_grammar(record, LLAMA_TOKEN_NULL),
                      llama_sampler_free);
  assert(llama_dart_sampler_init_grammar_top_k(nullptr, 1) == nullptr);
  assert(llama_dart_last_error() != nullptr);
  for (int32_t k : {0, 65}) {
    assert(llama_dart_sampler_init_grammar_top_k(grammar.get(), k) == nullptr);
    assert(llama_dart_last_error() != nullptr);
    assert(record.frees == 0);
  }
  llama_dart_test_set_grammar_top_k_init_hook([] { throw std::bad_alloc(); });
  assert(llama_dart_sampler_init_grammar_top_k(grammar.get(), 64) == nullptr);
  assert(llama_dart_last_error() != nullptr);
  assert(record.frees == 0);
  llama_dart_test_set_grammar_top_k_init_hook(nullptr);
  sampler_ptr optimized(
      llama_dart_sampler_init_grammar_top_k(grammar.get(), 64),
      llama_sampler_free);
  assert(optimized != nullptr && llama_dart_last_error() == nullptr);
  grammar.release();
  sampler_ptr clone(llama_sampler_clone(optimized.get()), llama_sampler_free);
  assert(clone != nullptr && record.clones == 1);
  std::array<llama_token_data, 65> wide{};
  for (size_t i = 0; i < wide.size(); ++i) {
    wide[i] = {static_cast<llama_token>(i), static_cast<float>(i), 0.0f};
  }
  llama_token_data_array array{wide.data(), wide.size(), -1, false};
  llama_sampler_apply(clone.get(), &array);
  assert((record.apply_sizes == std::vector<size_t>{64}));
  assert(array.data == wide.data() && array.size == wide.size() &&
         !array.sorted && array.selected == -1);
  assert(llama_dart_sampler_accept(clone.get(), 3));
  assert((record.accepted == std::vector<llama_token>{3}));
  llama_sampler_reset(clone.get());
  assert(record.resets == 1);
  optimized.reset();
  assert(record.frees == 1);
  clone.reset();
  assert(record.frees == 2);
}

llama_token token_for(const llama_vocab *vocab, const std::string &piece) {
  for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
    char buffer[32];
    const int length =
        llama_token_to_piece(vocab, id, buffer, sizeof(buffer), 0, false);
    if (length > 0 &&
        std::string(buffer, static_cast<size_t>(length)) == piece) {
      return id;
    }
  }
  assert(false && "missing grammar fixture token");
  return LLAMA_TOKEN_NULL;
}

candidates grammar_candidates(llama_token next, llama_token eog,
                              bool try_eog_first = false) {
  auto input = ranked({7, 8, 6, 5, 4, 3, 2, 1});
  input[0].id = eog;
  input[1].id = next;
  for (size_t i = 2; i < input.size(); ++i) {
    input[i].id = static_cast<llama_token>(i + 8);
  }
  if (try_eog_first) {
    std::swap(input[0].logit, input[1].logit);
  }
  return input;
}

void test_real_grammar(const char *path) {
  auto params = llama_model_default_params();
  params.vocab_only = true;
  llama_model *model = llama_dart_model_load_from_file(path, params);
  assert(model != nullptr);
  const llama_vocab *vocab = llama_model_get_vocab(model);
  const llama_token eog = llama_vocab_eos(vocab);
  assert(llama_vocab_is_eog(vocab, eog));
  const char *grammar =
      R"gbnf(root ::= "{" "\"" "a" "\"" ":" "\"" "\\" "u" "2" "0" "a" "c" "\u20ac" "\"" "}")gbnf";
  const auto create_grammar = [&] {
    llama_sampler *result = llama_sampler_init_grammar(vocab, grammar, "root");
    assert(result != nullptr);
    return result;
  };
  {
    comparison paths(1, LLAMA_TOKEN_NULL, 42, create_grammar(),
                     create_grammar());
    auto invalid = grammar_candidates(token_for(vocab, "{"), eog, true);
    for (size_t i = 1; i < invalid.size(); ++i) {
      invalid[i].logit = masked;
    }
    assert(paths.check(invalid, {1, 8}) == LLAMA_TOKEN_NULL);

    const std::vector<std::string> json = {
        "{", "\"", "a", "\"",   ":",    "\"",   "\\", "u", "2",
        "0", "a",  "c", "\xE2", "\x82", "\xAC", "\"", "}",
    };
    const auto first = token_for(vocab, json.front());
    const auto append = [&](size_t index, bool reject_eog) {
      const auto next = token_for(vocab, json[index]);
      auto input = grammar_candidates(next, eog, reject_eog);
      assert(paths.check(input, reject_eog ? std::vector<size_t>{1, 8}
                                           : std::vector<size_t>{1}) == next);
    };
    for (size_t i = 0; i <= 12; ++i) {
      append(i, i == 0);
    }
    trace fork;
    paths.fast.clone_record = &fork;
    llama_sampler *optimized =
        llama_sampler_chain_get(paths.optimized.get(), 0);
    sampler_ptr cloned(llama_sampler_clone(optimized), llama_sampler_free);
    assert(cloned != nullptr);
    auto fork_chain = chain(cloned.release(), fork, 1, 42);
    const auto continuation = token_for(vocab, json[13]);
    assert(sample(fork_chain.get(), grammar_candidates(continuation, eog, true))
               .token == continuation);
    llama_sampler_reset(fork_chain.get());
    assert(
        sample(fork_chain.get(), grammar_candidates(first, eog, true)).token ==
        first);
    assert((fork.accepted == std::vector<llama_token>{continuation, first}));
    for (size_t i = 13; i < json.size(); ++i) {
      append(i, i == 13);
    }
    auto eog_first = grammar_candidates(first, eog, true);
    assert(paths.check(eog_first, {1}) == eog);
    assert(std::count(paths.fast.accepted.begin(), paths.fast.accepted.end(),
                      eog) == 1);
  }
  llama_dart_exit_free(model);
}

} // namespace

int main(int argc, char **argv) {
  assert(argc == 2);
  test_greedy();
  test_greedy_with_longer_top_k();
  test_stochastic();
  test_fallbacks();
  test_ownership();
  test_real_grammar(argv[1]);
}
