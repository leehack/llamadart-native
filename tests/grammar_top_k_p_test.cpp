#ifdef NDEBUG
#error "Wrapper contract tests require active assertions in every configuration"
#endif

#include "llama_dart_grammar_top_k_test_hooks.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using sampler_ptr =
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
using candidates = std::vector<llama_token_data>;
using shortlist = std::vector<std::pair<llama_token, float>>;

constexpr size_t wide = 2048;
constexpr float masked = -std::numeric_limits<float>::infinity();
constexpr float nan = std::numeric_limits<float>::quiet_NaN();

struct settings {
  int32_t k = 64;
  float p = 0.95f;
  float min_p = 0.0f;
  size_t keep = 1;
  bool greedy = false;
  bool typical = false;
  bool xtc = false;
  bool dynamic_temp = false;
};

struct trace {
  std::vector<size_t> sizes;
  std::vector<llama_token> accepted;
  int frees = 0;
  int clones = 0;
  int resets = 0;
};

struct grammar_state {
  trace &record;
  const std::vector<bool> *allowed;
  sampler_ptr real;
};

llama_sampler *recording_grammar(trace &record,
                                 const std::vector<bool> &allowed,
                                 llama_sampler *real = nullptr) {
  static llama_sampler_i iface = [] {
    llama_sampler_i callbacks{};
    callbacks.name = [](const llama_sampler *) { return "recording-grammar"; };
    callbacks.apply = [](llama_sampler *sampler,
                         llama_token_data_array *array) {
      auto &state = *static_cast<grammar_state *>(sampler->ctx);
      state.record.sizes.push_back(array->size);
      if (state.real) {
        llama_sampler_apply(state.real.get(), array);
        return;
      }
      for (size_t i = 0; i < array->size; ++i) {
        if (!(*state.allowed)[array->data[i].id]) {
          array->data[i].logit = masked;
        }
      }
    };
    callbacks.accept = [](llama_sampler *sampler, llama_token token) {
      auto &state = *static_cast<grammar_state *>(sampler->ctx);
      state.record.accepted.push_back(token);
      if (state.real) {
        llama_sampler_accept(state.real.get(), token);
      } else {
        assert((*state.allowed)[token]);
      }
    };
    callbacks.reset = [](llama_sampler *sampler) {
      auto &state = *static_cast<grammar_state *>(sampler->ctx);
      ++state.record.resets;
      if (state.real) {
        llama_sampler_reset(state.real.get());
      }
    };
    callbacks.clone = [](const llama_sampler *sampler) {
      const auto &state = *static_cast<const grammar_state *>(sampler->ctx);
      ++state.record.clones;
      return recording_grammar(
          state.record, *state.allowed,
          state.real ? llama_sampler_clone(state.real.get()) : nullptr);
    };
    callbacks.free = [](llama_sampler *sampler) {
      auto *state = static_cast<grammar_state *>(sampler->ctx);
      ++state->record.frees;
      delete state;
    };
    return callbacks;
  }();
  return llama_sampler_init(
      &iface, new grammar_state{record, &allowed, {real, llama_sampler_free}});
}

llama_sampler *wrap(llama_sampler *grammar, const settings &options) {
  sampler_ptr owned(grammar, llama_sampler_free);
  auto *wrapped = llama_dart_sampler_init_grammar_top_k_p(
      grammar, options.k, options.typical ? 1.0f : options.p,
      options.typical ? 0.0f : options.min_p, options.keep);
  assert(wrapped != nullptr);
  owned.release();
  return wrapped;
}

llama_sampler *capture(shortlist &output) {
  static llama_sampler_i iface = [] {
    llama_sampler_i callbacks{};
    callbacks.name = [](const llama_sampler *) { return "capture-shortlist"; };
    callbacks.apply = [](llama_sampler *sampler,
                         llama_token_data_array *array) {
      auto &out = *static_cast<shortlist *>(sampler->ctx);
      out.clear();
      for (size_t i = 0; i < array->size; ++i) {
        out.emplace_back(array->data[i].id, array->data[i].logit);
      }
    };
    callbacks.clone = [](const llama_sampler *sampler) {
      return capture(*static_cast<shortlist *>(sampler->ctx));
    };
    return callbacks;
  }();
  return llama_sampler_init(&iface, &output);
}

sampler_ptr make_chain(llama_sampler *grammar, const settings &options,
                       uint32_t seed, shortlist &output) {
  sampler_ptr chain(
      llama_sampler_chain_init(llama_sampler_chain_default_params()),
      llama_sampler_free);
  llama_sampler_chain_add(chain.get(), grammar);
  if (options.k > 0) {
    llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(options.k));
  }
  if (options.typical) {
    llama_sampler_chain_add(chain.get(), llama_sampler_init_typical(0.8f, 1));
  }
  if (options.p < 1.0f) {
    llama_sampler_chain_add(chain.get(),
                            llama_sampler_init_top_p(options.p, options.keep));
  }
  if (options.min_p > 0.0f) {
    llama_sampler_chain_add(
        chain.get(), llama_sampler_init_min_p(options.min_p, options.keep));
  }
  if (options.xtc) {
    llama_sampler_chain_add(chain.get(),
                            llama_sampler_init_xtc(1.0f, 0.02f, 1, seed));
  }
  if (options.dynamic_temp) {
    llama_sampler_chain_add(chain.get(),
                            llama_sampler_init_temp_ext(1.0f, 0.2f, 1.0f));
  } else {
    llama_sampler_chain_add(chain.get(), llama_sampler_init_temp(1.0f));
  }
  llama_sampler_chain_add(chain.get(), capture(output));
  llama_sampler_chain_add(chain.get(), options.greedy
                                           ? llama_sampler_init_greedy()
                                           : llama_sampler_init_dist(seed));
  return chain;
}

std::pair<llama_token, std::string> sample(llama_sampler *chain,
                                           candidates input, bool sorted) {
  llama_token_data_array array{input.data(), input.size(), -1, sorted};
  const llama_token token = llama_dart_test_sample_candidates(chain, &array);
  const char *error = llama_dart_last_error();
  return {token, error ? error : ""};
}

struct comparison {
  trace fast;
  trace full;
  shortlist fast_list;
  shortlist full_list;
  sampler_ptr optimized;
  sampler_ptr oracle;

  comparison(const settings &options, const std::vector<bool> &allowed,
             uint32_t seed = 42, llama_sampler *fast_grammar = nullptr,
             llama_sampler *full_grammar = nullptr)
      : optimized(make_chain(
            wrap(recording_grammar(fast, allowed, fast_grammar), options),
            options, seed, fast_list)),
        oracle(make_chain(recording_grammar(full, allowed, full_grammar),
                          options, seed, full_list)) {}

  llama_token check(const candidates &input,
                    const std::vector<size_t> &expected_sizes = {},
                    bool sorted = false) {
    fast.sizes.clear();
    full.sizes.clear();
    const auto actual = sample(optimized.get(), input, sorted);
    const auto expected = sample(oracle.get(), input, sorted);
    if (!expected_sizes.empty() && fast.sizes != expected_sizes) {
      std::fputs("Expected grammar probe sizes:", stderr);
      for (size_t size : expected_sizes) {
        std::fprintf(stderr, " %zu", size);
      }
      std::fputs("; got:", stderr);
      for (size_t size : fast.sizes) {
        std::fprintf(stderr, " %zu", size);
      }
      std::fputc('\n', stderr);
      assert(fast.sizes == expected_sizes);
    }
    assert((full.sizes == std::vector<size_t>{input.size()}));
    assert(actual == expected);
    assert(fast_list == full_list);
    assert(fast.accepted == full.accepted);
    return actual.first;
  }
};

candidates ranked(size_t size = wide) {
  candidates input(size);
  for (size_t i = 0; i < size; ++i) {
    input[i] = {static_cast<llama_token>(i), -static_cast<float>(i) / 32.0f,
                0.0f};
  }
  return input;
}

candidates sharp(size_t size = wide) {
  auto input = ranked(size);
  input[0].logit = 22.0f;
  input[1].logit = 12.0f;
  input[2].logit = 10.0f;
  return input;
}

void test_probe_paths() {
  std::vector<bool> allowed(wide, true);
  std::fill_n(allowed.begin(), 20, false);
  const auto input = ranked();
  comparison({}, allowed).check(input, {256});
  comparison({64, 0.95f, 0.0f, 1, false, true}, allowed).check(input, {256});
  comparison({64, 0.95f, 0.0f, 1, false, false, true, true}, allowed)
      .check(input, {256});

  std::fill_n(allowed.begin(), 216, false);
  comparison({}, allowed).check(input, {256, 768});

  std::fill(allowed.begin(), allowed.end(), false);
  allowed[0] = allowed[1] = allowed[2] = true;
  const auto structure = sharp();
  comparison({}, allowed).check(structure, {256});
  comparison({0, 0.95f}, allowed).check(structure, {256});
  comparison({64, 1.0f, 0.05f}, allowed).check(structure, {256});

  allowed[0] = false;
  comparison({1, 1.0f, 0.0f, 1, true}, allowed).check(structure, {1, 256});
}

void test_certificate_failures() {
  const std::vector<size_t> fallback{256, 768, wide};
  std::vector<bool> allowed(wide, false);
  auto input = ranked();

  // The best unseen token can tie the Kth legal token at both stage cutoffs.
  std::fill_n(allowed.begin(), 63, true);
  allowed[250] = allowed[257] = allowed[1024] = true;
  for (size_t i = 249; i <= 1024; ++i) {
    input[i].logit = -8.0f;
  }
  comparison({64, 1.0f}, allowed).check(input, fallback);

  // Ties inside a retained prefix can alter the RNG's token-to-weight mapping.
  allowed[63] = true;
  input[1].logit = input[0].logit;
  comparison({64, 1.0f}, allowed).check(input, fallback);

  // The compact prefix would stop at one token. The full chain stops at two.
  std::fill(allowed.begin(), allowed.end(), false);
  allowed[0] = allowed[1] = true;
  input = ranked();
  input[0].logit = 9.0f;
  input[1].logit = 5.82f;
  for (size_t i = 2; i < wide; ++i) {
    input[i].logit = 1.0f;
    allowed[i] = i >= 1024 && i < 1070;
  }
  comparison boundary({64, 0.95f, 0.02f}, allowed);
  boundary.check(input, fallback);
  assert(boundary.full_list.size() == 2);

  // A tied cutoff can omit probed tokens as well as unchecked ones.
  input = ranked(257);
  allowed.assign(input.size(), true);
  input[0].logit = 7.0f;
  for (size_t i = 1; i < input.size(); ++i) {
    input[i].logit = 0.0f;
  }
  comparison tied_tail({0, 0.95f}, allowed);
  tied_tail.check(input, {256, 257});
  assert(tied_tail.full_list.size() > 1);

  input = sharp();
  allowed.assign(wide, false);
  allowed[0] = allowed[1] = allowed[1400] = true;
  comparison({64, 0.95f, 0.0f, 3}, allowed).check(input, fallback);
  comparison({64, 1.0f, 0.05f, 3}, allowed).check(input, fallback);

  // Unsorted min-p preserves input order if it keeps enough tokens.
  input[1].logit = 21.0f;
  std::swap(input[0], input[1]);
  comparison({0, 1.0f, 0.05f}, allowed).check(input, {wide});

  // The reference adds logf(min_p) in float, rounding the threshold down.
  input = ranked();
  input[0].logit = 10000000.0f;
  for (size_t i = 1; i < wide; ++i) {
    input[i].logit = 9999999.0f;
  }
  comparison({64, 1.0f, 0.5f}, allowed).check(input, fallback);

  input = sharp();
  std::swap(input[1], input[3]);
  comparison({}, allowed).check(input, {wide}, true);
  std::swap(input[1], input[3]);
  comparison({}, allowed).check(input, fallback, true);
  std::fill(allowed.begin(), allowed.end(), true);
  comparison({}, allowed).check(input, {256}, true);
}

void test_top_p_certificate_boundaries() {
  // Compact top-p sums descending weights; unsorted input sums small weights
  // first, so ignoring softmax rounding (addition_error = 0) drops a token.
  {
    candidates input(3262);
    std::vector<bool> allowed(input.size(), false);
    for (size_t i = 0; i < 200; ++i) {
      input[i] = {static_cast<llama_token>(i),
                  -17.5f - static_cast<float>(i) * 0.001f, 0.0f};
      allowed[i] = true;
    }
    input[200] = {200, -0.5f, 0.0f};
    allowed[200] = true;
    input[201] = {201, 0.0f, 0.0f};
    allowed[201] = true;
    for (size_t i = 202; i < input.size(); ++i) {
      input[i] = {static_cast<llama_token>(i), -40.0f, 0.0f};
    }
    const float compact_p0 = 1.0f / (1.0f + expf(-0.5f));
    comparison rounding({0, compact_p0, 0.01f, 1}, allowed);
    rounding.check(input, {256, 768, input.size()});
    assert(rounding.full_list.size() == 2);
  }

  // An unseen legal token within K must reserve a tail slot (K - count, not
  // K - count - 1) so top-p cannot certify without accounting for it.
  {
    auto input = ranked(905);
    std::vector<bool> allowed(input.size(), false);
    const std::array<float, 4> head_logits{10.0f, 9.0f, 8.0f, 7.2f};
    for (size_t i = 0; i < head_logits.size(); ++i) {
      input[i].logit = head_logits[i];
      allowed[i] = true;
    }
    for (size_t i = head_logits.size(); i < 256; ++i) {
      input[i].logit = 7.15f;
    }
    input[256].logit = 7.10f;
    allowed[256] = true;
    for (size_t i = 257; i < input.size(); ++i) {
      input[i].logit = 7.0f;
    }
    comparison tail_cap({5, 0.99f, 0.05f, 1}, allowed);
    tail_cap.check(input, {256, input.size()});
    assert(tail_cap.full_list.size() == 5);
  }

  // Trimming probed tokens tied at the cutoff must use <= so a tied token is
  // moved to the unknown tail rather than counted toward min_keep.
  {
    auto input = ranked(257);
    std::vector<bool> allowed(input.size(), false);
    input[0].logit = 2.0f;
    allowed[0] = true;
    input[1].logit = 0.0f;
    allowed[1] = true;
    for (size_t i = 2; i < 256; ++i) {
      input[i].logit = 1.0f;
    }
    input[256].logit = 0.0f;
    allowed[256] = true;
    comparison tied_cutoff({3, 0.5f, 0.0f, 2}, allowed);
    tied_cutoff.check(input, {256, input.size()});
    assert(tied_cutoff.full_list.size() == 2);
  }

  // The preceding cumulative upper bound must be strictly less than top_p.
  {
    auto input = ranked(257);
    std::vector<bool> allowed(input.size(), false);
    input[0].logit = 0.0f;
    allowed[0] = true;
    input[1].logit = -1.0f;
    allowed[1] = true;
    for (size_t i = 2; i < 256; ++i) {
      input[i].logit = -5.0f;
    }
    input[256].logit = -5.0f;
    allowed[256] = true;
    const double head_sum = 1.0 + static_cast<double>(expf(-1.0f));
    const double addition_error =
        (2 + 1 + 2) *
        static_cast<double>(std::numeric_limits<float>::epsilon());
    const float lower = static_cast<float>(head_sum * (1.0 - addition_error));
    const float preceding_upper = 1.0f / lower;
    comparison boundary_eq({0, preceding_upper, 0.0f, 1}, allowed);
    boundary_eq.check(input, {256, input.size()});
    comparison boundary_above(
        {0, std::nextafter(preceding_upper, 1.0f), 0.0f, 1}, allowed);
    boundary_above.check(input, {256});
  }
}

void test_nonfinite() {
  std::vector<bool> allowed(wide, true);
  auto input = ranked();
  input[1].logit = masked;
  comparison({}, allowed).check(input, {256});
  input.back().logit = -masked;
  assert(comparison({64, 1.0f, 0.0f, 1, true}, allowed).check(input, {wide}) ==
         LLAMA_TOKEN_NULL);

  input = ranked();
  input.back().logit = nan;
  comparison({}, allowed).check(input, {wide}, true);

  for (auto &token : input) {
    token.logit = masked;
  }
  comparison rejected({1, 1.0f, 0.0f, 1, true}, allowed);
  assert(rejected.check(input, {256, 768, wide}) == LLAMA_TOKEN_NULL);
  assert(rejected.fast.accepted.empty());
}

void test_distribution() {
  auto input = ranked();
  input[0].logit = 2.0f;
  input[1].logit = 2.0f;
  input[2].logit = 1.9f;
  std::vector<bool> allowed(wide, false);
  allowed[1] = allowed[2] = true;
  size_t first = 0;
  constexpr uint32_t draws = 10000;
  for (uint32_t seed = 0; seed < draws; ++seed) {
    comparison paths({2, 1.0f}, allowed, seed);
    const auto selected = paths.check(input, {256});
    assert(selected == 1 || selected == 2);
    first += selected == 1;
  }
  const double probability = 1.0 / (1.0 + std::exp(-0.1));
  const double expected = draws * probability;
  const double chi_squared = std::pow(first - expected, 2) / expected +
                             std::pow(first - expected, 2) / (draws - expected);
  assert(chi_squared < 10.827566); // one degree of freedom, p > 0.001

  std::fill(allowed.begin(), allowed.end(), true);
  for (size_t i = 0; i < 60; i += 2) {
    allowed[i] = false;
  }
  input = ranked();
  std::vector<llama_token> support;
  std::vector<double> weights;
  double sum = 0.0;
  for (const auto &candidate : input) {
    if (allowed[candidate.id] && support.size() < 64) {
      const double weight = std::exp(static_cast<double>(candidate.logit));
      sum += weight;
      support.push_back(candidate.id);
      weights.push_back(weight);
    }
  }
  size_t nucleus = 0;
  double nucleus_mass = 0.0;
  while (nucleus_mass < 0.95 * sum) {
    nucleus_mass += weights[nucleus++];
  }
  assert(nucleus == 52);
  std::vector<size_t> histogram(wide, 0);
  for (uint32_t seed = 0; seed < draws; ++seed) {
    comparison paths({}, allowed, seed);
    const auto selected = paths.check(input, {256});
    assert(allowed[selected]);
    ++histogram[selected];
  }
  double statistic = 0.0;
  size_t total = 0;
  for (size_t i = 0; i < nucleus; ++i) {
    const double expected_count = draws * weights[i] / nucleus_mass;
    const size_t measured = histogram[support[i]];
    total += measured;
    statistic += std::pow(measured - expected_count, 2) / expected_count;
  }
  assert(total == draws);
  assert(statistic < 87.9679); // 51 degrees of freedom, p > 0.001
}

void test_randomized_reference() {
  std::mt19937 random(0x2444);
  size_t hits = 0;
  size_t fallbacks = 0;
  for (uint32_t trial = 0; trial < 3500; ++trial) {
    const size_t size =
        std::array<size_t, 4>{255, 257, 1025, wide}[random() % 4];
    auto input = ranked(size);
    std::vector<bool> allowed(size);
    const size_t allowed_prefix = 1 + random() % (trial % 2 == 0 ? 20 : size);
    const float logit_step =
        std::array<float, 4>{0.004f, 0.035f, 0.3f, 3.0f}[random() % 4];
    for (size_t i = 0; i < size; ++i) {
      input[i].logit = -static_cast<float>(i) * logit_step;
      if (trial % 5 == 0) {
        input[i].logit = std::floor(input[i].logit);
      }
      allowed[i] = i < allowed_prefix || random() % 32 == 0;
    }
    const bool sorted = trial % 7 == 0;
    if (!sorted) {
      std::shuffle(input.begin(), input.end(), random);
    } else if (trial % 35 == 0) {
      std::shuffle(input.begin() + 1, input.end(), random);
    }
    settings options{
        std::array<int32_t, 6>{0, 1, 2, 64, 128, 129}[random() % 6],
        std::array<float, 6>{0.2f, 0.5f, 0.95f, 0.95003f, 0.9999f,
                             1.0f}[random() % 6],
        std::array<float, 3>{0.0f, 0.05f, 0.5f}[random() % 3],
        1 + random() % 4,
    };
    if (trial % 8 == 1) {
      float two_weights = 1.0f + expf(-logit_step);
      options.p =
          std::nextafter(1.0f / two_weights, trial % 16 == 1 ? 1.0f : 0.0f);
    }
    comparison paths(options, allowed, trial);
    paths.check(input, {}, sorted);
    (paths.fast.sizes.back() == size ? fallbacks : hits)++;
  }
  assert(hits > 100 && fallbacks > 100);
}

void test_ownership() {
  trace record;
  const std::vector<bool> allowed(wide, true);
  sampler_ptr grammar(recording_grammar(record, allowed), llama_sampler_free);
  assert(llama_dart_sampler_init_grammar_top_k_p(nullptr, 64, 0.95f, 0, 1) ==
         nullptr);
  assert(llama_dart_last_error() != nullptr);
  for (const settings invalid : {
           settings{-1},
           settings{0, 0.0f},
           settings{0, 1.01f},
           settings{0, nan},
           settings{0, 0.95f, -0.05f},
           settings{0, 0.95f, 1.01f},
           settings{0, 0.95f, nan},
           settings{0, 0.95f, 0.0f, 0},
       }) {
    assert(llama_dart_sampler_init_grammar_top_k_p(grammar.get(), invalid.k,
                                                   invalid.p, invalid.min_p,
                                                   invalid.keep) == nullptr);
    assert(llama_dart_last_error() != nullptr);
    assert(record.frees == 0);
  }
  llama_dart_test_set_grammar_top_k_p_init_hook([] { throw std::bad_alloc(); });
  assert(llama_dart_sampler_init_grammar_top_k_p(grammar.get(), 64, 0.95f, 0,
                                                 1) == nullptr);
  assert(llama_dart_last_error() != nullptr);
  assert(record.frees == 0);
  llama_dart_test_set_grammar_top_k_p_init_hook(nullptr);
  sampler_ptr optimized(wrap(grammar.release(), {}), llama_sampler_free);
  assert(llama_dart_last_error() == nullptr);
  sampler_ptr clone(llama_sampler_clone(optimized.get()), llama_sampler_free);
  assert(clone && record.clones == 1);
  assert(llama_dart_sampler_accept(clone.get(), 3));
  assert((record.accepted == std::vector<llama_token>{3}));
  llama_sampler_reset(clone.get());
  assert(record.resets == 1);
  optimized.reset();
  assert(record.frees == 1);
  auto input = ranked();
  llama_token_data_array array{input.data(), input.size(), -1, false};
  llama_sampler_apply(clone.get(), &array);
  assert((record.sizes == std::vector<size_t>{256}));
  assert(array.size == 64 && array.sorted && array.selected == -1);
  clone.reset();
  assert(record.frees == 2);
}

llama_token token_for(const llama_vocab *vocab, const std::string &piece) {
  for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
    char buffer[32];
    const int size =
        llama_token_to_piece(vocab, id, buffer, sizeof(buffer), 0, false);
    if (size > 0 && std::string(buffer, static_cast<size_t>(size)) == piece) {
      return id;
    }
  }
  assert(false && "missing grammar fixture token");
  return LLAMA_TOKEN_NULL;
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
  const auto make_grammar = [&] {
    llama_sampler *result = llama_sampler_init_grammar(vocab, grammar, "root");
    assert(result != nullptr);
    return result;
  };
  const std::vector<bool> unused;
  {
    comparison paths({}, unused, 42, make_grammar(), make_grammar());
    const auto make_input = [&](llama_token next, bool bad_eog) {
      auto input = ranked(llama_vocab_n_tokens(vocab));
      for (auto &token : input) {
        token.logit = token.id == next ? 22.0f : -40.0f;
        if (bad_eog && token.id == eog) {
          token.logit = 24.0f;
        }
      }
      return input;
    };
    auto invalid = make_input(eog, false);
    for (auto &token : invalid) {
      if (token.id != eog) {
        token.logit = masked;
      }
    }
    comparison rejection({1, 1.0f, 0.0f, 1, true}, unused, 42, make_grammar(),
                         make_grammar());
    assert(rejection.check(invalid, {1, 256, invalid.size()}) ==
           LLAMA_TOKEN_NULL);
    assert(rejection.fast.accepted.empty());

    const std::vector<std::string> json = {
        "{", "\"", "a", "\"",   ":",    "\"",   "\\", "u", "2",
        "0", "a",  "c", "\xE2", "\x82", "\xAC", "\"", "}",
    };
    const auto append = [&](size_t index) {
      const llama_token next = token_for(vocab, json[index]);
      assert(paths.check(make_input(next, true), {256}) == next);
    };
    for (size_t i = 0; i <= 12; ++i) {
      append(i);
    }
    sampler_ptr fork(llama_sampler_clone(paths.optimized.get()),
                     llama_sampler_free);
    const llama_token continuation = token_for(vocab, json[13]);
    assert(sample(fork.get(), make_input(continuation, true), false).first ==
           continuation);
    llama_sampler_reset(fork.get());
    const llama_token first = token_for(vocab, json.front());
    assert(sample(fork.get(), make_input(first, true), false).first == first);
    paths.fast.accepted.resize(paths.full.accepted.size());
    for (size_t i = 13; i < json.size(); ++i) {
      append(i);
    }
    assert(paths.check(make_input(eog, false), {256}) == eog);
  }
  llama_dart_exit_free(model);
}

} // namespace

int main(int argc, char **argv) {
  assert(argc == 2);
  test_probe_paths();
  test_certificate_failures();
  test_top_p_certificate_boundaries();
  test_nonfinite();
  test_distribution();
  test_randomized_reference();
  test_ownership();
  test_real_grammar(argv[1]);
}
