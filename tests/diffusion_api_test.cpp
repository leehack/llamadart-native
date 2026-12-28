#include "diffusion_fixture.h"
#include "llama_dart_diffusion_internal.h"
#include "llama_dart_exit_test_hooks.h"
#include "llama_dart_session_lifetime_internal.h"

#include "diffusion.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string g_directory;

struct model_context {
  llama_model *model = nullptr;
  llama_context *ctx = nullptr;

  explicit model_context(const std::string &arch,
                         diffusion_fixture_shift shift = kShiftOff,
                         bool with_mask = true,
                         llama_attention_type attention =
                             LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
    // A file per load: Windows cannot rewrite one that is still mapped.
    static int loads = 0;
    const std::string path = g_directory + "/diffusion_api_test_" +
                             std::to_string(loads++) + ".gguf";
    assert(write_diffusion_model(path.c_str(), arch, shift, with_mask));
    static ggml_backend_dev_t no_devices[] = {nullptr};
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.devices = no_devices;
    model = llama_dart_model_load_from_file(path.c_str(), model_params);
    assert(model != nullptr);
    auto context_params = llama_context_default_params();
    context_params.n_ctx = 128;
    context_params.n_batch = 96;
    context_params.n_ubatch = 80;
    context_params.n_threads = 1;
    context_params.n_threads_batch = 1;
    context_params.attention_type = attention;
    ctx = llama_dart_init_from_model(model, context_params);
    assert(ctx != nullptr);
  }
  ~model_context() {
    llama_dart_exit_free(ctx);
    llama_dart_exit_free(model);
  }
  model_context(const model_context &) = delete;
  model_context &operator=(const model_context &) = delete;
};

std::vector<llama_token> prompt(int32_t length) {
  std::vector<llama_token> tokens;
  for (int32_t i = 0; i < length; ++i) {
    tokens.push_back(20 + i);
  }
  return tokens;
}

llama_dart_diffusion_params timestep_params(int32_t max_length = 64,
                                            int32_t steps = 8) {
  auto params = llama_dart_diffusion_params_default();
  params.max_length = max_length;
  params.steps = steps;
  params.schedule = LLAMA_DART_DIFFUSION_SCHEDULE_TIMESTEP_BASED;
  params.eps = 1e-3f;
  return params;
}

llama_dart_diffusion_params block_params(int32_t max_length = 64,
                                         int32_t block_length = 16,
                                         int32_t steps = 8) {
  auto params = llama_dart_diffusion_params_default();
  params.max_length = max_length;
  params.steps = steps;
  params.schedule = LLAMA_DART_DIFFUSION_SCHEDULE_BLOCK_BASED;
  params.block_length = block_length;
  return params;
}

llama_dart_diffusion *start(llama_context *ctx,
                            const std::vector<llama_token> &tokens,
                            const llama_dart_diffusion_params &params) {
  auto status = LLAMA_DART_DIFFUSION_STATUS_UNSUPPORTED;
  auto *session = llama_dart_diffusion_init(
      ctx, tokens.data(), static_cast<int32_t>(tokens.size()), &params,
      &status);
  assert(session != nullptr);
  assert(status == LLAMA_DART_DIFFUSION_STATUS_OK);
  return session;
}

llama_dart_diffusion_progress progress_value() {
  llama_dart_diffusion_progress progress{};
  progress.struct_size = sizeof(progress);
  return progress;
}

std::vector<llama_token> read(llama_dart_diffusion *session) {
  size_t count = 0;
  assert(llama_dart_diffusion_read_tokens(session, nullptr, 0, &count) ==
         LLAMA_DART_DIFFUSION_STATUS_OK);
  std::vector<llama_token> tokens(count);
  assert(llama_dart_diffusion_read_tokens(session, tokens.data(), count,
                                          &count) ==
         LLAMA_DART_DIFFUSION_STATUS_OK);
  return tokens;
}

std::vector<llama_token> run(llama_context *ctx,
                             const std::vector<llama_token> &tokens,
                             const llama_dart_diffusion_params &params) {
  auto *session = start(ctx, tokens, params);
  auto progress = progress_value();
  for (int32_t i = 0; progress.state == LLAMA_DART_DIFFUSION_STATE_RUNNING;
       ++i) {
    assert(i < params.steps);
    assert(llama_dart_diffusion_step(session, &progress) ==
           LLAMA_DART_DIFFUSION_STATUS_OK);
  }
  assert(progress.state == LLAMA_DART_DIFFUSION_STATE_DONE);
  assert(progress.step == params.steps);
  auto output = read(session);
  llama_dart_diffusion_free(session);
  return output;
}

void test_logits_row() {
  assert(llama_dart_diffusion_logits_row(true, 0) == 0);
  assert(llama_dart_diffusion_logits_row(true, 3) == 2);
  assert(llama_dart_diffusion_logits_row(false, 0) == 0);
  assert(llama_dart_diffusion_logits_row(false, 3) == 3);
}

void test_info() {
  model_context llada("llada");
  llama_dart_diffusion_info info{};
  info.struct_size = sizeof(info);
  assert(llama_dart_diffusion_get_info(llada.ctx, &info) ==
         LLAMA_DART_DIFFUSION_STATUS_OK);
  assert(info.api_version == 1);
  assert(info.mask_token_id == kDiffusionMask);
  assert(info.n_vocab == static_cast<int32_t>(kDiffusionVocab));
  assert(info.shift_logits == 0);
  assert(info.max_length == 80);
  info.struct_size = sizeof(info) - 1;
  assert(llama_dart_diffusion_get_info(llada.ctx, &info) ==
         LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT);

  for (auto shift : {kShiftAbsent, kShiftOn}) {
    model_context dream("dream", shift);
    info.struct_size = sizeof(info);
    assert(llama_dart_diffusion_get_info(dream.ctx, &info) ==
           LLAMA_DART_DIFFUSION_STATUS_OK);
    assert(info.shift_logits == 1);
  }

  model_context autoregressive("llama");
  model_context unmasked("llada", kShiftOff, false);
  for (llama_context *ctx : {autoregressive.ctx, unmasked.ctx}) {
    info.struct_size = sizeof(info);
    assert(llama_dart_diffusion_get_info(ctx, &info) ==
           LLAMA_DART_DIFFUSION_STATUS_UNSUPPORTED);
    const auto tokens = prompt(8);
    const auto params = timestep_params();
    auto status = LLAMA_DART_DIFFUSION_STATUS_OK;
    assert(llama_dart_diffusion_init(ctx, tokens.data(), 8, &params, &status) ==
           nullptr);
    assert(status == LLAMA_DART_DIFFUSION_STATUS_UNSUPPORTED);
  }
}

void expect_refused(llama_context *ctx, const std::vector<llama_token> &tokens,
                    const llama_dart_diffusion_params &params,
                    llama_dart_diffusion_status expected, const char *what) {
  const int32_t tracked = llama_dart_exit_tracked_count();
  auto status = LLAMA_DART_DIFFUSION_STATUS_OK;
  auto *session = llama_dart_diffusion_init(
      ctx, tokens.data(), static_cast<int32_t>(tokens.size()), &params,
      &status);
  if (session != nullptr || status != expected) {
    fprintf(stderr, "not refused: %s (status %d)\n", what, status);
    std::abort();
  }
  assert(llama_dart_exit_tracked_count() == tracked);
  assert(llama_dart_last_error() == nullptr);
}

void test_refusals() {
  model_context llada("llada");
  llama_context *ctx = llada.ctx;
  const auto tokens = prompt(8);
  const auto invalid = LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT;
  const auto refused = [&](const char *what, const auto &change) {
    auto params = timestep_params();
    change(params);
    expect_refused(ctx, tokens, params, invalid, what);
  };
  const float nan = std::numeric_limits<float>::quiet_NaN();
  refused("struct_size", [](auto &p) { p.struct_size -= 1; });
  refused("steps", [](auto &p) { p.steps = 0; });
  refused("algorithm below", [](auto &p) { p.algorithm = -1; });
  refused("algorithm above", [](auto &p) { p.algorithm = 5; });
  refused("unset schedule", [](auto &p) {
    p.schedule = LLAMA_DART_DIFFUSION_SCHEDULE_UNSET;
  });
  refused("unknown schedule", [](auto &p) { p.schedule = 2; });
  refused("negative eps", [](auto &p) { p.eps = -0.1f; });
  refused("large eps", [](auto &p) { p.eps = 1.5f; });
  refused("nan eps", [nan](auto &p) { p.eps = nan; });
  refused("nan temperature", [nan](auto &p) { p.temperature = nan; });
  refused("negative top_p", [](auto &p) { p.top_p = -0.5f; });
  refused("nan top_p", [nan](auto &p) { p.top_p = nan; });
  refused("negative cfg", [](auto &p) { p.cfg_scale = -1.0f; });
  refused("nan cfg", [nan](auto &p) { p.cfg_scale = nan; });
  refused("output bytes", [](auto &p) { p.max_output_bytes = 0; });
  refused("canvas of the prompt", [](auto &p) { p.max_length = 8; });
  refused("canvas above n_ubatch", [](auto &p) { p.max_length = 81; });

  // Upstream's two GGML_ASSERT conditions.
  auto params = block_params();
  params.block_length = 0;
  expect_refused(ctx, tokens, params, invalid, "no block length");
  expect_refused(ctx, tokens, block_params(64, 24, 8), invalid,
                 "canvas not a multiple of the block");
  expect_refused(ctx, tokens, block_params(64, 16, 6), invalid,
                 "steps not a multiple of the blocks");
  expect_refused(ctx, tokens, block_params(64, 16, 2), invalid,
                 "fewer steps than blocks");

  for (llama_token token : {-1, static_cast<llama_token>(kDiffusionVocab)}) {
    auto bad = tokens;
    bad[3] = token;
    expect_refused(ctx, bad, timestep_params(), invalid, "token out of range");
  }

  const int64_t bytes = int64_t{64} * kDiffusionVocab * sizeof(float);
  for (float cfg : {0.0f, 1.0f}) {
    auto limited = timestep_params();
    limited.cfg_scale = cfg;
    limited.max_output_bytes = (cfg > 0.0f ? 2 : 1) * bytes;
    llama_dart_diffusion_free(start(ctx, tokens, limited));
    limited.max_output_bytes -= 1;
    expect_refused(ctx, tokens, limited,
                   LLAMA_DART_DIFFUSION_STATUS_MEMORY_LIMIT, "memory limit");
  }

  auto status = LLAMA_DART_DIFFUSION_STATUS_OK;
  const auto good = timestep_params();
  assert(llama_dart_diffusion_init(ctx, nullptr, 8, &good, &status) == nullptr);
  assert(status == invalid);
  assert(llama_dart_diffusion_init(ctx, tokens.data(), 0, &good, &status) ==
         nullptr);
  assert(llama_dart_diffusion_init(ctx, tokens.data(), 8, nullptr, &status) ==
         nullptr);
  assert(status == invalid);

  model_context causal("llada", kShiftOff, true, LLAMA_ATTENTION_TYPE_CAUSAL);
  expect_refused(causal.ctx, tokens, timestep_params(), invalid,
                 "causal context");
}

std::vector<llama_token> upstream(llama_context *ctx,
                                  const std::vector<llama_token> &tokens,
                                  const llama_dart_diffusion_params &params,
                                  bool shift_logits) {
  diffusion_params upstream_params;
  upstream_params.steps = params.steps;
  upstream_params.max_length = params.max_length;
  upstream_params.algorithm =
      static_cast<diffusion_algorithm>(params.algorithm);
  upstream_params.schedule =
      static_cast<diffusion_transfer_schedule>(params.schedule);
  upstream_params.eps = params.eps;
  upstream_params.block_length = params.block_length;
  upstream_params.temperature = params.temperature;
  upstream_params.top_k = params.top_k;
  upstream_params.top_p = params.top_p;
  upstream_params.seed = static_cast<int32_t>(params.seed);
  upstream_params.cfg_scale = params.cfg_scale;
  upstream_params.shift_logits = shift_logits;
  upstream_params.mask_token_id = kDiffusionMask;
  std::vector<llama_token> output(params.max_length);
  int32_t generated = 0;
  diffusion_generate(ctx, tokens.data(), output.data(),
                     static_cast<int32_t>(tokens.size()), upstream_params,
                     generated);
  assert(generated == params.max_length);
  return output;
}

void test_parity() {
  struct fixture {
    const char *arch;
    diffusion_fixture_shift shift;
  };
  int cases = 0;
  for (const fixture model : {fixture{"llada", kShiftOff},
                              fixture{"llada", kShiftOn},
                              fixture{"dream", kShiftAbsent}}) {
    model_context loaded(model.arch, model.shift);
    // A longer prompt than a block leaves the last block empty, and a mask in
    // the prompt is filled by the timestep schedule only.
    auto long_prompt = prompt(20);
    long_prompt[5] = kDiffusionMask;
    for (const auto &tokens : {prompt(8), long_prompt}) {
      for (int32_t algorithm = 0; algorithm <= 4; ++algorithm) {
        for (auto params : {timestep_params(), block_params(),
                            timestep_params(48, 100), block_params(64, 16, 80)}) {
          for (float cfg : {0.0f, 1.5f}) {
            params.algorithm = algorithm;
            params.cfg_scale = cfg;
            params.temperature = 0.7f;
            params.seed = 1234;
            params.top_k = algorithm % 2 == 0 ? 0 : 8;
            params.top_p = algorithm < 3 ? 0.9f : 1.0f;
            const auto ours = run(loaded.ctx, tokens, params);
            const auto theirs = upstream(loaded.ctx, tokens, params,
                                         model.shift != kShiftOff);
            if (ours != theirs) {
              fprintf(stderr,
                      "parity: %s shift %d prompt %zu algorithm %d schedule %d "
                      "length %d steps %d cfg %g\n",
                      model.arch, model.shift, tokens.size(), algorithm,
                      params.schedule, params.max_length, params.steps, cfg);
              std::abort();
            }
            ++cases;
          }
        }
      }
    }
  }
  fprintf(stderr, "parity: %d cases\n", cases);
}

// One step of the timestep schedule fills every position, so greedy sampling
// has to pick the largest logit of each position's row.
void test_greedy() {
  for (auto shift : {kShiftOff, kShiftOn}) {
    model_context llada("llada", shift);
    const auto tokens = prompt(8);
    auto canvas = tokens;
    canvas.resize(64, kDiffusionMask);
    llama_batch_ext *batch = llama_batch_ext_init(llada.ctx);
    for (int32_t i = 0; i < 64; ++i) {
      assert(llama_batch_ext_add_token(batch, 0, canvas[i]) == i);
      const llama_pos position = i;
      assert(llama_batch_ext_set_pos(batch, i, &position));
      assert(llama_batch_ext_set_output_logits(batch, i, true));
    }
    assert(llama_process(llada.ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
    llama_batch_ext_free(batch);
    const float *logits = llama_get_logits(llada.ctx);
    for (int32_t i = 8; i < 64; ++i) {
      const float *row =
          logits + static_cast<size_t>(shift == kShiftOn ? i - 1 : i) *
                       kDiffusionVocab;
      canvas[i] = static_cast<llama_token>(
          std::max_element(row, row + kDiffusionVocab) - row);
    }
    for (float temperature : {0.0f, -1.0f}) {
      for (uint32_t seed : {1u, 2u}) {
        auto params = timestep_params(64, 1);
        params.temperature = temperature;
        params.seed = seed;
        assert(run(llada.ctx, tokens, params) == canvas);
      }
    }
  }
}

void test_progress() {
  model_context llada("llada");
  const auto tokens = prompt(8);
  const auto params = timestep_params();
  const int32_t tracked = llama_dart_exit_tracked_count();
  const size_t sessions = llama_dart_internal::live_session_count();
  auto *session = start(llada.ctx, tokens, params);
  assert(llama_dart_exit_tracked_count() == tracked + 1);
  assert(llama_dart_internal::live_session_count() == sessions + 1);

  auto canvas = read(session);
  assert(canvas.size() == 64);
  assert(std::equal(tokens.begin(), tokens.end(), canvas.begin()));
  assert(std::count(canvas.begin(), canvas.end(), kDiffusionMask) == 56);
  size_t count = 0;
  assert(llama_dart_diffusion_read_tokens(session, canvas.data(), 63, &count) ==
         LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT);
  assert(count == 64);

  auto progress = progress_value();
  progress.struct_size -= 1;
  assert(llama_dart_diffusion_step(session, &progress) ==
         LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT);
  progress = progress_value();
  int32_t masked = 56;
  for (int32_t step = 1; step <= 8; ++step) {
    assert(llama_dart_diffusion_step(session, &progress) ==
           LLAMA_DART_DIFFUSION_STATUS_OK);
    assert(progress.step == step);
    assert(progress.total_steps == 8);
    assert(progress.n_tokens == 64);
    assert(progress.masked_remaining <= masked);
    masked = progress.masked_remaining;
    assert(progress.state == (step == 8 ? LLAMA_DART_DIFFUSION_STATE_DONE
                                        : LLAMA_DART_DIFFUSION_STATE_RUNNING));
  }
  assert(masked == 0);
  canvas = read(session);
  assert(std::equal(tokens.begin(), tokens.end(), canvas.begin()));
  assert(llama_dart_diffusion_step(session, &progress) ==
         LLAMA_DART_DIFFUSION_STATUS_INVALID_STATE);
  assert(progress.state == LLAMA_DART_DIFFUSION_STATE_DONE);
  assert(std::strlen(llama_dart_diffusion_last_error(session)) > 0);
  const int8_t flag = 0;
  assert(llama_dart_diffusion_set_cancel_flag(session, &flag) ==
         LLAMA_DART_DIFFUSION_STATUS_INVALID_STATE);
  llama_dart_exit_free(session);
  assert(llama_dart_exit_tracked_count() == tracked);
  assert(llama_dart_internal::live_session_count() == sessions);
  llama_dart_diffusion_free(session);
  assert(llama_dart_last_error() == nullptr);

  // Four masks run out before the ten steps do.
  auto *early = start(llada.ctx, prompt(12), block_params(16, 16, 10));
  for (int32_t step = 1; step <= 4; ++step) {
    assert(llama_dart_diffusion_step(early, &progress) ==
           LLAMA_DART_DIFFUSION_STATUS_OK);
    assert(progress.step == (step == 4 ? 10 : step));
  }
  assert(progress.state == LLAMA_DART_DIFFUSION_STATE_DONE);
  assert(progress.masked_remaining == 0);
  llama_dart_diffusion_free(early);
}

void expect_cancelled(llama_dart_diffusion *session) {
  auto progress = progress_value();
  const auto before = read(session);
  for (int i = 0; i < 2; ++i) {
    assert(llama_dart_diffusion_step(session, &progress) ==
           LLAMA_DART_DIFFUSION_STATUS_CANCELLED);
    assert(progress.state == LLAMA_DART_DIFFUSION_STATE_CANCELLED);
  }
  assert(read(session) == before);
  llama_dart_diffusion_free(session);
}

struct abort_state {
  llama_dart_diffusion *session = nullptr;
  bool cancel = false;
  int decodes_left = 0;
};

void test_cancel() {
  model_context llada("llada");
  const auto tokens = prompt(8);
  const auto params = timestep_params();
  const auto expected = run(llada.ctx, tokens, params);
  auto progress = progress_value();

  auto *before = start(llada.ctx, tokens, params);
  llama_dart_diffusion_cancel(before);
  expect_cancelled(before);

  auto *midway = start(llada.ctx, tokens, params);
  assert(llama_dart_diffusion_step(midway, &progress) ==
         LLAMA_DART_DIFFUSION_STATUS_OK);
  llama_dart_diffusion_cancel(midway);
  expect_cancelled(midway);

  int8_t flag = 0;
  auto *flagged = start(llada.ctx, tokens, params);
  assert(llama_dart_diffusion_set_cancel_flag(flagged, nullptr) ==
         LLAMA_DART_DIFFUSION_STATUS_INVALID_ARGUMENT);
  assert(llama_dart_diffusion_set_cancel_flag(flagged, &flag) ==
         LLAMA_DART_DIFFUSION_STATUS_OK);
  assert(llama_dart_diffusion_step(flagged, &progress) ==
         LLAMA_DART_DIFFUSION_STATUS_OK);
  flag = 1;
  assert(llama_dart_diffusion_step(flagged, &progress) ==
         LLAMA_DART_DIFFUSION_STATUS_CANCELLED);
  flag = 0;
  expect_cancelled(flagged);

  // The second decode of a guided step is aborted as the only one of a plain
  // step is.
  for (float cfg : {0.0f, 1.0f}) {
    for (bool cancel : {true, false}) {
      auto guided = params;
      guided.cfg_scale = cfg;
      abort_state state{start(llada.ctx, tokens, guided), cancel,
                        cfg > 0.0f ? 1 : 0};
      llama_dart_diffusion_test_hooks hooks;
      hooks.data = &state;
      hooks.after_decode = [](void *data) {
        --static_cast<abort_state *>(data)->decodes_left;
      };
      llama_dart_test_diffusion_set_hooks(&hooks);
      llama_set_abort_callback(
          llada.ctx,
          [](void *data) {
            auto &abort = *static_cast<abort_state *>(data);
            if (abort.decodes_left > 0) {
              return false;
            }
            if (abort.cancel) {
              llama_dart_diffusion_cancel(abort.session);
            }
            return true;
          },
          &state);
      const auto status = llama_dart_diffusion_step(state.session, &progress);
      llama_set_abort_callback(llada.ctx, nullptr, nullptr);
      llama_dart_test_diffusion_set_hooks(nullptr);
      assert(progress.masked_remaining == 56);
      if (cancel) {
        assert(status == LLAMA_DART_DIFFUSION_STATUS_CANCELLED);
        expect_cancelled(state.session);
      } else {
        assert(status == LLAMA_DART_DIFFUSION_STATUS_UPSTREAM_ERROR);
        assert(progress.state == LLAMA_DART_DIFFUSION_STATE_FAILED);
        llama_dart_diffusion_free(state.session);
      }
    }
  }
  assert(run(llada.ctx, tokens, params) == expected);
}

struct failure_state {
  llama_context *ctx = nullptr;
  int decodes = 0;
  int fail_at = 0;
  int32_t evaluations = 0;
};

void test_failures() {
  model_context llada("llada");
  const auto tokens = prompt(8);
  auto progress = progress_value();

  for (const auto &[cfg, fail_at] : {std::pair<float, int>{0.0f, 1},
                                     {1.0f, 1},
                                     {1.0f, 2}}) {
    auto params = timestep_params();
    params.cfg_scale = cfg;
    auto *session = start(llada.ctx, tokens, params);
    failure_state state;
    state.fail_at = fail_at;
    llama_dart_diffusion_test_hooks hooks;
    hooks.data = &state;
    hooks.decode_status = [](void *data, int32_t status) {
      auto &failure = *static_cast<failure_state *>(data);
      assert(status == 0);
      return ++failure.decodes == failure.fail_at ? -3 : status;
    };
    llama_dart_test_diffusion_set_hooks(&hooks);
    assert(llama_dart_diffusion_step(session, &progress) ==
           LLAMA_DART_DIFFUSION_STATUS_UPSTREAM_ERROR);
    llama_dart_test_diffusion_set_hooks(nullptr);
    assert(state.decodes == fail_at);
    assert(progress.state == LLAMA_DART_DIFFUSION_STATE_FAILED);
    assert(progress.step == 0 && progress.masked_remaining == 56);
    assert(std::strstr(llama_dart_diffusion_last_error(session), "-3"));
    assert(llama_dart_diffusion_step(session, &progress) ==
           LLAMA_DART_DIFFUSION_STATUS_INVALID_STATE);
    llama_dart_diffusion_free(session);
  }

  // A step that throws after its decode waits for the backend before it
  // returns, inside its call in flight.
  auto *session = start(llada.ctx, tokens, timestep_params());
  failure_state state;
  state.ctx = llada.ctx;
  llama_dart_diffusion_test_hooks hooks;
  hooks.data = &state;
  hooks.after_decode = [](void *data) {
    auto &thrown = *static_cast<failure_state *>(data);
    assert(llama_dart_test_exit_in_flight_calls() == 1);
    thrown.evaluations = llama_perf_context(thrown.ctx).n_p_eval;
    throw std::runtime_error("injected diffusion exception");
  };
  llama_dart_test_diffusion_set_hooks(&hooks);
  assert(llama_dart_diffusion_step(session, &progress) ==
         LLAMA_DART_DIFFUSION_STATUS_UPSTREAM_ERROR);
  llama_dart_test_diffusion_set_hooks(nullptr);
  assert(llama_dart_test_exit_in_flight_calls() == 0);
  assert(llama_perf_context(llada.ctx).n_p_eval > state.evaluations);
  assert(std::strstr(llama_dart_last_error(), "injected diffusion exception"));
  assert(std::strstr(llama_dart_diffusion_last_error(session),
                     "injected diffusion exception"));
  assert(llama_dart_diffusion_step(session, &progress) ==
         LLAMA_DART_DIFFUSION_STATUS_INVALID_STATE);
  assert(progress.state == LLAMA_DART_DIFFUSION_STATE_FAILED);
  llama_dart_diffusion_free(session);
}

} // namespace

int main(int argc, char **argv) {
  assert(argc == 2);
  g_directory = argv[1];
  llama_backend_init();
  llama_dart_set_log_level(4);
#if defined(LLAMADART_TEST_CPU_BACKEND)
  assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#endif
  test_logits_row();
  test_info();
  test_refusals();
  test_parity();
  test_greedy();
  test_progress();
  test_cancel();
  test_failures();
  fprintf(stderr, "diffusion API tests passed\n");
  return 0;
}
