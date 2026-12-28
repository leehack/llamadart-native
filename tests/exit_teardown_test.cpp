#ifdef NDEBUG
#error "Wrapper contract tests require active assertions in every configuration"
#endif

#include "llama_dart_asr_stream_internal.h"
#include "llama_dart_asr_test_hooks.h"
#include "llama_dart_diffusion_internal.h"
#include "llama_dart_exit_test_hooks.h"
#include "llama_dart_reasoning_budget_test_hooks.h"
#include "llama_dart_session_lifetime_internal.h"
#include "llama_dart_speculative_internal.h"
#include "llama_dart_tts_test_hooks.h"
#include "llama_dart_vocab_test_hooks.h"
#include "llama_dart_wrapper.h"

#include "diffusion_fixture.h"
#include "grammar_top_k_fixture.h"
#include "ggml-backend-impl.h"
#include "gguf.h"
#include "gguf_file_test_support.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define LLAMADART_TEST_ADDRESS_SANITIZER 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) && !defined(LLAMADART_TEST_ADDRESS_SANITIZER)
#define LLAMADART_TEST_ADDRESS_SANITIZER 1
#endif

#if defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__)
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(LLAMADART_TEST_ADDRESS_SANITIZER)
#include <sanitizer/asan_interface.h>
#elif defined(__APPLE__)
#include <malloc/malloc.h>
#endif

// Each scenario runs in its own process: teardown runs once per process and
// leaves the registry unusable from other threads.

namespace {

std::mutex g_log_mutex;
std::vector<std::string> g_log;

void record(const std::string &event) {
  std::lock_guard<std::mutex> lock(g_log_mutex);
  g_log.push_back(event);
}

std::vector<std::string> recorded() {
  std::lock_guard<std::mutex> lock(g_log_mutex);
  return g_log;
}

void free_named(void *object) { record(static_cast<const char *>(object)); }

char *name(const char *value) { return const_cast<char *>(value); }

void sleep_ms(int ms) {
  std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

int64_t now_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Whether the heap block that began at object has been freed, for a build
// that can tell: AddressSanitizer poisons a freed block, and the macOS
// allocator reports no size for one until it hands the block out again.
#if defined(LLAMADART_TEST_ADDRESS_SANITIZER)
const bool kSeesFreedBlocks = true;
bool is_freed(const void *object) {
  return __asan_address_is_poisoned(object) != 0;
}
#elif defined(__APPLE__)
const bool kSeesFreedBlocks = true;
bool is_freed(const void *object) { return malloc_size(object) == 0; }
#else
const bool kSeesFreedBlocks = false;
bool is_freed(const void *) { return false; }
#endif

int64_t elapsed_ms(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - since)
      .count();
}

char kSessionLate[] = "session-late";

const std::vector<std::string> kStageOrder = {
    "session-late", "session-early", "scheduler",
    "context-late", "context-early", "mtmd",
    "backend",      "model-late",    "model-early",
};

void track_out_of_stage_order() {
  const auto track = [](const char *value, int32_t stage) {
    assert(llama_dart_exit_track(name(value), free_named, stage));
  };
  track("model-early", LLAMA_DART_EXIT_STAGE_MODEL);
  track("backend", LLAMA_DART_EXIT_STAGE_BACKEND);
  track("context-early", LLAMA_DART_EXIT_STAGE_CONTEXT);
  track("session-early", LLAMA_DART_EXIT_STAGE_SESSION);
  track("mtmd", LLAMA_DART_EXIT_STAGE_MODEL_USER);
  track("model-late", LLAMA_DART_EXIT_STAGE_MODEL);
  track("scheduler", LLAMA_DART_EXIT_STAGE_SCHEDULER);
  track("context-late", LLAMA_DART_EXIT_STAGE_CONTEXT);
  track(kSessionLate, LLAMA_DART_EXIT_STAGE_SESSION);
}

int test_process_type() {
  for (int32_t type : {0, -1, 99}) {
    assert(llama_dart_mtmd_supports_image_token_limit(nullptr, 0) == -1);
    assert(llama_dart_last_error() != nullptr);
    assert(llama_dart_process(nullptr, type, nullptr) ==
           LLAMA_DART_PROCESS_STATUS_UNSUPPORTED_TYPE);
    assert(llama_dart_last_error() == nullptr);
  }
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
}

int test_dispose() {
  assert(!llama_dart_exit_track(nullptr, free_named, 0));
  assert(!llama_dart_exit_track(name("a"), nullptr, 0));
  assert(!llama_dart_exit_track(name("a"), free_named, -1));
  assert(!llama_dart_exit_track(name("a"), free_named,
                                LLAMA_DART_EXIT_STAGE_MODEL + 1));
  assert(llama_dart_exit_tracked_count() == 0);

  char *model = name("model");
  char *context = name("context");
  char *kept = name("kept");
  assert(llama_dart_exit_track(model, free_named, LLAMA_DART_EXIT_STAGE_MODEL));
  assert(llama_dart_exit_track(context, free_named,
                               LLAMA_DART_EXIT_STAGE_CONTEXT));
  assert(llama_dart_exit_track(kept, free_named, LLAMA_DART_EXIT_STAGE_MODEL));
  assert(llama_dart_exit_tracked_count() == 3);

  llama_dart_exit_free(context);
  llama_dart_exit_free(model);
  llama_dart_exit_free(model);
  llama_dart_exit_free(nullptr);
  llama_dart_exit_free(name("never-tracked"));
  assert(recorded() == std::vector<std::string>({"context", "model"}));

  assert(llama_dart_exit_untrack(kept));
  assert(!llama_dart_exit_untrack(kept));
  llama_dart_exit_free(kept);
  assert(llama_dart_exit_tracked_count() == 0);

  llama_dart_exit_teardown();
  assert(recorded() == std::vector<std::string>({"context", "model"}));
  return 0;
}

// Registry scenarios need a real draftless backend but no model. Public
// strategy initialization with a target is covered by the model-backed tests.
static llama_dart_speculative *make_test_ngram(int32_t size_n, int32_t size_m) {
  llama_dart_exit_call_begin();
  llama_dart_clear_last_error();
  common_params_speculative params;
  params.types = {COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE};
  params.ngram_simple.size_n = size_n;
  params.ngram_simple.size_m = size_m;
  auto *session = new llama_dart_speculative();
  session->spec = common_speculative_init(params, 1);
  assert(session->spec != nullptr);
  assert(llama_dart_exit_track(
      session,
      [](void *object) {
        llama_dart_speculative_free(static_cast<llama_dart_speculative *>(object));
      },
      LLAMA_DART_EXIT_STAGE_SESSION));
  llama_dart_exit_call_end();
  return session;
}

static llama_dart_speculative *init_test_mtp(
    llama_model *target_model, llama_model *draft_model, llama_context *target,
    llama_context_params context_params) {
  context_params.n_threads = context_params.n_threads_batch = 2;
  llama_dart_speculative_params params{};
  params.type_names = "draft-mtp";
  params.draft_token_max = 4;
  return llama_dart_speculative_init(target_model, draft_model, target,
                                      context_params, &params);
}

int test_order() {
  track_out_of_stage_order();
  llama_dart_speculative *ngram = make_test_ngram(4, 8);
  assert(ngram != nullptr);
  assert(llama_dart_exit_tracked_count() ==
         static_cast<int32_t>(kStageOrder.size()) + 1);

  llama_dart_exit_teardown();
  assert(recorded() == kStageOrder);
  assert(llama_dart_exit_tracked_count() == 0);

  // The teardown thread is not blocked, and nothing is freed a second time.
  llama_dart_exit_free(name("model-early"));
  assert(!llama_dart_exit_untrack(name("model-early")));
  assert(!llama_dart_exit_track(name("late"), free_named,
                                LLAMA_DART_EXIT_STAGE_MODEL));
  llama_dart_exit_teardown();
  assert(recorded() == kStageOrder);
  return 0;
}

int test_repeat() {
  char *object = name("object");
  for (int i = 0; i < 2000; ++i) {
    assert(llama_dart_exit_track(object, free_named,
                                 LLAMA_DART_EXIT_STAGE_CONTEXT));
    llama_dart_speculative *ngram = make_test_ngram(4, 8);
    assert(ngram != nullptr);
    assert(llama_dart_exit_tracked_count() == 2);
    llama_dart_speculative_free(ngram);
    llama_dart_exit_free(object);
    assert(llama_dart_exit_tracked_count() == 0);
  }
  assert(recorded().size() == 2000);

  // A tracked address that is tracked again holds a new object.
  assert(
      llama_dart_exit_track(object, free_named, LLAMA_DART_EXIT_STAGE_CONTEXT));
  assert(
      llama_dart_exit_track(object, free_named, LLAMA_DART_EXIT_STAGE_MODEL));
  assert(llama_dart_exit_tracked_count() == 1);
  llama_dart_exit_teardown();
  assert(recorded().size() == 2001);
  return 0;
}

int test_in_flight() {
  track_out_of_stage_order();
  llama_dart_exit_set_wait_ms(30000);

  std::atomic<bool> in_call{false};
  std::atomic<bool> returned{false};
  std::thread([&in_call, &returned] {
    llama_dart_exit_call_begin();
    in_call.store(true);
    sleep_ms(400);
    record("call-finished");
    llama_dart_exit_call_end();
    returned.store(true);
  }).detach();
  while (!in_call.load()) {
    sleep_ms(1);
  }

  const auto started = std::chrono::steady_clock::now();
  llama_dart_exit_teardown();
  assert(elapsed_ms(started) < 20000);

  std::vector<std::string> expected = {"call-finished"};
  expected.insert(expected.end(), kStageOrder.begin(), kStageOrder.end());
  assert(recorded() == expected);

  // The thread that was in the call never gets back to its caller.
  sleep_ms(200);
  assert(!returned.load());
  return 0;
}

// Teardown waits for the outermost call of a thread, which stays free to make
// nested calls and to use the registry until that call ends.
int test_nested() {
  track_out_of_stage_order();
  llama_dart_exit_set_wait_ms(30000);
  static char inner[] = "inner";

  std::atomic<bool> in_call{false};
  std::atomic<bool> returned{false};
  std::thread([&in_call, &returned] {
    llama_dart_exit_call_begin();
    in_call.store(true);
    sleep_ms(300);
    llama_dart_exit_call_begin();
    assert(llama_dart_exit_track(inner, free_named,
                                 LLAMA_DART_EXIT_STAGE_SESSION));
    llama_dart_speculative *ngram = make_test_ngram(4, 8);
    assert(ngram != nullptr);
    assert(llama_dart_speculative_begin(ngram, 0, nullptr, 0));
    llama_dart_speculative_free(ngram);
    llama_dart_exit_free(kSessionLate);
    llama_dart_exit_call_end();
    record("call-finished");
    llama_dart_exit_call_end();
    returned.store(true);
  }).detach();
  while (!in_call.load()) {
    sleep_ms(1);
  }

  llama_dart_exit_teardown();
  std::vector<std::string> expected = {"session-late", "call-finished",
                                       "inner"};
  expected.insert(expected.end(), kStageOrder.begin() + 1, kStageOrder.end());
  assert(recorded() == expected);
  sleep_ms(200);
  assert(!returned.load());
  return 0;
}

// A thread that left a call in flight gets time to finish what follows it.
int test_settle() {
  track_out_of_stage_order();

  std::atomic<bool> left_call{false};
  std::thread([&left_call] {
    llama_dart_exit_call_begin();
    llama_dart_exit_call_end();
    left_call.store(true);
    sleep_ms(50);
    record("tail-finished");
  }).detach();
  while (!left_call.load()) {
    sleep_ms(1);
  }

  llama_dart_exit_teardown();
  std::vector<std::string> expected = {"tail-finished"};
  expected.insert(expected.end(), kStageOrder.begin(), kStageOrder.end());
  assert(recorded() == expected);
  return 0;
}

int test_timeout() {
  track_out_of_stage_order();
  llama_dart_exit_set_wait_ms(1000);

  std::atomic<bool> in_call{false};
  std::thread([&in_call] {
    llama_dart_exit_call_begin();
    in_call.store(true);
    sleep_ms(600000);
  }).detach();
  while (!in_call.load()) {
    sleep_ms(1);
  }

  const auto started = std::chrono::steady_clock::now();
  llama_dart_exit_teardown();
  const int64_t waited = elapsed_ms(started);
  assert(waited >= 900);
  assert(waited < 20000);
  assert(recorded().empty());
  assert(llama_dart_exit_tracked_count() ==
         static_cast<int32_t>(kStageOrder.size()));

  // Teardown runs once: a second run neither waits nor frees.
  const auto restarted = std::chrono::steady_clock::now();
  llama_dart_exit_teardown();
  assert(elapsed_ms(restarted) < 500);
  assert(recorded().empty());
  return 0;
}

int test_default_wait() {
  assert(llama_dart_exit_track(name("object"), free_named,
                               LLAMA_DART_EXIT_STAGE_MODEL));

  std::atomic<bool> in_call{false};
  std::thread([&in_call] {
    llama_dart_exit_call_begin();
    in_call.store(true);
    while (!llama_dart_test_exit_teardown_started()) {
      sleep_ms(1);
    }
    // A cold GPU step took 2.3-2.7 s in #308.
    sleep_ms(2600);
    record("call-finished");
    llama_dart_exit_call_end();
  }).detach();
  while (!in_call.load()) {
    sleep_ms(1);
  }

  llama_dart_exit_teardown();
  assert(recorded() == std::vector<std::string>({"call-finished", "object"}));
  return 0;
}

int test_default_timeout() {
  assert(llama_dart_exit_track(name("object"), free_named,
                               LLAMA_DART_EXIT_STAGE_MODEL));

  std::atomic<bool> in_call{false};
  std::thread([&in_call] {
    llama_dart_exit_call_begin();
    in_call.store(true);
    sleep_ms(600000);
  }).detach();
  while (!in_call.load()) {
    sleep_ms(1);
  }

  std::thread([] {
    sleep_ms(15000);
    fprintf(stderr, "teardown outlasted its default wait\n");
    std::_Exit(EXIT_FAILURE);
  }).detach();
  const auto started = std::chrono::steady_clock::now();
  llama_dart_exit_teardown();
  assert(elapsed_ms(started) >= 4900);
  assert(recorded().empty());
  assert(llama_dart_exit_tracked_count() == 1);
  return 0;
}

int test_asr_step_wait() {
  assert(llama_dart_exit_track(name("asr-probe"), free_named,
                               LLAMA_DART_EXIT_STAGE_SESSION));
  llama_dart_exit_set_wait_ms(20000);

  struct step_state {
    std::atomic<bool> entered{false};
    std::atomic<bool> finished{false};
  } state;
  const llama_dart_asr_test_input input{
      &state,
      [](void *, const float *, size_t) { return 0; },
      [](void *) { return 0; },
      [](void *data) {
        auto &state = *static_cast<step_state *>(data);
        state.entered.store(true);
        while (!llama_dart_test_exit_teardown_started()) {
          sleep_ms(1);
        }
        // Outlast the settle period so it cannot hide a missing call guard.
        sleep_ms(400);
        state.finished.store(true);
        return 0;
      },
  };
  auto *stream = llama_dart_test_asr_input_stream(&input);
  const std::vector<float> audio(16000, 0.25f);
  size_t accepted = 0;
  assert(llama_dart_asr_stream_push(stream, audio.data(), audio.size(),
                                    &accepted) == LLAMA_DART_ASR_STREAM_STATUS_OK);
  std::thread([stream] {
    llama_dart_asr_stream_progress progress{};
    progress.struct_size = sizeof(progress);
    llama_dart_asr_stream_step(stream, &progress);
    fprintf(stderr, "the step returned after teardown\n");
    std::_Exit(EXIT_FAILURE);
  }).detach();
  while (!state.entered.load()) {
    sleep_ms(1);
  }

  llama_dart_exit_teardown();
  assert(state.finished.load());
  assert(recorded() == std::vector<std::string>({"asr-probe"}));
  // The worker must stay parked when its guarded step ends during teardown.
  std::_Exit(EXIT_SUCCESS);
}

// A call that never ends does not hold up an exit that has nothing to free,
// and neither does a free that has finished.
int test_idle_wait() {
  char *object = name("object");
  assert(
      llama_dart_exit_track(object, free_named, LLAMA_DART_EXIT_STAGE_MODEL));
  llama_dart_exit_free(object);
  std::thread([] { llama_dart_exit_call_begin(); }).join();
  llama_dart_exit_set_wait_ms(30000);
  const auto started = std::chrono::steady_clock::now();
  llama_dart_exit_teardown();
  assert(elapsed_ms(started) < 5000);
  return 0;
}

// Teardown that runs inside a call in flight, as when a callback of that call
// exits the process, does not wait for the call it is in.
int test_own_call() {
  track_out_of_stage_order();
  llama_dart_exit_set_wait_ms(30000);
  llama_dart_exit_call_begin();
  const auto started = std::chrono::steady_clock::now();
  llama_dart_exit_teardown();
  assert(elapsed_ms(started) < 5000);
  assert(recorded() == kStageOrder);
  llama_dart_exit_call_end();
  return 0;
}

int test_blocked() {
  char *object = name("object");
  assert(
      llama_dart_exit_track(object, free_named, LLAMA_DART_EXIT_STAGE_MODEL));
  llama_dart_speculative *ngram = make_test_ngram(4, 8);
  assert(ngram != nullptr);
  static std::atomic<int> grammar_frees{0};
  static llama_sampler_i grammar_iface{};
  grammar_iface.free = [](llama_sampler *) { grammar_frees.fetch_add(1); };
  auto *grammar = llama_sampler_init(&grammar_iface, nullptr);
  assert(grammar != nullptr);
  llama_dart_exit_teardown();
  assert(recorded() == std::vector<std::string>({"object"}));

  static std::atomic<int> started{0};
  static std::atomic<int> returned{0};
  int launched = 0;
  const auto late = [&launched](void (*call)(void *), void *argument) {
    ++launched;
    std::thread([call, argument] {
      started.fetch_add(1);
      call(argument);
      returned.fetch_add(1);
    }).detach();
  };
  late([](void *argument) { llama_dart_exit_free(argument); }, object);
  late([](void *argument) { llama_dart_exit_untrack(argument); }, object);
  late(
      [](void *argument) {
        llama_dart_exit_track(argument, free_named,
                              LLAMA_DART_EXIT_STAGE_MODEL);
      },
      object);
  late([](void *) { llama_dart_exit_call_begin(); }, nullptr);
  late([](void *) { make_test_ngram(4, 8); }, nullptr);
  late(
      [](void *argument) {
        llama_dart_speculative_free(static_cast<llama_dart_speculative *>(argument));
      },
      ngram);
  late(
      [](void *argument) {
        llama_dart_speculative_begin(static_cast<llama_dart_speculative *>(argument), 0,
                               nullptr, 0);
      },
      ngram);
  late(
      [](void *) {
        llama_dart_model_load_from_file("missing.gguf",
                                        llama_model_default_params());
      },
      nullptr);
  late(
      [](void *) {
        llama_dart_init_from_model(nullptr, llama_context_default_params());
      },
      nullptr);
  late([](void *) { llama_dart_decode(nullptr, llama_batch{}); }, nullptr);
  late([](void *) { llama_dart_encode(nullptr, llama_batch{}); }, nullptr);
  late([](void *) { llama_dart_batch_ext_init(nullptr); }, nullptr);
  late(
      [](void *) {
        llama_dart_process(nullptr, LLAMA_DART_PROCESS_TYPE_DECODE, nullptr);
      },
      nullptr);
  late([](void *) { llama_dart_process(nullptr, 0, nullptr); }, nullptr);
  late([](void *) { llama_dart_synchronize(nullptr); }, nullptr);
  late([](void *) { llama_dart_sampler_sample(nullptr, nullptr, 0); }, nullptr);
  late(
      [](void *argument) {
        llama_dart_sampler_init_grammar_top_k_p(
            static_cast<llama_sampler *>(argument), 64, 0.95f, 0.0f, 1);
      },
      grammar);
  late(
      [](void *argument) {
        llama_dart_sampler_init_grammar_lazy_top_k_p(
            static_cast<llama_sampler *>(argument), 64, 0.95f, 0.0f, 1);
      },
      grammar);
  late(
      [](void *) {
        llama_dart_sampler_init_reasoning_budget(nullptr, "<think>", "</think>",
                                                 nullptr, 1, false, nullptr,
                                                 nullptr, 0);
      },
      nullptr);
#if LLAMADART_HAS_REASONING_BUDGET_MULTI
  late(
      [](void *) {
        const char *ends[] = {"</think>", "<tool_call>"};
        llama_dart_sampler_init_reasoning_budget_multi(
            nullptr, "<think>", "</think>", nullptr, ends, 2, -1, 1, false,
            nullptr, nullptr, 0);
      },
      nullptr);
#endif
  late([](void *) { llama_dart_state_save_file(nullptr, "", nullptr, 0); },
       nullptr);
  late(
      [](void *) {
        llama_dart_state_load_file(nullptr, "", nullptr, 0, nullptr);
      },
      nullptr);
  late([](void *) { llama_dart_state_seq_get_size_ext(nullptr, 0, 0); },
       nullptr);
  late(
      [](void *) {
        llama_dart_state_seq_get_data_ext(nullptr, nullptr, 0, 0, 0);
      },
      nullptr);
  late(
      [](void *) {
        llama_dart_state_seq_set_data_ext(nullptr, nullptr, 0, 0, 0);
      },
      nullptr);
  late([](void *) { llama_dart_adapter_lora_init(nullptr, ""); }, nullptr);
  late([](void *) { llama_dart_set_control_vectors(nullptr, nullptr, 0, 0, 0); },
       nullptr);
  late(
      [](void *) {
        llama_dart_mtmd_tokenize(nullptr, nullptr, nullptr, nullptr, 0);
      },
      nullptr);
  late([](void *) { llama_dart_mtmd_supports_image_token_budget("", 0, 1); },
       nullptr);
  late([](void *) { llama_dart_mtmd_encode_chunk(nullptr, nullptr); }, nullptr);
  late(
      [](void *) {
        llama_dart_mtmd_helper_eval_chunks(nullptr, nullptr, nullptr, 0, 0, 1,
                                           true, nullptr);
      },
      nullptr);
  late(
      [](void *) {
        llama_dart_mtmd_helper_eval_chunk_single(nullptr, nullptr, nullptr, 0,
                                                 0, 1, true, nullptr);
      },
      nullptr);
  late(
      [](void *) {
        llama_dart_mtmd_helper_decode_image_chunk(nullptr, nullptr, nullptr,
                                                  nullptr, 0, 0, 1, nullptr,
                                                  nullptr, nullptr);
      },
      nullptr);
  late(
      [](void *) {
        llama_dart_ggml_backend_sched_graph_compute(nullptr, nullptr);
      },
      nullptr);

  while (started.load() < launched) {
    sleep_ms(1);
  }
  sleep_ms(300);
  assert(returned.load() == 0);
  assert(grammar_frees.load() == 0);
  llama_sampler_free(grammar);
  assert(grammar_frees.load() == 1);
  assert(recorded() == std::vector<std::string>({"object"}));
  return 0;
}

// C exit() runs teardown on Apple platforms: it waits for the calls in
// flight, frees, and blocks the threads that reach libllamadart afterwards.
// Linux retains owned statics and leaves normal libc exit untouched.
// Hosts stop workers and the managed runtime before C exit.
#if defined(__APPLE__)
const bool kExitFreesObjects = true;
const bool kExitWaitsForCalls = true;
const bool kExitEndsProcess = false;
const bool kExitRefusesLateCalls = false;
#elif defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__)
const bool kExitFreesObjects = false;
const bool kExitWaitsForCalls = false;
const bool kExitEndsProcess = false;
const bool kExitRefusesLateCalls = false;
#else
const bool kExitFreesObjects = false;
const bool kExitWaitsForCalls = false;
const bool kExitEndsProcess = false;
const bool kExitRefusesLateCalls = false;
#endif

// Set by a scenario before the exit that a call may run into.
std::atomic<bool> g_exit_expected{false};

// Whether the calling thread's last call was refused because C exit() had
// passed libllamadart already.
bool refused_by_exit() {
  const char *error = llama_dart_last_error();
  return kExitRefusesLateCalls && g_exit_expected.load() && error != nullptr &&
         strcmp(error, "the process is exiting") == 0;
}

// For an exit handler that a scenario registers before libllamadart registers
// its own, so that it runs after it. Where the exit ends the process for a
// call in flight, the exit never gets this far in such a scenario.
void expect_process_ended(const char *what) {
  if (kExitEndsProcess) {
    fprintf(stderr, "the exit went on under %s\n", what);
    _Exit(EXIT_FAILURE);
  }
}

// Where the backends are modules next to the llama.cpp libraries and not part
// of libllamadart, a scenario that computes has to load one. The CPU backend
// alone keeps the scenarios the same whatever other modules the build has.
void load_backend_modules() {
#if defined(LLAMADART_TEST_CPU_BACKEND)
  assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#endif
}

void init_backends() {
  llama_backend_init();
  load_backend_modules();
}

void expect_freed_at_exit() {
  const std::vector<std::string> expected =
      kExitFreesObjects ? kStageOrder : std::vector<std::string>();
  if (recorded() != expected) {
    fprintf(stderr, "exit teardown freed %zu objects, expected %zu\n",
            recorded().size(), expected.size());
    _Exit(EXIT_FAILURE);
  }
}

int test_exit() {
  // Registered first, so it runs after the teardown registered by tracking.
  assert(atexit(expect_freed_at_exit) == 0);
  track_out_of_stage_order();
  return 0;
}

std::atomic<bool> g_call_ended{false};

void expect_call_ended_at_exit() {
  expect_process_ended("a call in flight");
  if (kExitWaitsForCalls && !g_call_ended.load()) {
    fprintf(stderr, "the exit did not wait for the call in flight\n");
    _Exit(EXIT_FAILURE);
  }
}

// The exit sees a call in flight when objects were only tracked, with no
// creating call: it waits for the call, or on Linux ends the process.
int test_exit_in_flight() {
  // Registered first, so it runs after the teardown registered by tracking.
  assert(atexit(expect_call_ended_at_exit) == 0);
  static char object[] = "object";
  assert(llama_dart_exit_track(object, free_named,
                               LLAMA_DART_EXIT_STAGE_MODEL));
  static std::atomic<bool> started{false};
  std::thread([] {
    llama_dart_exit_call_begin();
    started.store(true);
    sleep_ms(400);
    g_call_ended.store(true);
    llama_dart_exit_call_end();
  }).detach();
  while (!started.load()) {
    sleep_ms(1);
  }
  return 0;
}

char kLateObject[] = "late-object";
llama_dart_speculative *g_created_at_exit = nullptr;

// An earlier host callback still owns normal wrapper cleanup. No Dart VM
// is active here, and no wrapper teardown has begun.
void make_late_calls() {
  assert(llama_dart_exit_tracked_count() == 1);
  g_created_at_exit = make_test_ngram(4, 8);
  assert(g_created_at_exit != nullptr);
  assert(llama_dart_last_error() == nullptr);
  assert(llama_dart_exit_tracked_count() == 2);
  llama_dart_exit_free(g_created_at_exit);
  llama_dart_exit_free(kLateObject);
  assert(llama_dart_exit_tracked_count() == 0);
  assert(recorded() == std::vector<std::string>{"late-object"});
}

int test_exit_late_calls() {
  assert(atexit(make_late_calls) == 0);
  assert(llama_dart_exit_track(kLateObject, free_named,
                               LLAMA_DART_EXIT_STAGE_MODEL));
  return 0;
}

#if defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__)
std::atomic<bool> status_worker_stop{false};
std::thread *status_worker = nullptr;
FILE *status_locked_stream = nullptr;
void status_host_callback() {
  status_worker_stop.store(true);
  status_worker->join();
  printf(";host handler ran");
}
#endif

// Normal C exit preserves its status, earlier callbacks and buffered output.
// A host callback releases a FILE lock held by a marked native worker: an
// unconditional fflush before that callback would hang. This native-only
// compatibility control does not authorize live-Dart-isolate C exit.
int test_exit_status() {
#if defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__)
  int output[2];
  assert(pipe(output) == 0);
  const pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    close(output[0]);
    assert(dup2(output[1], STDOUT_FILENO) >= 0);
    assert(atexit(status_host_callback) == 0);
    static char object[] = "object";
    assert(llama_dart_exit_track(object, free_named,
                                 LLAMA_DART_EXIT_STAGE_MODEL));
    status_locked_stream = tmpfile();
    assert(status_locked_stream != nullptr);
    static std::atomic<bool> started{false};
    status_worker = new std::thread([] {
      llama_dart_exit_call_begin();
      flockfile(status_locked_stream);
      started.store(true);
      while (!status_worker_stop.load()) sleep_ms(1);
      funlockfile(status_locked_stream);
      llama_dart_exit_call_end();
    });
    while (!started.load()) sleep_ms(1);
    printf("flushed at exit");
    exit(37);
  }
  close(output[1]);
  std::string text;
  char buffer[64];
  for (ssize_t count; (count = read(output[0], buffer, sizeof(buffer))) > 0;) {
    text.append(buffer, static_cast<size_t>(count));
  }
  int status = 0;
  assert(waitpid(child, &status, 0) == child);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 37);
  assert(text == "flushed at exit;host handler ran");
#endif
  return 0;
}

#if defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__)
int32_t gpu_test_registrations() {
  const auto get_count = reinterpret_cast<decltype(&llama_dart_test_exit_registrations)>(
      dlsym(RTLD_DEFAULT, "llama_dart_test_exit_registrations"));
  assert(get_count != nullptr);
  return get_count();
}

void set_gpu_test_interval(int32_t ms) {
  const auto set_interval =
      reinterpret_cast<decltype(&llama_dart_test_set_exit_register_interval_ms)>(
          dlsym(RTLD_DEFAULT, "llama_dart_test_set_exit_register_interval_ms"));
  assert(set_interval != nullptr);
  set_interval(ms);
}

void register_test_gpu() {
  static ggml_backend_device device{};
  device.iface.get_name = [](ggml_backend_dev_t) { return "test-gpu"; };
  device.iface.get_description = [](ggml_backend_dev_t) { return "Exit ordering stand-in"; };
  device.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
  ggml_backend_device_register(&device);
}

std::atomic<bool> gpu_worker_started{false};
std::atomic<bool> gpu_worker_ended{false};
int8_t gpu_cancel_flag = 0;

void gpu_driver_handler() {
  if (!gpu_worker_ended.load() || llama_dart_test_exit_in_flight_calls() != 0) {
    fputs("driver teardown started before the guarded call ended\n", stderr);
    _Exit(EXIT_FAILURE);
  }
}

// Outlasts the settle time, which must not stand in for the wait itself.
constexpr int kGpuCallTailMs = 300;

std::atomic<bool> gpu_test_exit_observed{false};
std::atomic<bool> gpu_test_observer_started{false};
std::chrono::steady_clock::time_point gpu_exit_start;

int64_t gpu_exit_elapsed_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - gpu_exit_start).count();
}

bool gpu_exit_refused() {
  const char *error = llama_dart_last_error();
  return error != nullptr && strcmp(error, "the process is exiting") == 0;
}

void start_gpu_exit_observer() {
  gpu_test_observer_started.store(true);
  std::thread([] {
    auto params = llama_model_default_params();
    for (;;) {
      // An invalid owner exercises creator admission without starting a load.
      assert(llama_dart_owner_model_load_from_file(
                 reinterpret_cast<void *>(1), nullptr, params) == nullptr);
      if (gpu_exit_refused()) break;
      sleep_ms(1);
    }
    gpu_test_exit_observed.store(true);
  }).detach();
}

void track_gpu_test_object() {
  static int object;
  assert(llama_dart_exit_track(&object, [](void *) {}, LLAMA_DART_EXIT_STAGE_MODEL));
}

template <typename Child>
int check_gpu_exit(Child &&run_child) {
  int output[2];
  assert(pipe(output) == 0);
  const pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    close(output[0]);
    assert(dup2(output[1], STDOUT_FILENO) >= 0);
    close(output[1]);
    assert(atexit([] { printf(";host handler ran"); }) == 0);
    run_child();
    printf("flushed at exit");
    gpu_exit_start = std::chrono::steady_clock::now();
    exit(37);
  }
  close(output[1]);
  std::string text;
  char buffer[64];
  for (ssize_t count; (count = read(output[0], buffer, sizeof(buffer))) > 0;) {
    text.append(buffer, static_cast<size_t>(count));
  }
  close(output[0]);
  int status = 0;
  assert(waitpid(child, &status, 0) == child);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 37);
  assert(text == "flushed at exit;host handler ran");
  return 0;
}

#endif

std::string g_system_info;

// Uses the static behind llama_print_system_info, which teardown must find
// alive. Only a sanitizer sees a use of it after its destruction.
void free_and_read_system_info(void *) {
  if (g_system_info != llama_print_system_info()) {
    fprintf(stderr, "the system info changed before teardown\n");
    _Exit(EXIT_FAILURE);
  }
}

// A static that libllamadart creates after the first object was tracked is
// also destroyed only after teardown.
int test_late_static() {
  static char reader[] = "reader";
  track_out_of_stage_order();
  assert(llama_dart_exit_track(reader, free_and_read_system_info,
                               LLAMA_DART_EXIT_STAGE_MODEL));
  // Runs before the teardown registered by tracking, and after the destructor
  // of the static created next.
  assert(atexit(expect_freed_at_exit) == 0);
  g_system_info = llama_print_system_info();
  // The reader needs text that lives on the heap for a sanitizer to see a use
  // after the static is gone. There is none where no backend is loaded.
  assert(!kExitFreesObjects || g_system_info.size() > 64);
  return 0;
}

void add_tensor(gguf_context *gguf, ggml_context *ggml, const std::string &name,
                int64_t columns, int64_t rows, bool is_norm) {
  ggml_tensor *tensor =
      rows == 0 ? ggml_new_tensor_1d(ggml, GGML_TYPE_F32, columns)
                : ggml_new_tensor_2d(ggml, GGML_TYPE_F32, columns, rows);
  ggml_set_name(tensor, name.c_str());
  static uint32_t seed = 1;
  float *data = static_cast<float *>(tensor->data);
  for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
    seed = seed * 1664525u + 1013904223u;
    data[i] = is_norm
                  ? 1.0f
                  : (static_cast<float>(seed >> 8) / 16777216.0f - 0.5f) * 0.1f;
  }
  gguf_add_tensor(gguf, tensor);
}

// The text of a token of the model that make_model writes with a vocabulary:
// two lowercase letters, which a grammar can name without escaping.
std::string vocabulary_piece(llama_token token) {
  return {static_cast<char>('a' + token % 26),
          static_cast<char>('a' + token / 26)};
}

// The value that a binding compares a status or count against, spelled as it
// is on the wire and not through the header's enumerator.
const int32_t kExceptionStatus = std::numeric_limits<int32_t>::min();

const llama_token kGrammarToken = 3;
const llama_token kRejectedToken = 4;
const llama_token kSpaceToken = 5;
const llama_token kNewlineToken = 6;

void add_model_vocabulary(
    gguf_context *gguf, uint32_t vocab_size,
    std::initializer_list<vocabulary_piece_override> extra_pieces = {}) {
  std::vector<std::string> pieces = {"<unk>", "<s>", "</s>"};
  std::vector<float> scores(vocab_size, 0.0f);
  std::vector<int32_t> types(vocab_size, LLAMA_TOKEN_TYPE_NORMAL);
  types[0] = LLAMA_TOKEN_TYPE_UNKNOWN;
  types[1] = types[2] = LLAMA_TOKEN_TYPE_CONTROL;
  while (pieces.size() < vocab_size) {
    pieces.push_back(
        vocabulary_piece(static_cast<llama_token>(pieces.size())));
  }
  // The space that the tokenizer puts in front of a text, and the newline
  // that llama.cpp looks up when it loads the vocabulary.
  pieces[kSpaceToken] = "\xe2\x96\x81";
  pieces[kNewlineToken] = "\n";
  pieces[220] = "<think>";
  pieces[221] = "</think>";
  pieces[222] = "<tool_call>";
  types[220] = types[221] = types[222] = LLAMA_TOKEN_TYPE_CONTROL;
  pieces[223] = "<0xE2>";
  types[223] = LLAMA_TOKEN_TYPE_BYTE;
  for (const auto &extra : extra_pieces) {
    pieces.at(extra.id) = extra.piece;
    types.at(extra.id) = extra.type;
  }
  std::vector<const char *> texts;
  for (const std::string &piece : pieces) {
    texts.push_back(piece.c_str());
  }
  gguf_set_val_str(gguf, "tokenizer.ggml.model", "llama");
  gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", texts.data(),
                   texts.size());
  gguf_set_arr_data(gguf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32,
                    scores.data(), scores.size());
  gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,
                    types.data(), types.size());
}

// Writes a two-layer model with random weights: a llama decoder, or a bert
// encoder for llama_encode, which a decoder cannot run. It is large enough to
// load, offload and evaluate, and needs no download. It has no tokenizer
// unless with_vocabulary asks for one, which a grammar sampler needs.
// shared_mtp selects a Gemma4/assistant pair whose draft reads target KV.
int make_model(
    const char *path, bool is_encoder, bool with_vocabulary = false,
    bool mtp_head = false, bool shared_mtp = false,
    std::initializer_list<vocabulary_piece_override> extra_pieces = {},
    uint32_t vocab_size = 256, bool with_tts_template = false) {
  const uint32_t context_length = 512;
  const uint32_t embedding_length = shared_mtp && mtp_head ? 64 : 128;
  const uint32_t feed_forward_length = 256;
  const uint32_t block_count = shared_mtp ? 2 : mtp_head ? 1 : 2;
  const std::string arch = shared_mtp
                               ? mtp_head ? "gemma4-assistant" : "gemma4"
                               : mtp_head ? "qwen35" : is_encoder ? "bert" : "llama";

  gguf_context *gguf = gguf_init_empty();
  const auto set_u32 = [&](const char *key, uint32_t value) {
    gguf_set_val_u32(gguf, (arch + "." + key).c_str(), value);
  };
  gguf_set_val_str(gguf, "general.architecture", arch.c_str());
  gguf_set_val_str(gguf, "general.name", "llamadart exit teardown test");
  if (with_tts_template) {
    gguf_set_val_str(gguf, "tokenizer.chat_template.tts", "{{ messages }}");
  }
  set_u32("context_length", context_length);
  set_u32("embedding_length", embedding_length);
  set_u32("block_count", block_count);
  set_u32("feed_forward_length", feed_forward_length);
  set_u32("attention.head_count", 4);
  set_u32("vocab_size", vocab_size);
  if (shared_mtp) {
    set_u32("attention.head_count_kv", 4);
    set_u32("attention.key_length", 32);
    set_u32("attention.value_length", 32);
    set_u32("attention.key_length_swa", 32);
    set_u32("attention.value_length_swa", 32);
    set_u32("attention.sliding_window", 256);
    const bool pattern[] = {true, false};
    gguf_set_arr_data(gguf, (arch + ".attention.sliding_window_pattern").c_str(),
                      GGUF_TYPE_BOOL, pattern, 2);
    if (mtp_head) {
      set_u32("embedding_length_out", 128);
      set_u32("nextn_predict_layers", 2);
    } else {
      set_u32("embedding_length_per_layer_input", 0);
    }
  } else if (mtp_head) {
    // A component fixture with one dense MTP block and no recurrent trunk.
    set_u32("nextn_predict_layers", 1);
    set_u32("ssm.conv_kernel", 4);
    set_u32("ssm.inner_size", embedding_length);
    set_u32("ssm.state_size", 32);
    set_u32("ssm.time_step_rank", 4);
    set_u32("ssm.group_count", 4);
    const int32_t sections[] = {8, 8, 0, 0};
    gguf_set_arr_data(gguf, "qwen35.rope.dimension_sections", GGUF_TYPE_INT32,
                      sections, 4);
  }
  gguf_set_val_f32(gguf,
                   (arch + (is_encoder ? ".attention.layer_norm_epsilon"
                                       : ".attention.layer_norm_rms_epsilon"))
                       .c_str(),
                   1e-5f);
  if (with_vocabulary) {
    add_model_vocabulary(gguf, vocab_size, extra_pieces);
  } else {
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "no_vocab");
  }
  if (is_encoder) {
    gguf_set_val_u32(gguf, "tokenizer.ggml.token_type_count", 1);
  }

  ggml_init_params params{};
  params.mem_size = 16u * 1024 * 1024;
  ggml_context *ggml = ggml_init(params);
  assert(ggml != nullptr);
  const auto add = [&](const std::string &name, int64_t columns, int64_t rows) {
    add_tensor(gguf, ggml, name + ".weight", columns, rows, rows == 0);
  };
  // A norm with a bias, as bert has them.
  const auto add_norm = [&](const std::string &name) {
    add(name, embedding_length, 0);
    add_tensor(gguf, ggml, name + ".bias", embedding_length, 0, false);
  };
  if (shared_mtp) {
    add("token_embd", embedding_length, vocab_size);
    add("output_norm", embedding_length, 0);
    add("rope_freqs", 16, 0);
    if (mtp_head) {
      add("nextn.post_projection", embedding_length, 128);
      add("nextn.pre_projection", 256, embedding_length);
    }
    for (uint32_t block = 0; block < block_count; ++block) {
      const std::string prefix = "blk." + std::to_string(block) + ".";
      add(prefix + "attn_norm", embedding_length, 0);
      add(prefix + "attn_q", embedding_length, 128);
      add(prefix + "attn_output", 128, embedding_length);
      add(prefix + "attn_q_norm", 32, 0);
      add(prefix + "post_attention_norm", embedding_length, 0);
      if (!mtp_head) {
        add(prefix + "attn_k", embedding_length, 128);
        add(prefix + "attn_v", embedding_length, 128);
        add(prefix + "attn_k_norm", 32, 0);
      } else {
        add(prefix + "layer_output_scale", 1, 0);
      }
      add(prefix + "ffn_norm", embedding_length, 0);
      add(prefix + "post_ffw_norm", embedding_length, 0);
      add(prefix + "ffn_up", embedding_length, feed_forward_length);
      add(prefix + "ffn_gate", embedding_length, feed_forward_length);
      add(prefix + "ffn_down", feed_forward_length, embedding_length);
    }
  } else {
    add("token_embd", embedding_length, vocab_size);
    if (is_encoder) {
      add("position_embd", embedding_length, context_length);
      add_norm("token_embd_norm");
    }
    for (uint32_t block = 0; block < block_count; ++block) {
      const std::string prefix = "blk." + std::to_string(block) + ".";
      add(prefix + "attn_q", embedding_length,
          embedding_length * (mtp_head ? 2 : 1));
      add(prefix + "attn_k", embedding_length, embedding_length);
      add(prefix + "attn_v", embedding_length, embedding_length);
      add(prefix + "attn_output", embedding_length, embedding_length);
      add(prefix + "ffn_up", embedding_length, feed_forward_length);
      add(prefix + "ffn_down", feed_forward_length, embedding_length);
      if (is_encoder) {
        add_norm(prefix + "attn_output_norm");
        add_norm(prefix + "layer_output_norm");
      } else {
        add(prefix + "attn_norm", embedding_length, 0);
        add(prefix + (mtp_head ? "post_attention_norm" : "ffn_norm"),
            embedding_length, 0);
        add(prefix + "ffn_gate", embedding_length, feed_forward_length);
        if (mtp_head) {
          add(prefix + "attn_q_norm", 32, 0);
          add(prefix + "attn_k_norm", 32, 0);
          add(prefix + "nextn.eh_proj", 2 * embedding_length, embedding_length);
          add(prefix + "nextn.enorm", embedding_length, 0);
          add(prefix + "nextn.hnorm", embedding_length, 0);
        }
      }
    }
    if (!is_encoder) {
      add("output_norm", embedding_length, 0);
      add("output", embedding_length, vocab_size);
    }
  }

  const bool written = gguf_write_to_file(gguf, path, false);
  gguf_free(gguf);
  ggml_free(ggml);
  return written ? 0 : 1;
}

int make_speculative_draft_model(const char *path, const std::string &type) {
  constexpr int64_t width = 128;
  constexpr int64_t ff = 256;
  constexpr int64_t vocab = 256;
  constexpr int64_t reduced_vocab = 64;
  constexpr int64_t block_size = 4;
  constexpr int64_t slots = block_size - 1;
  constexpr int64_t rank = 4;
  const bool eagle = type == "draft-eagle3";
  const bool dspark = type == "draft-dspark";
  const bool dflash2 = type == "draft-dflash2";
  const bool lilicorr = type == "draft-lilicorr";
  const bool reduced = !dflash2 && !lilicorr;
  const std::string arch = eagle ? "eagle3" : "dflash";

  auto *gguf = gguf_init_empty();
  auto *ggml = ggml_init({16u * 1024 * 1024, nullptr, false});
  assert(gguf != nullptr && ggml != nullptr);
  gguf_set_val_str(gguf, "general.architecture", arch.c_str());
  gguf_set_val_str(gguf, "general.name", type.c_str());
  const auto set = [&](const std::string &key, uint32_t value) {
    gguf_set_val_u32(gguf, (arch + "." + key).c_str(), value);
  };
  set("context_length", 512);
  set("embedding_length", width);
  set("block_count", 1);
  set("feed_forward_length", ff);
  set("attention.head_count", 4);
  set("vocab_size", vocab);
  gguf_set_val_f32(gguf, (arch + ".attention.layer_norm_rms_epsilon").c_str(),
                   1e-5f);
  const int32_t target_layers[] = {0, 1, 2};
  gguf_set_arr_data(gguf, (arch + ".target_layers").c_str(), GGUF_TYPE_INT32,
                    target_layers, eagle ? 3 : 2);
  if (eagle) {
    set("target_hidden_size", width);
  } else {
    set("block_size", block_size);
    gguf_set_val_u32(gguf, "tokenizer.ggml.mask_token_id", 7);
  }
  add_model_vocabulary(gguf, vocab);

  const auto tensor = [&](const std::string &name, int64_t columns,
                          int64_t rows = 0, int64_t planes = 0,
                          float value = 0.0f) {
    const int64_t dimensions[] = {columns, rows, planes};
    auto *weight = ggml_new_tensor(ggml, GGML_TYPE_F32,
                                   planes ? 3 : rows ? 2 : 1, dimensions);
    ggml_set_name(weight, name.c_str());
    auto *data = static_cast<float *>(weight->data);
    std::fill_n(data, ggml_nelements(weight), value);
    gguf_add_tensor(gguf, weight);
    return data;
  };
  const auto weight = [&](const std::string &name, int64_t columns,
                          int64_t rows = 0) {
    return tensor(name + ".weight", columns, rows, 0, rows == 0 ? 1.0f : 0.0f);
  };
  const auto affine = [&](const std::string &name, int64_t input, int64_t out) {
    weight(name, input, out);
    tensor(name + ".bias", out);
  };

  // Fixed logits keep the natural and suppressed tokens independent of
  // floating-point differences between backends.
  auto *embeddings = weight("token_embd", width, vocab);
  for (int64_t token = 0; token < vocab; ++token) {
    embeddings[token * width] = 1.0f;
  }
  auto *output = weight("output", width, reduced ? reduced_vocab : vocab);
  output[(reduced ? 32 : 2) * width] = 1.0f;
  output[(reduced ? 33 : 3) * width] = 0.5f;
  weight("output_norm", width);
  weight("fc", (eagle ? 3 : 2) * width, width);
  if (reduced) {
    auto *d2t = ggml_new_tensor_1d(ggml, GGML_TYPE_I64, reduced_vocab);
    ggml_set_name(d2t, "d2t");
    auto *mapping = static_cast<int64_t *>(d2t->data);
    for (int64_t i = 0; i < reduced_vocab; ++i) {
      mapping[i] = i < 32 ? i : 160 + i;
    }
    gguf_add_tensor(gguf, d2t);
  }
  weight("blk.0.attn_norm", width);
  if (eagle) {
    weight("blk.0.attn_norm_2", width);
  } else {
    weight("enc.output_norm", width);
    weight("blk.0.attn_q_norm", width / 4);
    weight("blk.0.attn_k_norm", width / 4);
  }
  const int64_t attention_width = eagle ? 2 * width : width;
  weight("blk.0.attn_q", attention_width, width);
  weight("blk.0.attn_k", attention_width, width);
  auto *values = weight("blk.0.attn_v", attention_width, width);
  auto *attention_output = weight("blk.0.attn_output", width, width);
  if (eagle) {
    // EAGLE3's residual comes from the target features, so pass the token
    // embedding through attention to set the sign of the decoder output.
    values[0] = 1.0f;
    attention_output[0] = 1.0f;
  }
  weight("blk.0.ffn_norm", width);
  weight("blk.0.ffn_gate", width, ff);
  weight("blk.0.ffn_up", width, ff);
  weight("blk.0.ffn_down", ff, width);

  if (dspark) {
    weight("markov_w1", rank, vocab);
    weight("markov_w2", rank, reduced_vocab);
  }
  if (dflash2) {
    set("selector_rank", rank);
    set("selector_top_k", 1);
    set("conv_kernel_size", 1);
    set("conv_group_size", width);
    weight("selector_predecessor", rank, vocab);
    weight("selector_successor", rank, vocab);
    weight("selector_hidden", width, rank);
    for (const char *part : {"attn", "ffn"}) {
      const std::string prefix = std::string("blk.0.") + part + "_conv_";
      tensor(prefix + "base", width, 1, 2);
      weight(prefix + "proj", width, 2);
    }
  }
  if (lilicorr) {
    constexpr int64_t hidden = width;
    constexpr int64_t mlp = 32;
    gguf_set_val_u32(gguf, "lilicorr.hidden_size", hidden);
    gguf_set_val_u32(gguf, "lilicorr.candidate_topk", 1);
    gguf_set_val_u32(gguf, "lilicorr.num_heads", 1);
    gguf_set_val_u32(gguf, "lilicorr.num_layers", 1);
    gguf_set_val_u32(gguf, "lilicorr.factor_dim", rank);
    gguf_set_val_u32(gguf, "lilicorr.mlp_hidden_size", mlp);
    gguf_set_val_f32(gguf, "lilicorr.vector_eps", 1e-5f);
    gguf_set_val_f32(gguf, "lilicorr.logit_scale", 1.0f);
    affine("lilicorr.pass_hidden_proj", width, hidden);
    weight("blk.2.ffn_norm", 5);
    tensor("blk.2.ffn_norm.bias", 5);
    affine("blk.2.ffn_up", 5, hidden);
    affine("blk.2.ffn_down", hidden, hidden);
    weight("lilicorr.slot_embedding", hidden, slots);
    weight("lilicorr.rank_embedding", hidden, 1);
    tensor("lilicorr.attention_bias.bias", slots, slots, 1);
    affine("lilicorr.context_proj", width, hidden);
    weight("blk.1.attn_norm", hidden);
    weight("blk.1.ffn_norm", hidden);
    affine("lilicorr.layers.0.attn.in_proj", hidden, 3 * hidden);
    affine("blk.1.attn_output", hidden, hidden);
    affine("blk.1.ffn_up", hidden, mlp);
    affine("blk.1.ffn_down", mlp, hidden);
    weight("lilicorr.output_norm", hidden);
    weight("lilicorr.anchor_norm", hidden);
    affine("lilicorr.factor_input_proj", 3 * hidden, hidden);
    affine("lilicorr.out_head", hidden, rank);
    affine("lilicorr.in_head", hidden, rank);
    affine("lilicorr.anchor_out_head", hidden, rank);
  }

  const bool written = gguf_write_to_file(gguf, path, false);
  gguf_free(gguf);
  ggml_free(ggml);
  return written ? 0 : 1;
}

struct model_options {
  bool tracked = true;
  // Keeps the model and its contexts off every GPU device.
  bool cpu_only = false;
  bool embeddings = false;
  ggml_backend_sched_eval_callback eval_callback = nullptr;
  uint32_t n_ctx = 256;
  uint32_t n_seq_max = 1;
};

struct model_fixture {
  llama_model *model = nullptr;
  llama_context *context = nullptr;
  // Detached exit workers must retain caller-owned prompt storage through exit.
  std::array<llama_token, 32> tokens{};
};
static_assert(std::is_trivially_destructible<model_fixture>::value,
              "Exit fixtures must not release storage used by detached workers");

model_fixture load_model(const char *path, model_options options = {}) {
  init_backends();
  model_fixture fixture;
  auto model_params = llama_model_default_params();
  static ggml_backend_dev_t no_devices[] = {nullptr};
  model_params.n_gpu_layers = options.cpu_only ? 0 : 99;
  model_params.devices = options.cpu_only ? no_devices : nullptr;
  model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
  fixture.model = options.tracked
                      ? llama_dart_model_load_from_file(path, model_params)
                      : llama_model_load_from_file(path, model_params);
  assert(fixture.model != nullptr);
  auto context_params = llama_context_default_params();
  context_params.n_ctx = options.n_ctx;
  context_params.n_seq_max = options.n_seq_max;
  context_params.embeddings = options.embeddings;
  context_params.cb_eval = options.eval_callback;
  fixture.context =
      options.tracked
          ? llama_dart_init_from_model(fixture.model, context_params)
          : llama_init_from_model(fixture.model, context_params);
  assert(fixture.context != nullptr);
  // Token ids that every vocabulary has, so no tokenizer is needed.
  for (llama_token token = 1; token <= 32; ++token) {
    fixture.tokens[static_cast<size_t>(token - 1)] = token;
  }
  return fixture;
}

#if defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__)
struct gpu_eval_fixture {
  llama_context *context = nullptr;
  void (*action)() = nullptr;

  void init(llama_model *model, bool abort_callback = false,
            llama_context *paired = nullptr) {
    auto params = llama_context_default_params();
    params.n_ctx = 128;
    params.n_threads = params.n_threads_batch = 1;
    params.ctx_other = paired;
    params.cb_eval_user_data = this;
    params.cb_eval = [](ggml_tensor *, bool, void *data) {
      auto &fixture = *static_cast<gpu_eval_fixture *>(data);
      if (auto once = std::exchange(fixture.action, nullptr)) once();
      return false;
    };
    if (abort_callback) {
      params.abort_callback = llama_dart_cancel_flag_abort_callback;
      params.abort_callback_data = &gpu_cancel_flag;
    }
    context = llama_dart_init_from_model(model, params);
    assert(context != nullptr);
  }

  int32_t decode() const {
    llama_token token = 3;
    return llama_dart_decode(context, llama_batch_get_one(&token, 1));
  }

  void warm(int count) const {
    for (int i = 0; i < count; ++i) {
      llama_memory_clear(llama_get_memory(context), false);
      assert(decode() == 0);
    }
  }
};

struct gpu_test_models {
  llama_model *gpu_model = nullptr;
  llama_model *cpu_model = nullptr;
  gpu_eval_fixture gpu, second, cpu;

  explicit gpu_test_models(const char *path) {
    init_backends();
    static ggml_backend_dev_t no_devices[] = {nullptr};
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    gpu_model = llama_dart_model_load_from_file(path, params);
    assert(gpu_model != nullptr);
    params.devices = no_devices;
    cpu_model = llama_dart_model_load_from_file(path, params);
    assert(cpu_model != nullptr);
    gpu.init(gpu_model);
    second.init(gpu_model);
    cpu.init(cpu_model, true);
  }
};

gpu_test_models *gpu_models = nullptr;
const char *gpu_model_path = nullptr;
const char *gpu_test_module = nullptr;
std::atomic<bool> gpu_post_call_read{false};
std::atomic<bool> gpu_free_finished{false};
std::thread *gpu_test_worker = nullptr;
static int gpu_free_object;

void assert_refused_work() {
  llama_token token = 3;
  assert(llama_dart_decode(gpu_models->second.context, llama_batch_get_one(&token, 1)) ==
         LLAMA_DART_STATUS_EXCEPTION);
  assert(gpu_exit_refused());
  assert(llama_dart_model_load_from_file(gpu_model_path,
                                        llama_model_default_params()) == nullptr);
  assert(gpu_exit_refused());
}

void hold_gpu_eval_until_exit() {
  gpu_worker_started.store(true);
  while (!llama_dart_cancel_flag_abort_callback(&gpu_cancel_flag)) sleep_ms(1);
  sleep_ms(kGpuCallTailMs);
}

void start_held_gpu_eval() {
  gpu_models->gpu.action = hold_gpu_eval_until_exit;
  std::thread([] {
    llama_memory_clear(llama_get_memory(gpu_models->gpu.context), false);
    assert(gpu_models->gpu.decode() == 0);
    gpu_worker_ended.store(true);
  }).detach();
  while (!gpu_worker_started.load()) sleep_ms(1);
}

void join_gpu_worker() {
  gpu_test_worker->join();
  delete gpu_test_worker;
}

struct gpu_asr_session {
  static constexpr int32_t kRows = 2;
  int32_t rows = 0;
  std::vector<float> embedding;
  std::vector<float> audio;
  llama_dart_asr_stream *stream = nullptr;

  gpu_asr_session() {
    embedding.assign(kRows * llama_model_n_embd_inp(gpu_models->gpu_model), 0.25f);
    audio.assign(llama_dart_asr_stream_step_samples(
                     LLAMA_DART_ASR_STREAM_MODE_PROMPTED_CHUNKS), 0.25f);
    const llama_dart_asr_test_input input{
        this,
        [](void *, const float *, size_t) { return 0; },
        [](void *) { return 0; },
        [](void *data) { return static_cast<gpu_asr_session *>(data)->rows; },
        embedding.data(),
    };
    llama_memory_clear(llama_get_memory(gpu_models->gpu.context), false);
    stream = llama_dart_test_asr_input_stream(&input, gpu_models->gpu.context);
    assert(llama_dart_exit_track(stream, [](void *) {}, LLAMA_DART_EXIT_STAGE_SESSION));
  }

  void push(size_t parts = 1) {
    size_t accepted = 0;
    assert(llama_dart_asr_stream_push(stream, audio.data(), audio.size() / parts, &accepted) ==
           LLAMA_DART_ASR_STREAM_STATUS_OK);
  }

  llama_dart_asr_stream_status step() {
    llama_dart_asr_stream_progress progress{};
    progress.struct_size = sizeof(progress);
    return llama_dart_asr_stream_step(stream, &progress);
  }

  llama_pos last_position() const {
    return llama_memory_seq_pos_max(llama_get_memory(gpu_models->gpu.context), 0);
  }
};

template <typename Call>
void expect_gpu_registration(const char *what, bool expected, Call &&call) {
  const auto before = gpu_test_registrations();
  call();
  if ((gpu_test_registrations() > before) != expected) {
    fprintf(stderr, "%s: registered=%d\n", what, !expected);
    abort();
  }
}

// Each object and each kind of graph keeps its own first uses: a session can
// reach a later graph after many evaluations of an earlier one.
void check_gpu_device_uses() {
  set_gpu_test_interval(60000);
  gpu_asr_session asr;
  // Microphone chunks are shorter than the encoder's window, so most steps
  // only buffer and must not spend its first uses.
  constexpr size_t kParts = 20;
  const auto step_part = [&] {
    asr.push(kParts);
    assert(asr.step() == LLAMA_DART_ASR_STREAM_STATUS_OK);
  };
  expect_gpu_registration("ASR step without audio", false, [&] {
    assert(asr.step() == LLAMA_DART_ASR_STREAM_STATUS_OK);
  });
  expect_gpu_registration("first ASR step", true, step_part);
  expect_gpu_registration("ASR buffering", false, [&] {
    for (int i = 0; i < 40; ++i) step_part();
  });
  expect_gpu_registration("ASR decode", true, [&] {
    asr.rows = asr.kRows;
    step_part();
  });
  gpu_asr_session flushed;
  for (int i = 0; i < 2; ++i) {
    flushed.push(kParts);
    assert(flushed.step() == LLAMA_DART_ASR_STREAM_STATUS_OK);
  }
  assert(llama_dart_asr_stream_finish(flushed.stream) == LLAMA_DART_ASR_STREAM_STATUS_OK);
  expect_gpu_registration("ASR flush", true, [&] {
    assert(flushed.step() == LLAMA_DART_ASR_STREAM_STATUS_OK);
  });

  gpu_asr_session failed;
  failed.push(kParts);
  assert(failed.step() == LLAMA_DART_ASR_STREAM_STATUS_OK);
  failed.rows = -2;
  failed.push(kParts);
  expect_gpu_registration("failed ASR step", true, [&] {
    assert(failed.step() == LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR);
  });

  auto *tts = llama_dart_test_tts_create_streamed_dummy(gpu_models->gpu.context);
  expect_gpu_registration("TTS generation", true, [&] {
    llama_dart_tts_progress progress{};
    progress.struct_size = sizeof(progress);
    assert(llama_dart_tts_step(tts, &progress) == LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR);
  });

  ggml_backend_t backend = llama_dart_ggml_backend_dev_init(
      ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
  auto *scheduler = ggml_backend_sched_new(&backend, nullptr, 1, 16, false, true);
  assert(llama_dart_exit_track(scheduler, [](void *) {}, LLAMA_DART_EXIT_STAGE_SCHEDULER));
  auto *ggml = ggml_init({ggml_tensor_overhead() * 4 + ggml_graph_overhead_custom(16, false),
                          nullptr, true});
  auto *graph = ggml_new_graph_custom(ggml, 16, false);
  auto *value = ggml_new_tensor_1d(ggml, GGML_TYPE_F32, 2);
  ggml_build_forward_expand(graph, ggml_add(ggml, value, value));
  assert(llama_dart_ggml_backend_sched_alloc_graph(scheduler, graph));
  expect_gpu_registration("scheduler", true, [&] {
    assert(llama_dart_ggml_backend_sched_graph_compute(scheduler, graph) ==
           GGML_STATUS_SUCCESS);
  });
  assert(llama_dart_exit_untrack(scheduler));
  ggml_backend_sched_free(scheduler);
  ggml_free(ggml);
  ggml_backend_free(backend);

  static int projector;
  const int8_t cancelled = 1;
  assert(llama_dart_exit_track(&projector, [](void *) {}, LLAMA_DART_EXIT_STAGE_CONTEXT));
  expect_gpu_registration("projector", true, [&] {
    assert(llama_dart_mtmd_encode_chunk_cancellable(
               reinterpret_cast<mtmd_context *>(&projector), nullptr, &cancelled) ==
           LLAMA_DART_MTMD_ENCODE_CANCELLED);
  });

  gpu_models->gpu.warm(20);
  llama_dart_speculative *speculative = nullptr;
  expect_gpu_registration("draft context", true, [&] {
    llama_dart_speculative_params params{};
    params.type_names = "draft-simple";
    params.draft_token_max = 2;
    auto context = llama_context_default_params();
    context.n_ctx = 128;
    speculative = llama_dart_speculative_init(gpu_models->gpu_model, gpu_models->gpu_model,
                                              gpu_models->gpu.context, context, &params);
    assert(speculative != nullptr);
  });
  expect_gpu_registration("refused session", false, [] {
    llama_dart_tts_status tts_status;
    assert(llama_dart_tts_init(nullptr, nullptr, &tts_status) == nullptr);
    llama_dart_asr_stream_status asr_status;
    assert(llama_dart_asr_stream_init(nullptr, nullptr, 0, nullptr, &asr_status) == nullptr);
    assert(llama_dart_speculative_init(nullptr, nullptr, nullptr,
                                       llama_context_default_params(), nullptr) == nullptr);
  });
  llama_token token = 3;
  expect_gpu_registration("draft process", true, [&] {
    assert(llama_dart_speculative_process_batch(speculative, llama_batch_get_one(&token, 1)));
  });
  for (int i = 0; i < 20; ++i)
    assert(llama_dart_speculative_process_batch(speculative, llama_batch_get_one(&token, 1)));
  expect_gpu_registration("draft generation", true, [&] {
    llama_token drafted[2];
    assert(llama_dart_speculative_draft(speculative, 0, 1, token, &token, 1, 2, drafted, 2) >= 0);
  });

  static ggml_backend_dev_t no_devices[] = {nullptr};
  static const llama_model_tensor_buft_override overrides[] = {{nullptr, nullptr}};
  expect_gpu_registration("CPU-only context", false, [] { gpu_models->cpu.warm(1); });
  auto params = llama_model_default_params();
  params.devices = no_devices;
  params.tensor_buft_overrides = overrides;
  auto *overridden = llama_dart_model_load_from_file(gpu_model_path, params);
  assert(overridden != nullptr);
  gpu_eval_fixture on_override;
  on_override.init(overridden);
  expect_gpu_registration("buffer override", true, [&] { on_override.warm(1); });

  gpu_eval_fixture paired;
  paired.init(gpu_models->cpu_model, false, gpu_models->gpu.context);
  expect_gpu_registration("paired context", true, [&] { paired.warm(1); });
}

void check_gpu_sessions_refused(gpu_asr_session &asr, llama_dart_tts *tts) {
  const auto position = asr.last_position();
  assert(position == asr.kRows - 1);
  assert(asr.step() == LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR && gpu_exit_refused());
  assert(asr.last_position() == position);
  assert(llama_dart_asr_stream_reset(asr.stream) ==
         LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR && gpu_exit_refused());
  assert(asr.last_position() == position);

  llama_dart_tts_progress progress{};
  progress.struct_size = sizeof(progress);
  assert(llama_dart_tts_step(tts, &progress) == LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR &&
         gpu_exit_refused());
  assert(*llama_dart_tts_last_error(tts) == '\0');
  assert(llama_dart_tts_reset(tts) == LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR &&
         gpu_exit_refused());
}

void start_exit_reference_probes(llama_context *context) {
  struct reference_probe {
    llama_dart_tts *active = nullptr;
    llama_dart_tts *idle = nullptr;
    std::thread worker;
    bool interruptible = false;
  };
  static reference_probe probes[2];
  static std::atomic<int> entered{0};
  static const int8_t flag = 0;
  assert(atexit([] {
    for (auto &probe : probes) {
      probe.worker.join();
      auto request = llama_dart_tts_request_default();
      assert(llama_dart_tts_start(probe.idle, &request) == LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR);
      assert(gpu_exit_refused());
      assert(!llama_dart_test_tts_has_cancel_flag(probe.idle));
      assert(llama_dart_tts_set_cancel_flag(probe.idle, &flag) == LLAMA_DART_TTS_STATUS_INVALID_STATE);
    }
  }) == 0);
  track_gpu_test_object();
  start_gpu_exit_observer();
  probes[0].interruptible = true;
  for (auto &probe : probes) {
    const auto type = probe.interruptible ? LLAMA_DART_TTS_MODEL_TYPE_QWEN3
                                          : LLAMA_DART_TTS_MODEL_TYPE_CHATTERBOX;
    probe.active = llama_dart_test_tts_create_streamed_dummy(context);
    probe.idle = llama_dart_test_tts_create_streamed_dummy(context);
    assert(llama_dart_tts_reset(probe.idle) == LLAMA_DART_TTS_STATUS_OK);
    assert(llama_dart_test_tts_setup_reference(probe.idle, type,
        [](void *) { return int32_t{0}; }, nullptr) == LLAMA_DART_TTS_STATUS_OK);
    assert(llama_dart_tts_set_cancel_flag(probe.idle, &flag) == LLAMA_DART_TTS_STATUS_OK);
    assert(llama_dart_tts_set_cancel_flag(probe.active, &flag) == LLAMA_DART_TTS_STATUS_OK);
    probe.worker = std::thread([&probe, type] {
      const auto status = llama_dart_test_tts_setup_reference(probe.active, type, [](void *data) {
        const auto &running = *static_cast<reference_probe *>(data);
        ggml_tensor weights{};
        weights.ne[0] = 3000;
        ggml_tensor node{};
        node.flags = GGML_TENSOR_FLAG_COMPUTE;
        node.op = GGML_OP_MUL_MAT;
        node.ne[0] = 1000000;
        node.ne[1] = node.ne[2] = node.ne[3] = 1;
        node.src[0] = &weights;
        node.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 1);
        assert(node.buffer != nullptr);
        assert(llama_dart_tts_eval_callback(&node, true, nullptr) == running.interruptible);
        entered.fetch_add(1);
        while (!gpu_test_exit_observed.load()) sleep_ms(1);
        assert(llama_dart_tts_eval_callback(&node, false, nullptr) == !running.interruptible);
        ggml_backend_buffer_free(node.buffer);
        return int32_t{0};
      }, &probe);
      assert(status == LLAMA_DART_TTS_STATUS_CANCELLED);
      assert(!llama_dart_test_tts_has_cancel_flag(probe.active));
    });
  }
  while (entered.load() != 2) sleep_ms(1);
}

int test_exit_gpu(const std::string &scenario, const char *path, const char *module) {
  return check_gpu_exit([&] {
    llama_dart_set_log_level(3);
    gpu_model_path = path;
    gpu_test_module = module;
    const bool contexts = path != nullptr;
    if (contexts) gpu_models = new gpu_test_models(path);

    if (scenario == "exit-gpu-tts-reference") {
      register_test_gpu();
      start_exit_reference_probes(gpu_models->gpu.context);
      return;
    }

    if (scenario == "exit-gpu-refuses-new-work") {
      assert(atexit([] {
        assert_refused_work();
        llama_dart_exit_free(&gpu_free_object);
        assert(gpu_free_finished.load());
        const auto *vocab = llama_model_get_vocab(gpu_models->gpu_model);
        llama_token tokens[4]{};
        const auto piece = vocabulary_piece(kGrammarToken);
        assert(llama_dart_tokenize(vocab, piece.c_str(), 2, tokens, 4, false, false) == 2);
        assert(tokens[0] == kSpaceToken && tokens[1] == kGrammarToken);
      }) == 0);
    }
    static gpu_asr_session *refused_asr = nullptr;
    static llama_dart_tts *refused_tts = nullptr;
    if (scenario == "exit-gpu-sessions-refused") {
      assert(atexit([] { check_gpu_sessions_refused(*refused_asr, refused_tts); }) == 0);
    }
    if (scenario == "exit-gpu-host-join" ||
        scenario == "exit-gpu-cpu-only-not-delayed" ||
        scenario == "exit-gpu-cpu-only-under-plain" ||
        scenario == "exit-gpu-nested-under-cpu-only-refused") {
      assert(atexit(join_gpu_worker) == 0);
    }

    if (scenario == "exit-no-gpu-not-armed") {
      assert(atexit([] {
        assert(gpu_exit_elapsed_ms() < 500);
        auto *ngram = make_test_ngram(4, 8);
        assert(ngram != nullptr);
        llama_dart_exit_free(ngram);
        assert(gpu_test_registrations() == 0);
      }) == 0);
    } else {
      register_test_gpu();
      if (scenario == "exit-gpu-cpu-only-not-delayed") {
        assert(atexit([] {
          assert(gpu_exit_elapsed_ms() < 500);
          assert(!gpu_worker_ended.load());
        }) == 0);
      } else if (scenario == "exit-gpu-wait-is-bounded") {
        assert(atexit([] {
          assert(gpu_exit_elapsed_ms() < 1500);
          assert(!gpu_worker_ended.load());
        }) == 0);
      } else if (scenario == "exit-gpu-own-call") {
        assert(atexit([] { assert(gpu_exit_elapsed_ms() < 1500); }) == 0);
      } else if (scenario == "exit-gpu-settle") {
        assert(atexit([] {
          gpu_driver_handler();
          assert(gpu_post_call_read.load());
        }) == 0);
      } else if (scenario == "exit-gpu-free-during-settle") {
        assert(atexit([] {
          gpu_driver_handler();
          assert(gpu_free_finished.load());
        }) == 0);
      } else if (scenario == "exit-gpu-nested-under-cpu-only-waits") {
        assert(atexit([] {
          assert(gpu_worker_ended.load());
          assert(gpu_post_call_read.load());
        }) == 0);
      } else if (scenario != "exit-gpu-host-join" && scenario != "exit-gpu-registration-bound" &&
                 scenario != "exit-gpu-device-uses" && scenario != "exit-gpu-sessions-refused") {
        assert(atexit(gpu_driver_handler) == 0);
      }
    }
    track_gpu_test_object();

    if (scenario == "exit-gpu-device-uses") {
      check_gpu_device_uses();
      return;
    }
    if (scenario == "exit-gpu-sessions-refused") {
      refused_asr = new gpu_asr_session();
      refused_asr->rows = refused_asr->kRows;
      refused_asr->push();
      assert(refused_asr->step() == LLAMA_DART_ASR_STREAM_STATUS_OK);
      refused_tts = llama_dart_test_tts_create_streamed_dummy(gpu_models->gpu.context);
      return;
    }

    if (scenario == "exit-gpu-registers-after-create") {
      assert(atexit(gpu_driver_handler) == 0);
      static int second;
      assert(llama_dart_exit_track(&second, [](void *) {}, LLAMA_DART_EXIT_STAGE_MODEL));
    } else if (scenario == "exit-gpu-first-use-after-cpu-evaluations") {
      gpu_models->cpu.warm(20);
      gpu_models->gpu.action = [] { assert(atexit(gpu_driver_handler) == 0); };
      gpu_models->gpu.warm(1);
    } else if (scenario == "exit-gpu-first-use-gpu-first") {
      gpu_models->gpu.action = [] { assert(atexit(gpu_driver_handler) == 0); };
      gpu_models->gpu.warm(1);
      gpu_models->cpu.warm(20);
    } else if (scenario == "exit-gpu-first-use-second-context") {
      gpu_models->gpu.warm(20);
      gpu_models->second.action = [] { assert(atexit(gpu_driver_handler) == 0); };
      gpu_models->second.warm(1);
    } else if (scenario == "exit-gpu-later-first-use") {
      gpu_models->gpu.warm(4);
      gpu_models->gpu.action = [] { assert(atexit(gpu_driver_handler) == 0); };
      gpu_models->gpu.warm(1);
    } else if (scenario == "exit-gpu-registers-after-library-load") {
      gpu_models->gpu.warm(20);
      auto *outside = dlopen(gpu_test_module, RTLD_NOW | RTLD_LOCAL);
      assert(outside != nullptr);
      expect_gpu_registration("load outside a call", true, [] { gpu_models->gpu.warm(1); });
      assert(dlclose(outside) == 0);
      gpu_models->gpu.action = [] {
        assert(gpu_test_module != nullptr);
        assert(dlopen(gpu_test_module, RTLD_NOW | RTLD_LOCAL) != nullptr);
        assert(atexit(gpu_driver_handler) == 0);
      };
      gpu_models->gpu.warm(1);
    } else if (scenario == "exit-gpu-registers-after-interval") {
      gpu_models->gpu.warm(20);
      set_gpu_test_interval(50);
      sleep_ms(60);
      gpu_models->gpu.action = [] { assert(atexit(gpu_driver_handler) == 0); };
      gpu_models->gpu.warm(1);
    } else if (scenario == "exit-gpu-registration-bound") {
      set_gpu_test_interval(60000);
      gpu_models->gpu.warm(16);
      const auto registrations = gpu_test_registrations();
      gpu_models->gpu.warm(200);
      assert(gpu_test_registrations() == registrations);
      gpu_models->cpu.warm(20);
      assert(gpu_test_registrations() == registrations);
      return;
    }

    if (scenario == "exit-gpu-own-call") {
      // The exiting thread never returns to end its own call.
      llama_dart_exit_call_begin();
    } else if (scenario == "exit-gpu-waits-for-call" || scenario == "exit-gpu-default-devices-waits") {
      start_held_gpu_eval();
    } else if (scenario == "exit-gpu-host-join") {
      auto *stream = tmpfile();
      assert(stream != nullptr);
      gpu_models->gpu.action = [] { gpu_worker_started.store(true); };
      gpu_test_worker = new std::thread([stream] {
        flockfile(stream);
        for (;;) {
          const int32_t status = gpu_models->gpu.decode();
          if (status == LLAMA_DART_STATUS_EXCEPTION) {
            assert(gpu_exit_refused());
            break;
          }
          assert(status == 0);
          llama_dart_memory_clear(llama_get_memory(gpu_models->gpu.context), false);
        }
        funlockfile(stream);
        fclose(stream);
      });
      while (!gpu_worker_started.load()) sleep_ms(1);
    } else if (scenario == "exit-gpu-cpu-only-not-delayed" ||
               scenario == "exit-gpu-cpu-only-under-plain") {
      const bool wrapped = scenario == "exit-gpu-cpu-only-under-plain";
      if (wrapped) start_gpu_exit_observer();
      gpu_test_worker = new std::thread([wrapped] {
        if (wrapped) llama_dart_exit_call_begin();
        gpu_models->cpu.action = [] {
          gpu_worker_started.store(true);
          if (gpu_test_observer_started.load()) {
            while (!gpu_test_exit_observed.load()) sleep_ms(1);
          } else {
            sleep_ms(2000);
          }
          assert(!llama_dart_cancel_flag_abort_callback(&gpu_cancel_flag));
        };
        assert(gpu_models->cpu.decode() == 0);
        gpu_worker_ended.store(true);
        if (wrapped) llama_dart_exit_call_end();
      });
      while (!gpu_worker_started.load()) sleep_ms(1);
    } else if (scenario == "exit-gpu-nested-under-cpu-only-waits") {
      start_gpu_exit_observer();
      gpu_models->cpu.action = [] {
        llama_dart_exit_call_begin();
        gpu_worker_started.store(true);
        while (!gpu_test_exit_observed.load()) sleep_ms(1);
        sleep_ms(kGpuCallTailMs);
        gpu_worker_ended.store(true);
        llama_dart_exit_call_end();
        sleep_ms(100);
        gpu_post_call_read.store(true);
        sleep_ms(500);
      };
      std::thread([] { assert(gpu_models->cpu.decode() == 0); }).detach();
      while (!gpu_worker_started.load()) sleep_ms(1);
    } else if (scenario == "exit-gpu-nested-under-cpu-only-refused") {
      gpu_models->gpu.action = [] {
        hold_gpu_eval_until_exit();
        llama_dart_synchronize(gpu_models->second.context);
        assert(llama_dart_last_error() == nullptr);
      };
      gpu_models->cpu.action = [] {
        llama_dart_synchronize(gpu_models->second.context);
        assert(gpu_exit_refused());
      };
      gpu_test_worker = new std::thread([] {
        assert(gpu_models->gpu.decode() == 0);
        gpu_worker_ended.store(true);
        assert(gpu_models->cpu.decode() == 0);
      });
      while (!gpu_worker_started.load()) sleep_ms(1);
    } else if (scenario == "exit-gpu-refuses-new-work") {
      assert(llama_dart_exit_track(&gpu_free_object, [](void *) {
        gpu_free_finished.store(true);
      }, LLAMA_DART_EXIT_STAGE_SESSION));
      gpu_models->gpu.action = hold_gpu_eval_until_exit;
      std::thread([] {
        assert(gpu_models->gpu.decode() == 0);
        assert_refused_work();
        gpu_worker_ended.store(true);
      }).detach();
      while (!gpu_worker_started.load()) sleep_ms(1);
    } else if (scenario == "exit-gpu-wait-is-bounded" || scenario == "exit-no-gpu-not-armed") {
      if (scenario == "exit-gpu-wait-is-bounded") llama_dart_exit_set_wait_ms(200);
      std::thread([] {
        llama_dart_exit_call_begin();
        gpu_worker_started.store(true);
        sleep_ms(2500);
        gpu_worker_ended.store(true);
        llama_dart_exit_call_end();
      }).detach();
      while (!gpu_worker_started.load()) sleep_ms(1);
    } else if (scenario == "exit-gpu-free-during-settle") {
      assert(llama_dart_exit_track(&gpu_free_object, [](void *) {
        sleep_ms(350);
        gpu_free_finished.store(true);
      }, LLAMA_DART_EXIT_STAGE_SESSION));
      start_gpu_exit_observer();
      std::thread([] {
        llama_dart_exit_call_begin();
        gpu_worker_started.store(true);
        while (!gpu_test_exit_observed.load()) sleep_ms(1);
        gpu_worker_ended.store(true);
        llama_dart_exit_call_end();
        sleep_ms(60);
        llama_dart_exit_free(&gpu_free_object);
      }).detach();
      while (!gpu_worker_started.load()) sleep_ms(1);
    } else {
      const bool settle = scenario == "exit-gpu-settle";
      start_gpu_exit_observer();
      std::thread([settle] {
        llama_dart_exit_call_begin();
        gpu_worker_started.store(true);
        while (!gpu_test_exit_observed.load()) sleep_ms(1);
        sleep_ms(kGpuCallTailMs);
        gpu_worker_ended.store(true);
        llama_dart_exit_call_end();
        if (settle) {
          sleep_ms(100);
          gpu_post_call_read.store(true);
        }
      }).detach();
      while (!gpu_worker_started.load()) sleep_ms(1);
    }
  });
}

const char *volatile gpu_exit_phase = "startup";
volatile int gpu_exit_decode_number = 0;
std::atomic<bool> hardware_decode_entered{false};

int test_gpu_hardware_exit(const std::string &scenario, const char *path,
                           const char *module, int load_delay_ms) {
  assert(path != nullptr && module != nullptr);
  assert(atexit([] { fprintf(stderr, "HOST_EXIT_MS=%lld\n",
                            static_cast<long long>(gpu_exit_elapsed_ms())); }) == 0);
  llama_dart_set_log_level(2);
  gpu_exit_phase = "backend-load";
  init_backends();
  auto *backend = ggml_backend_load(module);
  assert(backend != nullptr && ggml_backend_reg_dev_count(backend) > 0);

  auto setup = llama_model_default_params();
  setup.n_gpu_layers = 99;
  static ggml_backend_dev_t no_devices[] = {nullptr};
  if (scenario == "gpu-exit-decoding-cpu-devices") setup.devices = no_devices;
  if (scenario == "gpu-exit-decoding-cpu-layers" || setup.devices) setup.n_gpu_layers = 0;
  gpu_exit_phase = "model-load";
  if (scenario == "gpu-exit-loading") {
    static std::atomic<bool> started{false}, done{false};
    std::thread([path, setup] {
      started.store(true);
      llama_dart_model_load_from_file(path, setup);
      done.store(true);
    }).detach();
    while (!started.load()) sleep_ms(1);
    sleep_ms(load_delay_ms);
    if (done.load()) {
      fputs("PROBE_MISSED_LOAD\n", stderr);
      return 2;
    }
    fputs("PROBE_EXIT_REACHED loading\n", stderr);
    gpu_exit_start = std::chrono::steady_clock::now();
    exit(0);
  }

  auto *model = llama_dart_model_load_from_file(path, setup);
  assert(model != nullptr);
  gpu_exit_phase = "context-create";
  auto config = llama_context_default_params();
  config.n_ctx = 4096;
  config.n_batch = config.n_ubatch = 512;
  config.n_threads = config.n_threads_batch = 2;
  config.cb_eval = [](ggml_tensor *, bool, void *) {
    hardware_decode_entered.store(true);
    return false;
  };
  auto *context = llama_dart_init_from_model(model, config);
  assert(context != nullptr);

  const auto decode = [context](int number, int batch_size) {
    gpu_exit_phase = "decode";
    gpu_exit_decode_number = number;
    std::array<llama_token, 512> tokens;
    tokens.fill(3);
    return llama_dart_decode(context, llama_batch_get_one(tokens.data(), batch_size));
  };

  if (scenario == "gpu-exit-registration-trace") {
    for (int number = 1; number <= 25; ++number)
      assert(decode(number, number == 1 ? 512 : number == 25 ? 96 : 1) == 0);
    gpu_exit_phase = "cleanup";
    llama_dart_exit_free(context);
    llama_dart_exit_free(model);
    return 0;
  }

  if (scenario == "gpu-exit-idle") {
    assert(decode(1, 512) == 0);
  } else {
    const int exit_decode = scenario == "gpu-exit-first-decode" ? 1 : 21;
    static std::atomic<bool> reached_decode{false}, finished_decode{false};
    std::thread([decode, exit_decode] {
      for (int number = 1;; ++number) {
        if (number == exit_decode) {
          hardware_decode_entered.store(false);
          reached_decode.store(true);
        }
        const auto status = decode(number, number == 1 ? 512 : 1);
        if (number == exit_decode) finished_decode.store(true);
        if (status == LLAMA_DART_STATUS_EXCEPTION && gpu_exit_refused()) return;
        assert(status == 0);
      }
    }).detach();
    while (!reached_decode.load() || !hardware_decode_entered.load()) {
      if (finished_decode.load()) break;
      std::this_thread::yield();
    }
    if (!hardware_decode_entered.load() || finished_decode.load()) {
      fputs("PROBE_MISSED_DECODE\n", stderr);
      return 2;
    }
    fprintf(stderr, "PROBE_DECODE_IN_FLIGHT=%d\n", exit_decode);
  }
  fprintf(stderr, "PROBE_EXIT_REACHED %s\n", scenario.c_str());
  gpu_exit_start = std::chrono::steady_clock::now();
  exit(0);
}

int test_exit_gpu_fork_child() {
  register_test_gpu();
  track_gpu_test_object();
  std::atomic<bool> finish{false};
  std::thread worker([&] {
    llama_dart_exit_call_begin();
    gpu_worker_started.store(true);
    while (!finish.load()) sleep_ms(1);
    llama_dart_exit_call_end();
  });
  while (!gpu_worker_started.load()) sleep_ms(1);
  const auto start = std::chrono::steady_clock::now();
  const pid_t child = fork();
  assert(child >= 0);
  if (child == 0) exit(7);
  int status = 0;
  assert(waitpid(child, &status, 0) == child);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 7);
  assert(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(2000));
  finish.store(true);
  worker.join();
  return 0;
}
#endif

int test_model_asr_mrope_refusal(const char *path) {
  model_options options;
  options.cpu_only = true;
  const auto fixture = load_model(path, options);
  const int32_t tracked_before = llama_dart_exit_tracked_count();
  llama_dart_asr_test_projector projector;
  auto *mtmd = llama_dart_test_asr_set_projector(&projector);
  const uint32_t modes = llama_dart_asr_stream_supported_modes();
  llama_dart_asr_stream_info info{};
  info.struct_size = sizeof(info);
  assert(llama_dart_asr_stream_get_info(fixture.context, mtmd, modes, &info) ==
         LLAMA_DART_ASR_STREAM_STATUS_OK);
  assert(info.mode == LLAMA_DART_ASR_STREAM_MODE_TOKEN_DELAY);
  assert(projector.probe_reason.empty());

  projector.mrope = true;
  constexpr const char *reason = "live transcription does not drive M-RoPE decoders";
  assert(llama_dart_asr_stream_get_info(fixture.context, mtmd, modes, &info) ==
         LLAMA_DART_ASR_STREAM_STATUS_UNSUPPORTED);
  assert(projector.probe_reason == reason);

  projector.probe_reason.clear();
  auto status = LLAMA_DART_ASR_STREAM_STATUS_OK;
  assert(llama_dart_asr_stream_init(fixture.context, mtmd, modes, nullptr,
                                    &status) == nullptr);
  assert(status == LLAMA_DART_ASR_STREAM_STATUS_UNSUPPORTED);
  assert(projector.probe_reason == reason);
  assert(llama_dart_exit_tracked_count() == tracked_before);

  llama_dart_test_asr_set_projector(nullptr);
  llama_dart_exit_free(fixture.context);
  llama_dart_exit_free(fixture.model);
  return 0;
}

int test_model_asr_context_size(const char *path) {
  model_options options;
  options.cpu_only = true;
  options.n_ctx = 512;
  options.n_seq_max = 2;
  const auto fixture = load_model(path, options);
  llama_context *ctx = fixture.context;
  llama_set_n_threads(ctx, 1, 1);
  const auto context_tokens = llama_n_ctx_seq(ctx);
  assert(context_tokens < llama_n_ctx(ctx));

  llama_dart_asr_test_projector projector;
  auto *mtmd = llama_dart_test_asr_set_projector(&projector);
  constexpr auto mode = LLAMA_DART_ASR_STREAM_MODE_TOKEN_DELAY;
  llama_dart_asr_stream_info info{};
  info.struct_size = sizeof(info);
  const auto modes = llama_dart_asr_stream_mode_bit(mode);
  assert(llama_dart_asr_stream_get_info(ctx, mtmd, modes, &info) ==
         LLAMA_DART_ASR_STREAM_STATUS_OK);
  assert(info.mode == mode);
  const int64_t prefix_rows = llama_dart_asr_stream_required_batch(
      mode, 0, info.delay_ms / llama_dart_asr_token_delay_row_ms);
  assert(context_tokens > prefix_rows);
  assert(info.max_session_ms ==
         (context_tokens - prefix_rows) * llama_dart_asr_token_delay_row_ms);
  llama_dart_test_asr_set_projector(nullptr);

  struct observations {
    int32_t rows;
    bool decoded = false;
  } observed{static_cast<int32_t>(context_tokens) + 1};
  assert(context_tokens < llama_n_batch(ctx));
  const std::vector<float> embedding(
      observed.rows * llama_model_n_embd_inp(fixture.model), 0.25f);
  const llama_dart_asr_test_input input{
      &observed,
      [](void *, const float *, size_t) { return 0; },
      [](void *) { return 0; },
      [](void *data) { return static_cast<observations *>(data)->rows; },
      embedding.data(),
      false,
      [](void *data) { static_cast<observations *>(data)->decoded = true; },
  };
  auto *stream = llama_dart_test_asr_input_stream(&input, ctx);
  const float sample = 0.25f;
  size_t accepted = 0;
  assert(llama_dart_asr_stream_push(stream, &sample, 1, &accepted) ==
         LLAMA_DART_ASR_STREAM_STATUS_OK);
  assert(accepted == 1);
  llama_dart_asr_stream_progress progress{};
  progress.struct_size = sizeof(progress);
  const auto status = llama_dart_asr_stream_step(stream, &progress);
  assert(!observed.decoded);
  assert(status == LLAMA_DART_ASR_STREAM_STATUS_CONTEXT_FULL);
  assert(progress.state == LLAMA_DART_ASR_STREAM_STATE_FINISHED);
  llama_dart_asr_stream_free(stream);
  llama_dart_exit_free(ctx);
  llama_dart_exit_free(fixture.model);
  return 0;
}

int test_model_asr_step_sync(const char *path) {
  model_options options;
  options.cpu_only = true;
  const auto fixture = load_model(path, options);
  llama_context *ctx = fixture.context;
  llama_set_n_threads(ctx, 1, 1);
  // The performance counters report a floor of one evaluated row.
  static constexpr int32_t rows = 2;
  const std::vector<float> embedding(
      rows * llama_model_n_embd_inp(fixture.model), 0.25f);
  const size_t chunk = llama_dart_asr_stream_step_samples(
      LLAMA_DART_ASR_STREAM_MODE_PROMPTED_CHUNKS);
  const std::vector<float> audio(2 * chunk, 0.25f);

  for (bool throw_after_decode : {false, true}) {
    struct observations {
      llama_context *ctx;
      bool throw_after_decode;
      bool decoded = false;
      bool synchronized = false;
      int32_t prompt_evals_before_sync = 0;
    } observed{ctx, throw_after_decode};
    const llama_dart_asr_test_input input{
        &observed,
        [](void *, const float *, size_t) { return 0; },
        [](void *) { return 0; },
        [](void *) { return rows; },
        embedding.data(),
        false,
        [](void *data) {
          auto &state = *static_cast<observations *>(data);
          assert(llama_dart_test_exit_in_flight_calls() == 1);
          assert(llama_memory_seq_pos_max(llama_get_memory(state.ctx), 0) ==
                 rows - 1);
          state.decoded = true;
          state.prompt_evals_before_sync =
              llama_perf_context(state.ctx).n_p_eval;
          if (state.throw_after_decode) {
            throw std::runtime_error("injected ASR decode exception");
          }
        },
        [](void *data) {
          auto &state = *static_cast<observations *>(data);
          assert(state.decoded && !state.synchronized);
          assert(llama_dart_test_exit_in_flight_calls() == 1);
          assert(llama_perf_context(state.ctx).n_p_eval >
                 state.prompt_evals_before_sync);
          state.synchronized = true;
        },
    };
    auto *stream = llama_dart_test_asr_input_stream(&input, ctx);
    size_t accepted = 0;
    assert(llama_dart_asr_stream_push(stream, audio.data(), audio.size(),
                                      &accepted) == LLAMA_DART_ASR_STREAM_STATUS_OK);
    assert(accepted == audio.size());
    llama_dart_asr_stream_progress progress{};
    progress.struct_size = sizeof(progress);
    const auto status = llama_dart_asr_stream_step(stream, &progress);
    assert(observed.decoded && observed.synchronized);
    assert(llama_dart_test_exit_in_flight_calls() == 0);
    if (throw_after_decode) {
      assert(status == LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR);
      assert(std::strstr(llama_dart_asr_stream_last_error(stream),
                         "injected ASR decode exception") != nullptr);
      assert(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == -1);
      assert(llama_dart_asr_stream_step(stream, &progress) ==
             LLAMA_DART_ASR_STREAM_STATUS_INVALID_STATE);
      assert(progress.state == LLAMA_DART_ASR_STREAM_STATE_FAILED);
      assert(progress.samples_consumed == static_cast<int64_t>(chunk));
      assert(progress.samples_buffered == 0);
    } else {
      assert(status == LLAMA_DART_ASR_STREAM_STATUS_OK);
      assert(progress.tokens_sampled == 1);
    }
    llama_dart_asr_stream_free(stream);
  }
  llama_dart_exit_free(ctx);
  llama_dart_exit_free(fixture.model);
  return 0;
}

int test_model_asr_step_exception_teardown(const char *path) {
  model_options options;
  options.cpu_only = true;
  // Keep the decoder alive so a guard regression can be observed safely.
  options.tracked = false;
  const auto fixture = load_model(path, options);
  llama_context *ctx = fixture.context;
  llama_set_n_threads(ctx, 1, 1);
  static constexpr int32_t rows = 2;
  const std::vector<float> embedding(
      rows * llama_model_n_embd_inp(fixture.model), 0.25f);
  const size_t chunk = llama_dart_asr_stream_step_samples(
      LLAMA_DART_ASR_STREAM_MODE_PROMPTED_CHUNKS);
  const std::vector<float> audio(chunk, 0.25f);

  std::atomic<bool> reporting{false};
  struct step_error : std::runtime_error {
    explicit step_error(std::atomic<bool> &reporting)
        : std::runtime_error("injected ASR decode exception"),
          reporting(reporting) {}

    const char *what() const noexcept override {
      assert(llama_dart_test_exit_in_flight_calls() == 0);
      // The original guard would park on unwind if teardown started earlier.
      reporting.store(true);
      while (!llama_dart_test_exit_teardown_started()) {
        sleep_ms(1);
      }
      return std::runtime_error::what();
    }

    std::atomic<bool> &reporting;
  };
  const llama_dart_asr_test_input input{
      &reporting,
      [](void *, const float *, size_t) { return 0; },
      [](void *) { return 0; },
      [](void *) { return rows; },
      embedding.data(),
      false,
      [](void *data) {
        throw step_error(*static_cast<std::atomic<bool> *>(data));
      },
  };
  auto *stream = llama_dart_test_asr_input_stream(&input, ctx);
  size_t accepted = 0;
  assert(llama_dart_asr_stream_push(stream, audio.data(), audio.size(),
                                    &accepted) == LLAMA_DART_ASR_STREAM_STATUS_OK);
  assert(accepted == audio.size());

  std::atomic<bool> parked{false};
  std::thread([stream, &parked] {
    llama_dart_test_set_exit_park_hook(
        [](void *data) { static_cast<std::atomic<bool> *>(data)->store(true); },
        &parked);
    llama_dart_asr_stream_progress progress{};
    progress.struct_size = sizeof(progress);
    llama_dart_asr_stream_step(stream, &progress);
    fprintf(stderr, "ASR exception barrier returned during teardown\n");
    std::_Exit(EXIT_FAILURE);
  }).detach();
  while (!reporting.load()) {
    sleep_ms(1);
  }
  llama_dart_exit_teardown();
  while (!parked.load()) {
    sleep_ms(1);
  }
  assert(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == rows - 1);
  std::_Exit(EXIT_SUCCESS);
}

llama_dart_diffusion *start_diffusion(llama_context *ctx) {
  auto params = llama_dart_diffusion_params_default();
  params.max_length = 64;
  params.steps = 4;
  params.schedule = LLAMA_DART_DIFFUSION_SCHEDULE_TIMESTEP_BASED;
  const llama_token prompt[] = {20, 21, 22, 23};
  auto *session = llama_dart_diffusion_init(ctx, prompt, 4, &params, nullptr);
  assert(session != nullptr);
  return session;
}

// Teardown frees a session before the context it runs on, and leaves one alone
// whose context it does not track.
int test_model_diffusion_session(const char *path, bool tracked) {
  model_options options;
  options.cpu_only = true;
  options.tracked = tracked;
  const auto fixture = load_model(path, options);
  auto *session = start_diffusion(fixture.context);
  llama_dart_diffusion_progress progress{};
  progress.struct_size = sizeof(progress);
  assert(llama_dart_diffusion_step(session, &progress) ==
         LLAMA_DART_DIFFUSION_STATUS_OK);
  assert(llama_dart_exit_tracked_count() == (tracked ? 3 : 1));
  llama_dart_exit_teardown();
  assert(llama_dart_exit_tracked_count() == (tracked ? 0 : 1));
  assert(llama_dart_internal::live_session_count() == (tracked ? 0u : 1u));
  return 0;
}

int test_model_diffusion_step_wait(const char *path) {
  model_options options;
  options.cpu_only = true;
  const auto fixture = load_model(path, options);
  auto *session = start_diffusion(fixture.context);
  llama_dart_exit_set_wait_ms(20000);

  struct step_state {
    std::atomic<bool> entered{false};
    std::atomic<bool> finished{false};
  } state;
  std::thread([session, &state] {
    llama_dart_diffusion_test_hooks hooks;
    hooks.data = &state;
    hooks.after_decode = [](void *data) {
      auto &state = *static_cast<step_state *>(data);
      assert(llama_dart_test_exit_in_flight_calls() == 1);
      state.entered.store(true);
      while (!llama_dart_test_exit_teardown_started()) {
        sleep_ms(1);
      }
      // Outlast the settle period so it cannot hide a missing call guard.
      sleep_ms(400);
      state.finished.store(true);
    };
    llama_dart_test_diffusion_set_hooks(&hooks);
    llama_dart_diffusion_progress progress{};
    progress.struct_size = sizeof(progress);
    llama_dart_diffusion_step(session, &progress);
    fprintf(stderr, "the step returned after teardown\n");
    std::_Exit(EXIT_FAILURE);
  }).detach();
  while (!state.entered.load()) {
    sleep_ms(1);
  }

  llama_dart_exit_teardown();
  assert(state.finished.load());
  assert(llama_dart_exit_tracked_count() == 0);
  assert(llama_dart_internal::live_session_count() == 0);
  // The worker must stay parked when its guarded step ends during teardown.
  std::_Exit(EXIT_SUCCESS);
}

#if LLAMADART_MTMD_HAS_LFM3A_GEN && LLAMADART_MTMD_HAS_CHATTERBOX && LLAMADART_MTMD_HAS_GEN_VOICES
int test_model_tts_context_info(const char *without_template,
                                const char *with_template) {
  static constexpr uint32_t language = LLAMA_DART_TTS_CAPABILITY_LANGUAGE;
  static constexpr uint32_t voice = LLAMA_DART_TTS_CAPABILITY_VOICE;
  static constexpr uint32_t stream = LLAMA_DART_TTS_CAPABILITY_STREAMING_PCM;
  static constexpr uint32_t speaker =
      LLAMA_DART_TTS_CAPABILITY_SPEAKER_REFERENCE;
  const auto expect_task_capabilities = [](llama_dart_tts *tts,
                                           llama_dart_tts_model_type type,
                                           uint32_t capabilities) {
    auto request = llama_dart_tts_request_default();
    request.text = "hello";
    request.text_length = 5;
    const auto without_conditioning =
        type == LLAMA_DART_TTS_MODEL_TYPE_CHATTERBOX ||
                type == LLAMA_DART_TTS_MODEL_TYPE_KOKORO
            ? LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT
            : LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR;
    assert(llama_dart_tts_start_streaming(tts, &request, nullptr) ==
           ((capabilities & stream) ? without_conditioning
                                    : LLAMA_DART_TTS_STATUS_UNSUPPORTED));
    assert(llama_dart_tts_start_with_voice(tts, &request, "unknown") ==
           ((capabilities & voice) ? LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT
                                   : LLAMA_DART_TTS_STATUS_UNSUPPORTED));

    const unsigned char audio[4] = {};
    auto speaker_request = request;
    speaker_request.speaker_audio = audio;
    speaker_request.speaker_audio_length = sizeof(audio);
    assert(llama_dart_tts_start(tts, &speaker_request) ==
           ((capabilities & speaker) ? LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR
                                     : LLAMA_DART_TTS_STATUS_UNSUPPORTED));

    request.language = "en";
    assert(llama_dart_tts_start(tts, &request) ==
           ((capabilities & language) ? without_conditioning
                                      : LLAMA_DART_TTS_STATUS_UNSUPPORTED));
  };
  const auto check = [&expect_task_capabilities](
                        const char *path, uint32_t n_seq_max,
                        llama_dart_tts_test_projector projector,
                        llama_dart_tts_model_type type, bool supported,
                        uint32_t capabilities) {
    model_options options;
    options.cpu_only = true;
    options.n_seq_max = n_seq_max;
    const auto fixture = load_model(path, options);
    auto *mtmd = llama_dart_test_tts_set_projector(&projector);
    const uint32_t mask = 1u << static_cast<uint32_t>(type);
    llama_dart_tts_info info{};
    info.struct_size = sizeof(info);
    info.capabilities = UINT32_MAX;
    info.sample_rate = -1;
    info.channels = -1;
    const auto status = supported ? LLAMA_DART_TTS_STATUS_OK
                                  : LLAMA_DART_TTS_STATUS_UNSUPPORTED;
    assert(llama_dart_tts_get_info_for_context(fixture.context, mtmd, mask,
                                               &info) == status);
    assert(info.model_type == type);
    assert(info.api_version == LLAMA_DART_TTS_API_VERSION);
    assert(info.capabilities == capabilities);
    assert(info.sample_rate == (supported ? 24000 : 0));
    assert(info.channels == (supported ? 1 : 0));

    llama_dart_tts_status init_status = LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
    assert(llama_dart_tts_init_ext(fixture.context, mtmd, mask, &init_status) ==
           nullptr);
    // Only pairs that pass the context gate reach the stubbed generator.
    assert(init_status == (supported ? LLAMA_DART_TTS_STATUS_UPSTREAM_ERROR
                                     : LLAMA_DART_TTS_STATUS_UNSUPPORTED));
    projector.create_task = true;
    init_status = LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
    auto *tts = llama_dart_tts_init_ext(fixture.context, mtmd, mask, &init_status);
    assert(init_status == status);
    if (supported) {
      assert(tts != nullptr);
      expect_task_capabilities(tts, type, capabilities);
      llama_dart_tts_free(tts);
    } else {
      assert(tts == nullptr);
    }
    llama_dart_test_tts_set_projector(nullptr);
    llama_dart_exit_free(fixture.context);
    llama_dart_exit_free(fixture.model);
  };
  check(without_template, 1, {MTMD_GEN_AUDIO_TYPE_LFM3A, false},
        LLAMA_DART_TTS_MODEL_TYPE_LFM3_AUDIO, false, 0);
  check(with_template, 1, {MTMD_GEN_AUDIO_TYPE_LFM3A, false},
        LLAMA_DART_TTS_MODEL_TYPE_LFM3_AUDIO, true, language | voice | stream);
  check(without_template, 1, {MTMD_GEN_AUDIO_TYPE_CHATTERBOX, true},
        LLAMA_DART_TTS_MODEL_TYPE_CHATTERBOX, false, 0);
  check(without_template, 2, {MTMD_GEN_AUDIO_TYPE_CHATTERBOX, true},
        LLAMA_DART_TTS_MODEL_TYPE_CHATTERBOX, true, language);
  check(without_template, 1, {MTMD_GEN_AUDIO_TYPE_CHATTERBOX, false, true, true},
        LLAMA_DART_TTS_MODEL_TYPE_CHATTERBOX, true, speaker | voice);
#if LLAMADART_MTMD_HAS_KOKORO
  check(without_template, 1, {MTMD_GEN_AUDIO_TYPE_KOKORO, false, true},
        LLAMA_DART_TTS_MODEL_TYPE_KOKORO, true, voice);
  check(with_template, 1, {MTMD_GEN_AUDIO_TYPE_KOKORO, false, true},
        LLAMA_DART_TTS_MODEL_TYPE_KOKORO, true, language | voice);
#endif
#if LLAMADART_MTMD_HAS_VOXCPM2
  check(without_template, 1, {MTMD_GEN_AUDIO_TYPE_VOXCPM2, false},
        LLAMA_DART_TTS_MODEL_TYPE_VOXCPM2, true, stream);
  check(without_template, 1, {MTMD_GEN_AUDIO_TYPE_VOXCPM2, false, false, true},
        LLAMA_DART_TTS_MODEL_TYPE_VOXCPM2, true, speaker | stream);
  check(with_template, 1, {MTMD_GEN_AUDIO_TYPE_VOXCPM2, false, false, true},
        LLAMA_DART_TTS_MODEL_TYPE_VOXCPM2, true, speaker | stream);
#endif
  return 0;
}
#endif

int test_model_audio_embedding_rows(const char *path, bool null_tokens) {
  model_options options;
  options.cpu_only = true;
  options.n_seq_max = 2;
  const auto fixture = load_model(path, options);
  llama_context *ctx = fixture.context;
  llama_set_n_threads(ctx, 1, 1);
  auto *memory = llama_get_memory(ctx);
  const size_t n_vocab =
      llama_vocab_n_tokens(llama_model_get_vocab(fixture.model));
  const size_t width = llama_model_n_embd_inp(fixture.model);
  constexpr int32_t rows = 5;
  constexpr llama_pos n_past = 3;
  llama_seq_id sequence = 1;

  std::vector<float> embd(rows * width);
  uint32_t seed = 1;
  for (float &value : embd) {
    seed = seed * 1664525u + 1013904223u;
    value = static_cast<float>(seed >> 16) / 65536.0f - 0.5f;
  }
  llama_token prefix_tokens[n_past] = {1, 2, 3};
  llama_pos prefix_positions[n_past] = {0, 1, 2};
  int32_t prefix_counts[n_past] = {1, 1, 1};
  llama_seq_id *prefix_sequences[n_past] = {&sequence, &sequence, &sequence};
  const llama_batch prefix{n_past, prefix_tokens, nullptr, prefix_positions,
                           prefix_counts, prefix_sequences, nullptr};
  const auto rewind_to_prefix = [&] {
    llama_memory_clear(memory, true);
    assert(llama_dart_decode(ctx, prefix) == 0);
    assert(llama_memory_seq_pos_max(memory, sequence) == n_past - 1);
  };

  llama_token empty_tokens[rows];
  std::fill_n(empty_tokens, rows, LLAMA_TOKEN_NULL);
  llama_pos positions[rows];
  int32_t counts[rows];
  llama_seq_id *sequences[rows];
  int8_t logits[rows]{};
  for (int32_t i = 0; i < rows; ++i) {
    positions[i] = n_past + i;
    counts[i] = 1;
    sequences[i] = &sequence;
  }
  logits[rows - 1] = 1;
  llama_batch legacy{rows, nullptr, embd.data(), positions, counts, sequences,
                     logits};

  rewind_to_prefix();
  if (null_tokens) {
    assert(llama_dart_decode(ctx, legacy) == 0);
    assert(llama_dart_last_error() == nullptr);
  } else {
    assert(llama_decode(ctx, legacy) == 0);
  }
  const float *reference_logits = llama_get_logits_ith(ctx, -1);
  assert(reference_logits != nullptr && n_vocab > 0);
  const std::vector<float> expected(reference_logits, reference_logits + n_vocab);
  const llama_pos expected_pos = llama_memory_seq_pos_max(memory, sequence);
  assert(expected_pos == n_past + rows - 1);

  rewind_to_prefix();
  if (null_tokens) {
    legacy.token = empty_tokens;
    assert(llama_dart_decode(ctx, legacy) == 0);
    assert(llama_dart_last_error() == nullptr);
  } else {
    assert(llama_dart_test_asr_decode_rows(ctx, sequence, n_past, embd.data(),
                                          rows, false) == 0);
  }
  const float *actual = llama_get_logits_ith(ctx, -1);
  assert(actual != nullptr);
  assert(std::memcmp(expected.data(), actual, n_vocab * sizeof(float)) == 0);
  assert(llama_memory_seq_pos_max(memory, sequence) == expected_pos);
  assert(llama_memory_seq_pos_max(memory, 0) == -1);

  if (!null_tokens) {
    rewind_to_prefix();
    assert(llama_dart_test_asr_decode_rows(ctx, sequence, n_past, embd.data(),
                                          rows, true) == -1);
    assert(llama_memory_seq_pos_max(memory, sequence) == n_past - 1);
  }
  llama_dart_exit_free(ctx);
  llama_dart_exit_free(fixture.model);
  return 0;
}

llama_batch prompt(model_fixture &fixture) {
  return llama_batch_get_one(fixture.tokens.data(),
                             static_cast<int32_t>(fixture.tokens.size()));
}

void clear_memory(model_fixture &fixture) {
  assert(llama_dart_memory_clear(llama_get_memory(fixture.context), true) ||
         refused_by_exit());
}

llama_sampler *greedy_sampler() {
  llama_sampler *sampler =
      llama_sampler_chain_init(llama_sampler_chain_default_params());
  llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
  return sampler;
}

// One generation step as the Dart side runs it: decode, then sample.
llama_token decode_and_sample(model_fixture &fixture, llama_sampler *sampler) {
  clear_memory(fixture);
  const int32_t status = llama_dart_decode(fixture.context, prompt(fixture));
  assert(status == 0 || refused_by_exit());
  // A decode that was refused has left nothing to sample.
  return status == 0 ? llama_dart_sampler_sample(sampler, fixture.context, -1)
                     : 0;
}

// Exits with a loaded model and context that nothing frees.
int test_model_idle(const char *path, bool tracked) {
  model_options options;
  options.tracked = tracked;
  model_fixture fixture = load_model(path, options);
  clear_memory(fixture);
  assert(llama_decode(fixture.context, prompt(fixture)) == 0);
  assert(llama_dart_exit_tracked_count() == (tracked ? 2 : 0));
  return 0;
}

int test_model_dispose(const char *path) {
  llama_sampler *sampler = greedy_sampler();
  for (int i = 0; i < 3; ++i) {
    model_fixture fixture = load_model(path);
    assert(decode_and_sample(fixture, sampler) >= 0);
    assert(llama_dart_exit_tracked_count() == 2);
    llama_dart_exit_free(fixture.context);
    llama_dart_exit_free(fixture.model);
    assert(llama_dart_exit_tracked_count() == 0);
  }
  llama_sampler_free(sampler);
  return 0;
}

// A context counts a decode or encode once its backend has finished it, so a
// synchronize that changes the counts shows that work was still pending.
bool has_pending_work(model_fixture &fixture) {
  const llama_perf_context_data before = llama_perf_context(fixture.context);
  llama_synchronize(fixture.context);
  const llama_perf_context_data after = llama_perf_context(fixture.context);
  return before.n_p_eval != after.n_p_eval || before.n_eval != after.n_eval;
}

// The wrapped decode leaves no backend work for a later, unguarded read.
int test_model_sync(const char *path) {
  model_fixture fixture = load_model(path);
  assert(llama_decode(fixture.context, prompt(fixture)) == 0);
  assert(has_pending_work(fixture));

  clear_memory(fixture);
  assert(llama_dart_decode(fixture.context, prompt(fixture)) == 0);
  assert(!has_pending_work(fixture));

  clear_memory(fixture);
  assert(llama_decode(fixture.context, prompt(fixture)) == 0);
  llama_dart_synchronize(fixture.context);
  assert(!has_pending_work(fixture));
  return 0;
}

// Optional real-vocabulary model check for the v0.6.0 process adapter.
int test_model_speculative_process(const char *path) {
  model_fixture fixture = load_model(path);
  assert(llama_dart_decode(fixture.context, prompt(fixture)) == 0);
  // The real draft context must consume a legacy batch, including the
  // implicit position/sequence fields of llama_batch_get_one(). Merely
  // returning true from the process adapter cannot satisfy this assertion.
  llama_dart_speculative_params spec_params{};
  spec_params.type_names = "draft-simple";
  auto *speculative = llama_dart_speculative_init(
      fixture.model, fixture.model, fixture.context,
      llama_context_default_params(), &spec_params);
  assert(speculative != nullptr);
  auto *draft_context = llama_dart_speculative_get_draft_context(speculative);
  assert(draft_context != nullptr);
  assert(llama_dart_speculative_process_batch(speculative, prompt(fixture)));
  assert(llama_memory_seq_pos_max(llama_get_memory(draft_context), 0) ==
         static_cast<llama_pos>(fixture.tokens.size()) - 1);
  auto next_token = fixture.tokens.back();
  assert(llama_dart_speculative_process_batch(
      speculative, llama_batch_get_one(&next_token, 1)));
  assert(llama_memory_seq_pos_max(llama_get_memory(draft_context), 0) ==
         static_cast<llama_pos>(fixture.tokens.size()));
  llama_dart_speculative_free(speculative);
  return 0;
}

// The wrappers pass their arguments and results through.
int test_model_wrappers(const char *path) {
  model_fixture fixture = load_model(path);
  llama_sampler *sampler = greedy_sampler();
  const llama_token sampled = decode_and_sample(fixture, sampler);
  assert(sampled == llama_sampler_sample(sampler, fixture.context, -1));
  llama_sampler_free(sampler);
  const float first_logit = llama_get_logits_ith(fixture.context, -1)[0];

  const size_t size = llama_dart_state_seq_get_size_ext(fixture.context, 0, 0);
  assert(size == llama_state_seq_get_size_ext(fixture.context, 0, 0));
  assert(size > 0);
  std::vector<uint8_t> state(size);
  assert(llama_dart_state_seq_get_data_ext(fixture.context, state.data(),
                                           state.size(), 0, 0) == size);
  clear_memory(fixture);
  assert(llama_dart_state_seq_set_data_ext(fixture.context, state.data(),
                                           state.size(), 0, 0) == size);

  const std::string state_path = std::string(path) + ".state";
  assert(llama_dart_state_save_file(fixture.context, state_path.c_str(),
                                    fixture.tokens.data(),
                                    fixture.tokens.size()));
  clear_memory(fixture);
  std::vector<llama_token> restored(fixture.tokens.size() + 1);
  size_t restored_count = 0;
  assert(llama_dart_state_load_file(fixture.context, state_path.c_str(),
                                    restored.data(), restored.size(),
                                    &restored_count));
  restored.resize(restored_count);
  assert(std::equal(restored.begin(), restored.end(), fixture.tokens.begin(),
                    fixture.tokens.end()));
  assert(remove(state_path.c_str()) == 0);
  assert(llama_get_logits_ith(fixture.context, -1)[0] == first_logit);

  assert(llama_dart_adapter_lora_init(fixture.model, "missing.gguf") ==
         nullptr);
  return 0;
}

int test_model_session_file_log(const char *path, bool save) {
  namespace ft = gguf_file_test;
  model_options options;
  options.cpu_only = true;
  const auto fixture = load_model(path, options);
  const ft::temp_directory dir("llamadart-session-file-log");
  constexpr const char *private_dir = "private session directory";
  const auto session = (dir.path / private_dir / "missing.state").u8string();
  const auto probe = [&] {
    if (save) {
      assert(!llama_dart_state_save_file(fixture.context, session.c_str(),
                                         fixture.tokens.data(),
                                         fixture.tokens.size()));
    } else {
      std::array<llama_token, 32> restored{};
      size_t count = 0;
      assert(!llama_dart_state_load_file(fixture.context, session.c_str(),
                                         restored.data(), restored.size(),
                                         &count));
    }
  };

  llama_dart_set_log_level(4);
  const auto log = ft::capture_stderr(dir.path / "stderr.log", probe);
  ft::check_private(log, private_dir, save ? "session save" : "session load");
  assert(log.find(save ? "error saving session file:" :
                         "error loading session file:") != std::string::npos);
  assert(log.find("failed to open missing.state:") != std::string::npos);

  llama_dart_exit_free(fixture.context);
  llama_dart_exit_free(fixture.model);
  return 0;
}

int test_graph() {
  init_backends();
  ggml_backend_t backend = llama_dart_ggml_backend_dev_init(
      ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
  assert(backend != nullptr);
  ggml_backend_sched_t sched =
      ggml_backend_sched_new(&backend, nullptr, 1, 16, false, true);
  ggml_init_params params{};
  params.mem_size =
      ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(16, false);
  params.no_alloc = true;
  ggml_context *ggml = ggml_init(params);
  ggml_tensor *left = ggml_new_tensor_1d(ggml, GGML_TYPE_F32, 2);
  ggml_tensor *right = ggml_new_tensor_1d(ggml, GGML_TYPE_F32, 2);
  ggml_tensor *sum = ggml_add(ggml, left, right);
  ggml_cgraph *graph = ggml_new_graph_custom(ggml, 16, false);
  ggml_build_forward_expand(graph, sum);
  assert(llama_dart_ggml_backend_sched_alloc_graph(sched, graph));
  const float left_values[2] = {1.0f, 2.0f};
  const float right_values[2] = {10.0f, 20.0f};
  assert(llama_dart_ggml_backend_tensor_set(left, left_values, 0,
                                            sizeof(left_values)));
  assert(llama_dart_ggml_backend_tensor_set(right, right_values, 0,
                                            sizeof(right_values)));

  assert(llama_dart_ggml_backend_sched_graph_compute(sched, graph) ==
         GGML_STATUS_SUCCESS);
  assert(llama_dart_ggml_backend_sched_synchronize(sched));
  float sum_values[2] = {};
  assert(llama_dart_ggml_backend_tensor_get(sum, sum_values, 0,
                                            sizeof(sum_values)));
  assert(sum_values[0] == 11.0f && sum_values[1] == 22.0f);
  assert(llama_dart_last_error() == nullptr);

  // Weights are allocated on the backend the same way.
  ggml_context *weights = ggml_init(params);
  ggml_tensor *weight = ggml_new_tensor_1d(weights, GGML_TYPE_F32, 2);
  ggml_backend_buffer_t buffer =
      llama_dart_ggml_backend_alloc_ctx_tensors(weights, backend);
  assert(buffer != nullptr);
  assert(llama_dart_ggml_backend_tensor_set(weight, left_values, 0,
                                            sizeof(left_values)));
  assert(llama_dart_ggml_backend_tensor_get(weight, sum_values, 0,
                                            sizeof(sum_values)));
  assert(sum_values[0] == 1.0f && sum_values[1] == 2.0f);
  ggml_backend_buffer_free(buffer);
  ggml_free(weights);

  ggml_backend_sched_free(sched);
  ggml_free(ggml);
  ggml_backend_free(backend);
  return 0;
}

std::mutex g_remaining_mutex;
std::vector<int32_t> g_remaining;

void free_and_count_remaining(void *) {
  const int32_t remaining = llama_dart_exit_tracked_count();
  std::lock_guard<std::mutex> lock(g_remaining_mutex);
  g_remaining.push_back(remaining);
}

// The model, the context and the mtmd context are freed in their stages:
// objects tracked in the stages around them see the right ones still tracked.
int test_model_order(const char *path, const char *mmproj_path) {
  static char scheduler[] = "scheduler";
  static char model_user_early[] = "model-user-early";
  static char model_user_late[] = "model-user-late";
  static char backend[] = "backend";
  const auto track = [](char *object, int32_t stage) {
    assert(llama_dart_exit_track(object, free_and_count_remaining, stage));
  };
  track(scheduler, LLAMA_DART_EXIT_STAGE_SCHEDULER);
  track(model_user_early, LLAMA_DART_EXIT_STAGE_MODEL_USER);
  track(backend, LLAMA_DART_EXIT_STAGE_BACKEND);
  model_fixture fixture = load_model(path);
  int32_t mtmd_count = 0;
  if (mmproj_path != nullptr) {
    const mtmd_context_params params = mtmd_context_params_default();
    assert(llama_dart_mtmd_init_from_file(mmproj_path, fixture.model,
                                          &params) != nullptr);
    mtmd_count = 1;
  }
  track(model_user_late, LLAMA_DART_EXIT_STAGE_MODEL_USER);

  llama_dart_exit_teardown();
  // Within a stage the latest tracked object goes first. The scheduler,
  // tracked before the context, sees everything else; the late model user
  // sees the context gone and the mtmd context still there; the early one
  // sees both gone; the backend, tracked before the model, sees only the
  // model.
  assert(g_remaining ==
         std::vector<int32_t>({5 + mtmd_count, 3 + mtmd_count, 2, 1}));
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
}

llama_dart_speculative *init_ngram_speculative(model_fixture &fixture) {
  llama_dart_speculative_params params{};
  params.type_names = "ngram-mod";
  params.draft_token_max = -1;
  params.draft_token_min = -1;
  params.draft_min_probability = -1.0f;
  params.draft_split_probability = -1.0f;
  params.ngram_token_min = -1;
  return llama_dart_speculative_init(fixture.model, nullptr, fixture.context,
                                     llama_context_default_params(), &params);
}

std::atomic<int> g_embeddings_seen{-1};

#if LLAMADART_CONTEXT_HAS_MOE_CACHE
struct captured_init_log {
  std::mutex mutex;
  std::string text;

  static void append(ggml_log_level, const char *message, void *opaque) {
    auto &log = *static_cast<captured_init_log *>(opaque);
    std::lock_guard<std::mutex> lock(log.mutex);
    log.text += message;
  }

  bool contains(const char *message) {
    std::lock_guard<std::mutex> lock(mutex);
    return text.find(message) != std::string::npos;
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mutex);
    text.clear();
  }
};
#endif

// Observe the actual exported creation paths. The CPU-only negative control
// fails if a nonzero cache budget reaches upstream, without downloading MoE
// weights or inspecting private upstream context layout.
int test_model_draft_moe_cache(const char *path, const char *mtp_path) {
#if LLAMADART_CONTEXT_HAS_MOE_CACHE
  model_options options;
  options.cpu_only = true;
  auto fixture = load_model(path, options);
  const auto tracked_before = llama_dart_exit_tracked_count();
  auto params = llama_context_default_params();
  params.n_ctx = 256;
  params.n_batch = 64;
  params.n_ubatch = 32;
  params.moe_cache_size = 64 * 1024 * 1024;
  captured_init_log log;
  llama_log_set(captured_init_log::append, &log);

  auto *invalid_target = llama_dart_init_from_model(fixture.model, params);
  assert(invalid_target == nullptr);
  assert(log.contains("MoE cache requires a GPU backend"));
  assert(llama_dart_exit_tracked_count() == tracked_before);
  log.clear();

  if (mtp_path != nullptr) {
    auto model_params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    model_params.devices = devices;
    model_params.n_gpu_layers = 0;
    model_params.load_mtp = true;
    auto *draft_model = llama_dart_model_load_from_file(mtp_path, model_params);
    assert(draft_model != nullptr);
    auto *mtp = init_test_mtp(fixture.model, draft_model, fixture.context, params);
    assert(mtp != nullptr);
    auto *draft = llama_dart_speculative_get_draft_context(mtp);
    assert(draft != nullptr);
    assert(llama_n_batch(draft) == params.n_batch);
    assert(llama_n_ubatch(draft) == params.n_ubatch);
    assert(!log.contains("MoE cache requires a GPU backend"));
    llama_dart_speculative_free(mtp);
    llama_dart_exit_free(draft_model);
  } else {
    llama_dart_speculative_params spec_params{};
    spec_params.type_names = "draft-simple";
    auto *speculative = llama_dart_speculative_init(
        fixture.model, fixture.model, fixture.context, params, &spec_params);
    assert(speculative != nullptr);
    auto *draft = llama_dart_speculative_get_draft_context(speculative);
    assert(draft != nullptr);
    assert(llama_n_batch(draft) == params.n_batch);
    assert(llama_n_ubatch(draft) == params.n_ubatch);
    assert(!log.contains("MoE cache requires a GPU backend"));
    llama_dart_speculative_free(speculative);
  }
  assert(params.moe_cache_size == 64 * 1024 * 1024);
  assert(llama_dart_exit_tracked_count() == tracked_before);
  // The target remains usable after draft creation or rejection.
  assert(llama_dart_decode(fixture.context, prompt(fixture)) == 0);
  llama_dart_set_log_level(3);
  llama_dart_exit_free(fixture.context);
  llama_dart_exit_free(fixture.model);
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
#else
  (void)path;
  (void)mtp_path;
  return 77;
#endif
}

// The last token's embedding when the context extracts embeddings, else its
// logits.
std::vector<float> decode_last_output(model_fixture &fixture, bool embeddings) {
  llama_memory_clear(llama_get_memory(fixture.context), true);
  assert(llama_decode(fixture.context, prompt(fixture)) == 0);
  assert((llama_get_embeddings(fixture.context) != nullptr) == embeddings);
  const float *values = embeddings
                            ? llama_get_embeddings_ith(fixture.context, -1)
                            : llama_get_logits_ith(fixture.context, -1);
  assert(values != nullptr);
  const int32_t width =
      embeddings ? llama_model_n_embd(fixture.model)
                 : llama_vocab_n_tokens(llama_model_get_vocab(fixture.model));
  return std::vector<float>(values, values + width);
}

// Direct upstream calls isolate extraction-mode changes from speculative
// handles and wrapper teardown. Re-reserving only pooled contexts is unsafe:
// with pooling NONE the toggle reorders the graph's leafs without changing
// their count, so ggml-alloc would reuse the other mode's assignments. A
// context created in either mode must match one created in the mode it is
// switched to.
int test_model_embedding_toggle(const char *path) {
  model_options options;
  options.tracked = false;
  options.cpu_only = true;
  std::vector<float> expected[2];
  for (const bool embeddings : {false, true}) {
    options.embeddings = embeddings;
    auto reference = load_model(path, options);
    expected[embeddings] = decode_last_output(reference, embeddings);
    llama_free(reference.context);
    llama_model_free(reference.model);
  }
  for (const bool created : {false, true}) {
    options.embeddings = created;
    auto fixture = load_model(path, options);
    for (int pass = 0; pass < 2; ++pass) {
      for (const bool embeddings : {!created, created}) {
        llama_set_embeddings(fixture.context, embeddings);
        assert(decode_last_output(fixture, embeddings) == expected[embeddings]);
      }
    }
    llama_free(fixture.context);
    llama_model_free(fixture.model);
  }
  return 0;
}

// Freeing speculative state turns the embeddings of its context off again,
// and a decode then leaves no embeddings.
void free_and_decode_embeddings(void *object) {
  model_fixture &fixture = *static_cast<model_fixture *>(object);
  assert(llama_decode(fixture.context, prompt(fixture)) == 0);
  g_embeddings_seen.store(llama_get_embeddings(fixture.context) != nullptr ? 1
                                                                           : 0);
}

// Speculative state is tracked, and teardown frees it before its context.
int test_model_session(const char *path) {
  static model_fixture fixture;
  fixture = load_model(path);
  assert(init_ngram_speculative(fixture) != nullptr);
  assert(llama_dart_exit_tracked_count() == 3);

  llama_set_embeddings(fixture.context, true);
  free_and_decode_embeddings(&fixture);
  assert(g_embeddings_seen.load() == 1);
  clear_memory(fixture);
  // Freed after the speculative state and before the context.
  assert(llama_dart_exit_track(&fixture, free_and_decode_embeddings,
                               LLAMA_DART_EXIT_STAGE_SCHEDULER));

  llama_dart_exit_teardown();
  assert(g_embeddings_seen.load() == 0);
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
}

struct freed_objects {
  llama_dart_speculative *ngram = nullptr;
  llama_dart_speculative *speculative = nullptr;
  llama_context *context = nullptr;
  mtmd_context *mtmd = nullptr;
  bool ngram_freed = false;
  bool speculative_freed = false;
  bool context_freed = false;
  bool mtmd_freed = false;
};

freed_objects g_freed;

void free_and_check_ngram(void *) {
  g_freed.ngram_freed = is_freed(g_freed.ngram);
}

void free_and_check_speculative(void *) {
  g_freed.speculative_freed = is_freed(g_freed.speculative);
}

void free_and_check_context(void *) {
  g_freed.context_freed = is_freed(g_freed.context);
}

void free_and_check_mtmd(void *) {
  g_freed.mtmd_freed = g_freed.mtmd == nullptr || is_freed(g_freed.mtmd);
}

// Teardown frees the tracked objects themselves. Without Metal nothing else
// shows it: leaving them allocated is then harmless at exit.
int test_model_freed(const char *path, const char *mmproj_path) {
  if (!kSeesFreedBlocks) {
    fprintf(stderr, "skipped: this build cannot tell a freed block\n");
    return 0;
  }
  static char after_ngram[] = "after-ngram";
  static char after_speculative[] = "after-speculative";
  static char after_context[] = "after-context";
  static char after_mtmd[] = "after-mtmd";
  const auto track = [](char *object, void (*check)(void *), int32_t stage) {
    assert(llama_dart_exit_track(object, check, stage));
  };
  // Each check is tracked so that teardown reaches it right after the object
  // it looks at, before anything can allocate the same block again: within a
  // stage the latest tracked object goes first.
  model_fixture fixture = load_model(path);
  g_freed.context = fixture.context;
  g_freed.speculative = init_ngram_speculative(fixture);
  assert(g_freed.speculative != nullptr);
  track(after_ngram, free_and_check_ngram, LLAMA_DART_EXIT_STAGE_SESSION);
  g_freed.ngram = make_test_ngram(4, 8);
  assert(g_freed.ngram != nullptr);
  track(after_speculative, free_and_check_speculative,
        LLAMA_DART_EXIT_STAGE_SCHEDULER);
  if (mmproj_path != nullptr) {
    const mtmd_context_params params = mtmd_context_params_default();
    g_freed.mtmd =
        llama_dart_mtmd_init_from_file(mmproj_path, fixture.model, &params);
    assert(g_freed.mtmd != nullptr && !is_freed(g_freed.mtmd));
  }
  track(after_context, free_and_check_context,
        LLAMA_DART_EXIT_STAGE_MODEL_USER);
  track(after_mtmd, free_and_check_mtmd, LLAMA_DART_EXIT_STAGE_BACKEND);
  assert(!is_freed(g_freed.ngram) && !is_freed(g_freed.speculative));
  assert(!is_freed(fixture.context) && !is_freed(fixture.model));

  llama_dart_exit_teardown();
  assert(is_freed(fixture.model));
  assert(g_freed.ngram_freed);
  assert(g_freed.speculative_freed);
  assert(g_freed.context_freed);
  assert(g_freed.mtmd_freed);
  return 0;
}

// Teardown leaves speculative state alone over a context that an existing
// caller created with the upstream function and may be decoding on. With
// nothing else to free, it does not wait for calls in flight either.
int test_model_session_untracked(const char *path) {
  model_options options;
  options.tracked = false;
  // Metal aborts at exit over a model that is left loaded.
  options.cpu_only = true;
  model_fixture fixture = load_model(path, options);
  assert(init_ngram_speculative(fixture) != nullptr);
  assert(llama_dart_exit_tracked_count() == 1);

  std::thread([] { llama_dart_exit_call_begin(); }).join();
  llama_dart_exit_set_wait_ms(30000);
  const auto started = std::chrono::steady_clock::now();
  llama_dart_exit_teardown();
  assert(elapsed_ms(started) < 5000);
  assert(llama_dart_exit_tracked_count() == 1);
  return 0;
}

std::atomic<bool> g_hold_evaluation{false};
std::atomic<bool> g_evaluation_held{false};
std::atomic<bool> g_release_evaluation{false};
std::atomic<bool> g_released_before_teardown{false};
std::atomic<int64_t> g_last_beat_ms{0};

// A thread outside any call in flight blocks in libllamadart once teardown
// has begun, so this beat stops when teardown starts to wait.
void beat_until_teardown() {
  static char untracked[] = "untracked";
  for (;;) {
    g_last_beat_ms.store(now_ms());
    llama_dart_exit_untrack(untracked);
    sleep_ms(1);
  }
}

void start_beat() {
  std::thread(beat_until_teardown).detach();
  while (g_last_beat_ms.load() == 0) {
    sleep_ms(1);
  }
}

// Releases the held evaluation once teardown is waiting for it, and gives up
// after ten seconds.
void release_when_teardown_waits() {
  const int64_t started = now_ms();
  while (now_ms() - g_last_beat_ms.load() < 200) {
    if (now_ms() - started > 10000) {
      g_released_before_teardown.store(true);
      break;
    }
    sleep_ms(1);
  }
  g_release_evaluation.store(true);
}

#if defined(__APPLE__)
std::atomic<bool> g_reasoning_init_held{false};
std::atomic<bool> g_reasoning_init_resumed{false};

void hold_reasoning_init() {
  g_reasoning_init_held.store(true);
  // Wait past the registry's 250 ms settle period so it cannot mask an
  // uncounted call.
  while (now_ms() - g_last_beat_ms.load() < 500) {
    sleep_ms(1);
  }
  g_reasoning_init_resumed.store(true);
}

void free_reasoning_model(void *object) {
  if (!g_reasoning_init_resumed.load()) {
    fprintf(stderr, "exit freed the model during reasoning sampler init\n");
    _Exit(EXIT_FAILURE);
  }
  llama_model_free(static_cast<llama_model *>(object));
}

int test_reasoning_budget_exit_wait(const char *path,
                                    [[maybe_unused]] bool multi) {
  // Registered first so it sees the registry after automatic teardown.
  assert(atexit([] { assert(llama_dart_exit_tracked_count() == 0); }) == 0);
  init_backends();
  auto params = llama_model_default_params();
  static ggml_backend_dev_t no_devices[] = {nullptr};
  params.devices = no_devices;
  params.n_gpu_layers = 0;
  params.vocab_only = true;
  auto *model = llama_model_load_from_file(path, params);
  assert(model != nullptr);
  assert(llama_dart_exit_track(model, free_reasoning_model,
                               LLAMA_DART_EXIT_STAGE_MODEL));
  const auto *vocab = llama_model_get_vocab(model);

  start_beat();
  llama_dart_test_set_reasoning_budget_init_hook(hold_reasoning_init);
  std::thread([=] {
    llama_sampler *sampler = nullptr;
#if LLAMADART_HAS_REASONING_BUDGET_MULTI
    if (multi) {
      const char *ends[] = {"</think>", "<tool_call>"};
      sampler = llama_dart_sampler_init_reasoning_budget_multi(
          vocab, "<think>", "</think>", nullptr, ends, 2, -1, 1, false, nullptr,
          nullptr, 0);
    } else
#endif
    {
      sampler = llama_dart_sampler_init_reasoning_budget(
          vocab, "<think>", "</think>", nullptr, 1, false, nullptr, nullptr, 0);
    }
    if (sampler == nullptr) {
      fprintf(stderr, "%s returned null before the exit-teardown checkpoint\n",
              multi ? "llama_dart_sampler_init_reasoning_budget_multi"
                    : "llama_dart_sampler_init_reasoning_budget");
      _Exit(EXIT_FAILURE);
    }
    llama_sampler_free(sampler);
  }).detach();
  while (!g_reasoning_init_held.load()) {
    sleep_ms(1);
  }
  std::exit(EXIT_SUCCESS);
}
#endif

// Holds the evaluation that calls it until it is released.
bool hold_evaluation(ggml_tensor *, bool, void *) {
  if (g_hold_evaluation.load()) {
    g_evaluation_held.store(true);
    while (!g_release_evaluation.load()) {
      sleep_ms(1);
    }
  }
  return false;
}

void fail_on_pending_work(void *object) {
  if (has_pending_work(*static_cast<model_fixture *>(object))) {
    fprintf(stderr,
            "teardown found no call in flight while the backend had work\n");
    _Exit(EXIT_FAILURE);
  }
}

// The backend wait of a wrapped evaluation is part of its call in flight: an
// evaluation that is still computing when teardown begins has left no work
// pending by the time teardown sees no call in flight and frees.
int test_evaluation_wait(const char *path, void (*evaluate)(model_fixture &),
                         bool embeddings) {
  static model_fixture fixture;
  static void (*held_evaluate)(model_fixture &) = nullptr;
  model_options options;
  options.embeddings = embeddings;
  options.eval_callback = hold_evaluation;
  fixture = load_model(path, options);
  // The first evaluation of a context is counted before it is computed.
  evaluate(fixture);
  assert(!has_pending_work(fixture));
  clear_memory(fixture);

  // The session stage is freed first, as soon as no call is in flight.
  assert(llama_dart_exit_track(&fixture, fail_on_pending_work,
                               LLAMA_DART_EXIT_STAGE_SESSION));
  llama_dart_exit_set_wait_ms(30000);
  held_evaluate = evaluate;
  g_hold_evaluation.store(true);
  std::thread([] { held_evaluate(fixture); }).detach();
  while (!g_evaluation_held.load()) {
    sleep_ms(1);
  }
  start_beat();
  std::thread(release_when_teardown_waits).detach();
  llama_dart_exit_teardown();
  assert(g_release_evaluation.load());
  assert(!g_released_before_teardown.load());
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
}

void decode_prompt(model_fixture &fixture) {
  assert(llama_dart_decode(fixture.context, prompt(fixture)) == 0);
}

auto extended_prompt(model_fixture &fixture) {
  std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
      llama_dart_batch_ext_init(fixture.context), llama_batch_ext_free);
  assert(batch != nullptr);
  for (size_t i = 0; i < fixture.tokens.size(); ++i) {
    const auto index =
        llama_batch_ext_add_token(batch.get(), 0, fixture.tokens[i]);
    const llama_pos position = static_cast<llama_pos>(i);
    assert(index == static_cast<int32_t>(i));
    assert(llama_batch_ext_set_pos(batch.get(), index, &position));
    assert(llama_batch_ext_set_output_logits(batch.get(), index, true));
  }
  return batch;
}

void process_prompt(model_fixture &fixture) {
  auto batch = extended_prompt(fixture);
  assert(llama_dart_process(fixture.context, LLAMA_PROCESS_TYPE_DECODE,
                            batch.get()) == 0);
}

// Independent upstream reference proves result/status forwarding and that
// the wrapper has drained backend work before the caller reads outputs.
int test_model_process(const char *path) {
  auto fixture = load_model(path);
  auto batch = extended_prompt(fixture);
  assert(llama_process(fixture.context, LLAMA_PROCESS_TYPE_DECODE,
                       batch.get()) == 0);
  llama_synchronize(fixture.context);
  const auto width = llama_vocab_n_tokens(llama_model_get_vocab(fixture.model));
  const auto *logits = llama_get_logits_ith(fixture.context, -1);
  const std::vector<float> expected(logits, logits + width);
  clear_memory(fixture);
  assert(llama_dart_process(fixture.context, LLAMA_PROCESS_TYPE_DECODE,
                            batch.get()) == 0);
  assert(!has_pending_work(fixture));
  logits = llama_get_logits_ith(fixture.context, -1);
  assert(std::vector<float>(logits, logits + width) == expected);

  // Empty batches are rejected by upstream, without a caught exception.
  llama_batch_ext_clear(batch.get());
  const auto status =
      llama_process(fixture.context, LLAMA_PROCESS_TYPE_DECODE, batch.get());
  assert(status != 0 && status != LLAMA_DART_STATUS_EXCEPTION);
  assert(llama_dart_process(fixture.context, LLAMA_PROCESS_TYPE_DECODE,
                            batch.get()) == status);
  assert(llama_dart_last_error() == nullptr);
  // Unsupported types never dereference these deliberately null arguments.
  for (auto type :
       {LLAMA_PROCESS_TYPE_ENCODE, static_cast<llama_process_type>(99)}) {
    assert(llama_dart_process(nullptr, type, nullptr) ==
           LLAMA_DART_PROCESS_STATUS_UNSUPPORTED_TYPE);
    assert(llama_dart_last_error() == nullptr);
  }
  assert(llama_dart_exit_tracked_count() == 2); // batch is caller-owned
  return 0;
}

void encode_prompt(model_fixture &fixture) {
  assert(llama_dart_encode(fixture.context, prompt(fixture)) == 0);
}

// Evaluates a text chunk, which needs no mtmd context.
void eval_text_chunk(model_fixture &fixture) {
  mtmd_input_chunks *chunks = mtmd_test_create_input_chunks();
  const mtmd_input_chunk *text = mtmd_input_chunks_get(chunks, 0);
  assert(mtmd_input_chunk_get_type(text) == MTMD_INPUT_CHUNK_TYPE_TEXT);
  llama_pos position = 0;
  assert(llama_dart_mtmd_helper_eval_chunk_single(
             nullptr, fixture.context, text, 0, 0, 16, true, &position) == 0);
  assert(position == 5);
  mtmd_input_chunks_free(chunks);
}

std::atomic<bool> g_exiting{false};

// Runs generation steps until the process is gone. The step that sees the exit
// starts late, when the exit has already reached libllamadart's statics.
void generate_until_exit(model_fixture &fixture) {
  llama_sampler *sampler = greedy_sampler();
  for (;;) {
    llama_dart_exit_call_begin();
    if (g_exiting.load()) {
      sleep_ms(300);
    }
    assert(decode_and_sample(fixture, sampler) >= 0);
    llama_dart_exit_call_end();
  }
}

int exit_while_generating(model_fixture &fixture) {
  static model_fixture *generating = nullptr;
  static std::atomic<int> steps{0};
  generating = &fixture;
  std::thread([] {
    llama_sampler *sampler = greedy_sampler();
    for (int i = 0; i < 3; ++i) {
      assert(decode_and_sample(*generating, sampler) >= 0);
      steps.fetch_add(1);
    }
    llama_sampler_free(sampler);
    steps.fetch_add(1);
    generate_until_exit(*generating);
  }).detach();
  while (steps.load() < 4) {
    sleep_ms(1);
  }
  g_exit_expected.store(true);
  g_exiting.store(true);
  return 0;
}

// Exits while another thread is generating.
int test_model_decode(const char *path) {
  static model_fixture fixture;
  fixture = load_model(path);
  return exit_while_generating(fixture);
}

std::atomic<int> g_computed_after_release{0};

// Holds the evaluation and, once it is released, has each tensor computed on
// its own so that the ones computed from then on can be counted.
bool hold_then_count_evaluation(ggml_tensor *tensor, bool ask, void *data) {
  if (!ask) {
    g_computed_after_release.fetch_add(1);
    return true;
  }
  hold_evaluation(tensor, ask, data);
  return g_release_evaluation.load();
}

void finish_held_evaluation_at_exit() {
  g_release_evaluation.store(true);
  const int64_t started = now_ms();
  while (g_computed_after_release.load() < 16) {
    if (now_ms() - started > 10000) {
      fprintf(stderr, "the held decode did not go on during the exit\n");
      _Exit(EXIT_FAILURE);
    }
    sleep_ms(1);
  }
}

// Exits while another thread is inside a decode that is not a call in
// flight, so that the exit goes on under it. On Linux no library of the
// bundle registers static destructors, so the decode computes on, with the
// statics the model load created, after the exit has run its handlers.
int test_model_unguarded_decode(const char *path) {
  // Registered first, so it runs after the handler of libllamadart and after
  // the destructors of the statics that the load creates, where those are
  // registered.
  assert(atexit(finish_held_evaluation_at_exit) == 0);
  static model_fixture fixture;
  model_options options;
  options.eval_callback = hold_then_count_evaluation;
  fixture = load_model(path, options);
  decode_prompt(fixture);
  clear_memory(fixture);
  g_hold_evaluation.store(true);
  std::thread([] {
    assert(llama_decode(fixture.context, prompt(fixture)) == 0);
  }).detach();
  while (!g_evaluation_held.load()) {
    sleep_ms(1);
  }
  return 0;
}

std::atomic<int64_t> g_returned_from_main_ms{0};

void expect_exit_took_no_time() {
  const int64_t took = now_ms() - g_returned_from_main_ms.load();
  if (took > 100) {
    fprintf(stderr, "the exit took %lld ms with no call in flight\n",
            static_cast<long long>(took));
    _Exit(EXIT_FAILURE);
  }
}

// On Linux an exit with no call in flight takes no time in libllamadart,
// also right after a guarded call returned: a Dart VM aborts when its
// isolates run while exit() takes its time.
int test_model_exit_idle(const char *path) {
  // Registered first, so it runs after the handler of libllamadart.
  assert(atexit(expect_exit_took_no_time) == 0);
  static model_fixture fixture;
  fixture = load_model(path);
  llama_sampler *sampler = greedy_sampler();
  assert(decode_and_sample(fixture, sampler) >= 0);
  llama_sampler_free(sampler);
  g_returned_from_main_ms.store(now_ms());
  return 0;
}

std::atomic<bool> g_worker_stop{false};
std::atomic<bool> g_worker_done{false};

// Requests worker shutdown and waits for its native cleanup to complete.
void stop_and_join_worker() {
  g_worker_stop.store(true);
  const int64_t started = now_ms();
  while (!g_worker_done.load()) {
    if (now_ms() - started > 10000) {
      fprintf(stderr, "the worker did not come back during the exit\n");
      _Exit(EXIT_FAILURE);
    }
    sleep_ms(1);
  }
}

// Linux joins the worker before C exit. Other platforms retain their host
// exit-handler compatibility coverage, with the fixture alive during the join.
int test_model_exit_join_idle(const char *path) {
  static model_fixture fixture;
#if !defined(__linux__) || defined(__ANDROID__)
  // Before loading libllamadart, but after the fixture's destructor registration.
  assert(atexit(stop_and_join_worker) == 0);
#endif
  fixture = load_model(path);
  std::thread worker([] {
    while (!g_worker_stop.load()) {
      sleep_ms(1);
    }
    llama_dart_exit_free(fixture.context);
    llama_dart_exit_free(fixture.model);
    if (llama_dart_exit_tracked_count() != 0) {
      fprintf(stderr, "host worker cleanup left tracked objects\n");
      _Exit(EXIT_FAILURE);
    }
    g_worker_done.store(true);
  });
#if defined(__linux__) && !defined(__ANDROID__)
  stop_and_join_worker();
  worker.join();
#else
  worker.detach();
#endif
  return 0;
}

// The same while generating: the prompt storage must outlive the worker.
// Linux also frees tracked objects before entering ordinary C exit.
int test_model_exit_join_generating(const char *path) {
  static model_fixture fixture;
  static std::atomic<int> steps{0};
#if !defined(__linux__) || defined(__ANDROID__)
  assert(atexit(stop_and_join_worker) == 0);
#endif
  fixture = load_model(path);
  std::thread worker([] {
    llama_sampler *sampler = greedy_sampler();
    while (!g_worker_stop.load()) {
      assert(decode_and_sample(fixture, sampler) >= 0);
      steps.fetch_add(1);
      if (refused_by_exit()) {
        sleep_ms(1);
      }
    }
    llama_sampler_free(sampler);
    g_worker_done.store(true);
  });
  while (steps.load() < 3) {
    sleep_ms(1);
  }
#if defined(__linux__) && !defined(__ANDROID__)
  stop_and_join_worker();
  worker.join();
  llama_dart_exit_free(fixture.context);
  llama_dart_exit_free(fixture.model);
  assert(llama_dart_exit_tracked_count() == 0);
#else
  worker.detach();
  g_exit_expected.store(true);
#endif
  return 0;
}

// Exits while another thread generates on a model whose load created statics
// in libllamadart that an earlier, different load had not: a CPU-only load,
// then one that maps the file into GPU memory.
int test_model_late_load(const char *path) {
  static model_fixture first;
  static model_fixture second;
  model_options options;
  options.cpu_only = true;
  first = load_model(path, options);
  llama_sampler *sampler = greedy_sampler();
  assert(decode_and_sample(first, sampler) >= 0);
  llama_sampler_free(sampler);
  second = load_model(path);
  return exit_while_generating(second);
}

std::atomic<bool> g_load_resumed{false};

void expect_exit_waited_for_load() {
  expect_process_ended("a load in flight");
  if (kExitWaitsForCalls && !g_load_resumed.load()) {
    fprintf(stderr, "the exit did not wait for the load in flight\n");
    _Exit(EXIT_FAILURE);
  }
}

// Exits while another thread is loading the model.
int test_model_load(const char *path) {
  // Registered first, so it runs after the handler of libllamadart, which
  // nothing but the load in flight makes run: nothing is tracked.
  assert(atexit(expect_exit_waited_for_load) == 0);
  init_backends();
  static std::atomic<bool> loading{false};
  static const char *model_path = nullptr;
  model_path = path;
  auto params = llama_model_default_params();
  // Holds the load until the process is exiting. Teardown then cancels the
  // load, so the loader does not report progress again.
  params.progress_callback = [](float progress, void *) {
    if (progress <= 0.0f) {
      return true;
    }
    if (loading.exchange(true)) {
      fprintf(stderr, "the load went on after teardown began\n");
      _Exit(EXIT_FAILURE);
    }
    while (!g_exiting.load()) {
      sleep_ms(1);
    }
    sleep_ms(500);
    g_load_resumed.store(true);
    return true;
  };
  std::thread([params] {
    llama_dart_model_load_from_file(model_path, params);
    fprintf(stderr, "the load returned to its caller after teardown\n");
    _Exit(EXIT_FAILURE);
  }).detach();
  while (!loading.load()) {
    sleep_ms(1);
  }
  g_exiting.store(true);
  return 0;
}

// Teardown waits for a load in flight although nothing is tracked yet.
int test_model_load_wait(const char *path) {
  init_backends();
  static std::atomic<bool> loading{false};
  static std::atomic<bool> held{false};
  static const char *model_path = nullptr;
  model_path = path;
  auto params = llama_model_default_params();
  params.progress_callback = [](float progress, void *) {
    if (progress > 0.0f && !loading.exchange(true)) {
      sleep_ms(400);
      held.store(true);
    }
    return true;
  };
  std::thread([params] {
    llama_dart_model_load_from_file(model_path, params);
  }).detach();
  while (!loading.load()) {
    sleep_ms(1);
  }
  llama_dart_exit_set_wait_ms(30000);
  const auto started = std::chrono::steady_clock::now();
  llama_dart_exit_teardown();
  assert(held.load());
  assert(elapsed_ms(started) < 20000);
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
}

// Teardown waits for a GPU memory fit in flight. The fit loads and frees
// models itself, so nothing is tracked while it runs.
int test_model_fit_wait(const char *path) {
  init_backends();
  static std::atomic<bool> fitting{false};
  static std::atomic<bool> held{false};
  static const char *model_path = nullptr;
  model_path = path;
  // The fit forwards what llama.cpp logs while it measures to the callback
  // that was set before it.
  llama_log_set(
      [](ggml_log_level, const char *, void *) {
        if (!fitting.exchange(true)) {
          sleep_ms(400);
          held.store(true);
        }
      },
      nullptr);
  std::thread([] {
    auto model_params = llama_model_default_params();
    auto context_params = llama_context_default_params();
    std::vector<float> split(llama_max_devices(), 0.0f);
    std::vector<llama_model_tensor_buft_override> overrides(
        llama_max_tensor_buft_overrides());
    std::vector<size_t> margins(llama_max_devices(), 0);
    llama_dart_fit_params(model_path, &model_params, &context_params,
                          split.data(), overrides.data(), margins.data(),
                          UINT32_MAX, nullptr);
  }).detach();
  while (!fitting.load()) {
    sleep_ms(1);
  }
  llama_dart_exit_set_wait_ms(30000);
  const auto started = std::chrono::steady_clock::now();
  llama_dart_exit_teardown();
  assert(held.load());
  assert(elapsed_ms(started) < 20000);
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
}

std::atomic<bool> g_free_started{false};
std::atomic<bool> g_free_finished{false};

// A free that the exit catches in flight: it finishes only once teardown has
// begun.
void free_when_teardown_waits(void *) {
  g_free_started.store(true);
  release_when_teardown_waits();
  g_free_finished.store(true);
}

// Teardown waits for a free in flight although nothing is tracked any more.
// The free has untracked its object, and the exit would go on to destroy what
// the free still uses.
int test_free_in_flight() {
  static char object[] = "object";
  assert(llama_dart_exit_track(object, free_when_teardown_waits,
                               LLAMA_DART_EXIT_STAGE_MODEL));
  llama_dart_exit_set_wait_ms(30000);
  start_beat();
  std::thread([] { llama_dart_exit_free(object); }).detach();
  while (!g_free_started.load()) {
    sleep_ms(1);
  }
  assert(llama_dart_exit_tracked_count() == 0);

  llama_dart_exit_teardown();
  assert(g_free_finished.load());
  assert(!g_released_before_teardown.load());
  return 0;
}

// A free that never finishes holds teardown up for the wait time only.
int test_free_timeout() {
  static char object[] = "object";
  assert(llama_dart_exit_track(
      object,
      [](void *) {
        g_free_started.store(true);
        sleep_ms(600000);
      },
      LLAMA_DART_EXIT_STAGE_MODEL));
  llama_dart_exit_set_wait_ms(1000);
  std::thread([] { llama_dart_exit_free(object); }).detach();
  while (!g_free_started.load()) {
    sleep_ms(1);
  }

  const auto started = std::chrono::steady_clock::now();
  llama_dart_exit_teardown();
  const int64_t waited = elapsed_ms(started);
  assert(waited >= 900);
  assert(waited < 20000);
  return 0;
}

void free_model_when_teardown_waits(void *object) {
  g_free_started.store(true);
  release_when_teardown_waits();
  llama_model_free(static_cast<llama_model *>(object));
  g_free_finished.store(true);
}

void expect_free_finished_at_exit() {
  expect_process_ended("a free in flight");
  if (!g_free_finished.load() || g_released_before_teardown.load()) {
    fprintf(stderr, "the exit did not wait for the free in flight\n");
    _Exit(EXIT_FAILURE);
  }
}

// Exits while another thread frees the model, the only object still tracked.
// Metal aborts in its static destructor when the exit does not wait for the
// free; without Metal the check at exit shows it.
int test_model_free_in_flight(const char *path) {
#if defined(__linux__) && !defined(__ANDROID__)
  // Linux waits in the host, before libc exit / dependency destructors.
  assert(atexit([] { assert(g_free_finished.load()); }) == 0);
  auto fixture = load_model(path);
  llama_dart_exit_free(fixture.context);
  assert(llama_dart_exit_track(fixture.model, [](void *object) {
    g_free_started.store(true);
    sleep_ms(300);
    llama_model_free(static_cast<llama_model *>(object));
    g_free_finished.store(true);
  }, LLAMA_DART_EXIT_STAGE_MODEL));
  std::thread worker([fixture] { llama_dart_exit_free(fixture.model); });
  while (!g_free_started.load()) sleep_ms(1);
  worker.join();
  assert(g_free_finished.load());
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
#else
  // Registered first, so it runs after teardown and after the Metal device,
  // which the load creates, is destroyed.
  assert(atexit(expect_free_finished_at_exit) == 0);
  static model_fixture fixture;
  fixture = load_model(path);
  llama_sampler *sampler = greedy_sampler();
  assert(decode_and_sample(fixture, sampler) >= 0);
  llama_sampler_free(sampler);
  llama_dart_exit_free(fixture.context);
  // Tracked again, with a free that the test can hold.
  assert(llama_dart_exit_track(fixture.model, free_model_when_teardown_waits,
                               LLAMA_DART_EXIT_STAGE_MODEL));
  llama_dart_exit_set_wait_ms(30000);
  start_beat();
  std::thread([] { llama_dart_exit_free(fixture.model); }).detach();
  while (!g_free_started.load()) {
    sleep_ms(1);
  }
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
#endif
}

// Evaluates an image prompt chunk by chunk, as the Dart side does.
int32_t observe_image_batch(llama_batch batch, void *opaque) {
  auto *calls = static_cast<int32_t *>(opaque);
  ++*calls;
  assert(batch.n_tokens > 0 && batch.token == nullptr && batch.embd != nullptr);
  assert(batch.pos != nullptr);
  for (int32_t i = 0; i < batch.n_tokens; ++i) {
    assert(batch.n_seq_id[i] == 1 && batch.seq_id[i][0] == 0);
    assert(batch.logits[i] == 0);
  }
  return 0;
}

int32_t reject_image_batch(llama_batch batch, void *opaque) {
  observe_image_batch(batch, opaque);
  return 73;
}

int32_t eval_chunks_one_by_one(mtmd_context *mtmd, model_fixture &fixture,
                               const mtmd_input_chunks *chunks,
                               llama_pos *position) {
  const size_t count = mtmd_input_chunks_size(chunks);
  llama_pos past = 0;
  for (size_t i = 0; i < count; ++i) {
    const mtmd_input_chunk *chunk = mtmd_input_chunks_get(chunks, i);
    int32_t status = 0;
    if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
      status = llama_dart_mtmd_helper_eval_chunk_single(
          mtmd, fixture.context, chunk, past, 0, 64, i == count - 1, position);
    } else {
      status = llama_dart_mtmd_encode_chunk(mtmd, chunk);
      if (status == 0) {
        int32_t callback_calls = 0;
        status = llama_dart_mtmd_helper_decode_image_chunk(
            mtmd, fixture.context, chunk, mtmd_get_output_embd(mtmd), past, 0,
            64, position, observe_image_batch, &callback_calls);
        if (status == 0) {
          assert(callback_calls > 0);
        }
      }
    }
    if (status != 0) {
      return status;
    }
    assert(!has_pending_work(fixture));
    past = *position;
  }
  return 0;
}

// Exits with a loaded model, context and mtmd context that nothing frees,
// after an image prompt went through the mtmd wrappers.
int test_model_mtmd(const char *path, const char *mmproj_path) {
  model_fixture fixture = load_model(path);
  const mtmd_context_params params = mtmd_context_params_default();
  assert(llama_dart_mtmd_init_from_file(mmproj_path, fixture.model, nullptr) ==
         nullptr);
  mtmd_context *mtmd =
      llama_dart_mtmd_init_from_file(mmproj_path, fixture.model, &params);
  assert(mtmd != nullptr);
  assert(llama_dart_exit_tracked_count() == 3);
  llama_dart_exit_free(mtmd);
  assert(llama_dart_exit_tracked_count() == 2);
  mtmd = llama_dart_mtmd_init_from_file(mmproj_path, fixture.model, &params);
  assert(mtmd != nullptr);
  assert(llama_dart_exit_tracked_count() == 3);

  const std::vector<unsigned char> pixels(224 * 224 * 3, 127);
  mtmd_bitmap *bitmap = mtmd_bitmap_init(224, 224, pixels.data());
  const mtmd_bitmap *bitmaps[1] = {bitmap};
  const std::string text = std::string("Describe ") + mtmd_default_marker();
  const mtmd_input_text input{text.c_str(), text.size(), true, true};
  mtmd_input_chunks *chunks = mtmd_input_chunks_init();
  assert(llama_dart_mtmd_tokenize(mtmd, chunks, &input, bitmaps, 1) == 0);
  assert(mtmd_input_chunks_size(chunks) > 1);

  llama_pos all_at_once = 0;
  clear_memory(fixture);
  assert(llama_dart_mtmd_helper_eval_chunks(mtmd, fixture.context, chunks, 0, 0,
                                            64, true, &all_at_once) == 0);
  assert(all_at_once > 0);
  assert(!has_pending_work(fixture));

  llama_pos one_by_one = 0;
  clear_memory(fixture);
  assert(eval_chunks_one_by_one(mtmd, fixture, chunks, &one_by_one) == 0);
  assert(one_by_one == all_at_once);

  // A failing legacy callback must be observable through the exported wrapper.
  clear_memory(fixture);
  bool rejected_image = false;
  for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
    const auto *chunk = mtmd_input_chunks_get(chunks, i);
    if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
      assert(llama_dart_mtmd_encode_chunk(mtmd, chunk) == 0);
      int32_t callback_calls = 0;
      llama_pos position = 0;
      assert(llama_dart_mtmd_helper_decode_image_chunk(
          mtmd, fixture.context, chunk, mtmd_get_output_embd(mtmd), 0, 0, 64,
          &position, reject_image_batch, &callback_calls) == 73);
      assert(callback_calls == 1);
      assert(!has_pending_work(fixture));
      rejected_image = true;
      break;
    }
  }
  assert(rejected_image);

  mtmd_input_chunks_free(chunks);
  mtmd_bitmap_free(bitmap);
  return 0;
}

// Exits with MTP state over a tracked context that nothing frees.
int test_model_mtp(const char *path, const char *draft_path) {
  model_fixture fixture = load_model(path);
  llama_model *draft =
      llama_dart_model_load_from_file(draft_path, llama_model_default_params());
  assert(draft != nullptr);
  assert(llama_dart_exit_tracked_count() == 3);
  auto *mtp = init_test_mtp(fixture.model, draft, fixture.context,
                            llama_context_default_params());
  assert(mtp != nullptr);
  assert(llama_dart_exit_tracked_count() == 4);
  llama_dart_speculative_free(mtp);
  assert(llama_dart_exit_tracked_count() == 3);
  assert(init_test_mtp(fixture.model, draft, fixture.context,
                       llama_context_default_params()) != nullptr);
  return 0;
}

// Exits with TTS state over a tracked context that nothing frees.
int test_model_tts(const char *path, const char *mmproj_path,
                   uint32_t accepted_model_types = 0) {
  const bool active_voxcpm2 =
      accepted_model_types == (1u << LLAMA_DART_TTS_MODEL_TYPE_VOXCPM2);
  model_options options;
  options.embeddings = active_voxcpm2;
  model_fixture fixture = load_model(path, options);
  mtmd_context_params params = mtmd_context_params_default();
  if (active_voxcpm2) {
    llama_set_n_threads(fixture.context, 4, 4);
    params.n_threads = 4;
  }
  params.cb_eval = llama_dart_tts_eval_callback;
  mtmd_context *mtmd =
      llama_dart_mtmd_init_from_file(mmproj_path, fixture.model, &params);
  assert(mtmd != nullptr);
  assert(llama_dart_exit_tracked_count() == 3);
  llama_dart_tts_status status = LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT;
  const auto make_task = [&] {
    return accepted_model_types == 0
               ? llama_dart_tts_init(fixture.context, mtmd, &status)
               : llama_dart_tts_init_ext(fixture.context, mtmd,
                                         accepted_model_types, &status);
  };
  llama_dart_tts *tts = make_task();
  assert(tts != nullptr && status == LLAMA_DART_TTS_STATUS_OK);
  assert(llama_dart_exit_tracked_count() == 4);
  llama_dart_tts_free(tts);
  assert(llama_dart_exit_tracked_count() == 3);
  tts = make_task();
  assert(tts != nullptr && status == LLAMA_DART_TTS_STATUS_OK);
  if (active_voxcpm2) {
    auto request = llama_dart_tts_request_default();
    request.text = "Hello from Llama Dart. How are you today?";
    request.text_length = std::strlen(request.text);
    request.seed = 1;
    assert(llama_dart_tts_start_streaming(tts, &request, nullptr) ==
           LLAMA_DART_TTS_STATUS_OK);
    llama_dart_tts_progress progress{};
    progress.struct_size = sizeof(progress);
    do {
      assert(llama_dart_tts_step(tts, &progress) == LLAMA_DART_TTS_STATUS_OK);
      assert(progress.state == LLAMA_DART_TTS_STATE_PROCESSING_PROMPT ||
             progress.state == LLAMA_DART_TTS_STATE_GENERATING);
    } while (progress.frames_generated < 2);
    llama_dart_tts_output_info output{};
    output.struct_size = sizeof(output);
    assert(llama_dart_tts_get_output_info(tts, &output) ==
           LLAMA_DART_TTS_STATUS_OK);
    assert(output.sample_count == 15360);
  }
  return 0;
}

int test_model_tts_read_guard_wait(const char *path, int32_t kind) {
  struct guard_reset {
    ~guard_reset() {
      llama_dart_test_tts_release_read_latch();
      llama_dart_test_tts_arm_read_latch(0);
    }
  } reset;

  model_fixture fixture = load_model(path);
  llama_dart_tts *tts =
      llama_dart_test_tts_create_streamed_dummy(fixture.context);
  assert(tts != nullptr);
  assert(llama_dart_exit_tracked_count() == 3);

  llama_dart_test_tts_arm_read_latch(kind);
  std::thread([tts, kind] {
    if (kind == 1) {
      llama_dart_tts_output_info info{};
      info.struct_size = sizeof(info);
      llama_dart_tts_get_output_info(tts, &info);
    } else {
      float sample = 0.0f;
      size_t count = 0;
      llama_dart_tts_read_pcm(tts, 0, &sample, 1, &count);
    }
  }).detach();

  while (!llama_dart_test_tts_read_latch_entered()) {
    sleep_ms(1);
  }

  llama_dart_exit_set_wait_ms(5000);
  std::atomic<bool> teardown_done{false};
  std::thread teardown([&] {
    llama_dart_exit_teardown();
    teardown_done.store(true);
  });

  sleep_ms(500);
  assert(!teardown_done.load());

  llama_dart_test_tts_release_read_latch();
  teardown.join();

  assert(teardown_done.load());
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
}

// Exits with a live ASR session over tracked contexts that nothing frees. The
// session owns an audio stream and its encoder state, so teardown must free it
// before the mtmd context and the model.
int test_model_asr_stream(const char *path, const char *mmproj_path) {
  model_fixture fixture = load_model(path);
  llama_set_n_threads(fixture.context, 2, 2);
  mtmd_context_params params = mtmd_context_params_default();
  params.n_threads = 2;
  mtmd_context *mtmd =
      llama_dart_mtmd_init_from_file(mmproj_path, fixture.model, &params);
  assert(mtmd != nullptr);
  assert(llama_dart_exit_tracked_count() == 3);
  const uint32_t modes = llama_dart_asr_stream_supported_modes();
  llama_dart_asr_stream_info info{};
  info.struct_size = sizeof(info);
  assert(llama_dart_asr_stream_get_info(fixture.context, mtmd, modes, &info) ==
         LLAMA_DART_ASR_STREAM_STATUS_OK);
  assert(llama_dart_exit_tracked_count() == 3);

  llama_dart_asr_stream_status status =
      LLAMA_DART_ASR_STREAM_STATUS_INVALID_ARGUMENT;
  llama_dart_asr_stream *stream = llama_dart_asr_stream_init(
      fixture.context, mtmd, modes, nullptr, &status);
  assert(stream != nullptr && status == LLAMA_DART_ASR_STREAM_STATUS_OK);
  assert(llama_dart_exit_tracked_count() == 4);
  llama_dart_asr_stream_free(stream);
  assert(llama_dart_exit_tracked_count() == 3);

  stream = llama_dart_asr_stream_init(fixture.context, mtmd, modes, nullptr,
                                      &status);
  assert(stream != nullptr && status == LLAMA_DART_ASR_STREAM_STATUS_OK);
  const std::vector<float> silence(2 * static_cast<size_t>(info.sample_rate),
                                  0.0f);
  size_t accepted = 0;
  assert(llama_dart_asr_stream_push(stream, silence.data(), silence.size(),
                                    &accepted) ==
             LLAMA_DART_ASR_STREAM_STATUS_OK &&
         accepted == silence.size());
  llama_dart_asr_stream_progress progress{};
  progress.struct_size = sizeof(progress);
  for (int step = 0; step < 8 && progress.tokens_sampled == 0; ++step) {
    assert(llama_dart_asr_stream_step(stream, &progress) ==
           LLAMA_DART_ASR_STREAM_STATUS_OK);
  }
  assert(progress.tokens_sampled > 0);
  assert(progress.state == LLAMA_DART_ASR_STREAM_STATE_WORKING);
  assert(llama_dart_exit_tracked_count() == 4);
  return 0;
}

// A session over contexts that teardown does not track is left alone.
int test_model_asr_stream_untracked(const char *path, const char *mmproj_path) {
  model_options options;
  options.tracked = false;
  // Metal aborts at exit over a model that is left loaded.
  options.cpu_only = true;
  model_fixture fixture = load_model(path, options);
  mtmd_context_params params = mtmd_context_params_default();
  params.use_gpu = false;
  mtmd_context *mtmd = mtmd_init_from_file(mmproj_path, fixture.model, params);
  assert(mtmd != nullptr);
  llama_dart_asr_stream_status status =
      LLAMA_DART_ASR_STREAM_STATUS_INVALID_ARGUMENT;
  llama_dart_asr_stream *stream = llama_dart_asr_stream_init(
      fixture.context, mtmd, llama_dart_asr_stream_supported_modes(), nullptr,
      &status);
  assert(stream != nullptr && status == LLAMA_DART_ASR_STREAM_STATUS_OK);
  assert(llama_dart_exit_tracked_count() == 1);

  std::thread([] { llama_dart_exit_call_begin(); }).join();
  llama_dart_exit_set_wait_ms(30000);
  const auto started = std::chrono::steady_clock::now();
  llama_dart_exit_teardown();
  assert(elapsed_ms(started) < 5000);
  assert(llama_dart_exit_tracked_count() == 1);
  return 0;
}

void free_owned_context(void *object) {
  llama_free(static_cast<llama_context *>(object));
}

void free_owned_mtmd(void *object) {
  mtmd_free(static_cast<mtmd_context *>(object));
}

// Request closure after construction, with the public init still in its
// admitted creator scope so the owner cannot drain the dependencies early.
int test_model_asr_stream_owner_close(const char *path,
                                      const char *mmproj_path) {
  model_options options;
  options.tracked = false;
  options.cpu_only = true;
  model_fixture fixture = load_model(path, options);
  mtmd_context_params params = mtmd_context_params_default();
  params.use_gpu = false;
  mtmd_context *mtmd = mtmd_init_from_file(mmproj_path, fixture.model, params);
  assert(mtmd != nullptr);

  struct closure {
    void *owner;
    size_t live_before;
    bool requested = false;
    int upstream_releases = 0;
  } close{llama_dart_owner_create(), llama_dart_internal::live_session_count()};
  assert(close.owner != nullptr && llama_dart_owner_activate(close.owner));
  assert(llama_dart_owner_track(close.owner, fixture.context,
                                free_owned_context,
                                LLAMA_DART_EXIT_STAGE_CONTEXT) == 1);
  assert(llama_dart_owner_track(close.owner, mtmd, free_owned_mtmd,
                                LLAMA_DART_EXIT_STAGE_MODEL_USER) == 1);
  llama_dart_asr_test_hooks hooks;
  hooks.data = &close;
  hooks.before_track = [](void *data) {
    auto &request = *static_cast<closure *>(data);
    assert(llama_dart_internal::live_session_count() ==
           request.live_before + 1);
    assert(llama_dart_exit_tracked_count() == 2);
    request.requested = true;
    llama_dart_owner_release(request.owner);
    assert(llama_dart_exit_tracked_count() == 2);
  };
  hooks.before_release = [](llama_dart_asr_stream *, void *data) {
    auto &request = *static_cast<closure *>(data);
    // The owner removes the session entry before its cleanup callback starts.
    assert(llama_dart_exit_tracked_count() == 2);
    ++request.upstream_releases;
  };
  llama_dart_test_asr_set_hooks(&hooks);
  llama_dart_asr_stream_status status = LLAMA_DART_ASR_STREAM_STATUS_OK;
  auto *stream = llama_dart_asr_stream_init(
      fixture.context, mtmd, llama_dart_asr_stream_supported_modes(), nullptr,
      &status);
  llama_dart_test_asr_set_hooks(nullptr);

  assert(close.requested);
  assert(stream == nullptr &&
         status == LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR);
  assert(llama_dart_internal::live_session_count() == close.live_before);
  assert(close.upstream_releases == 1);
  assert(llama_dart_exit_tracked_count() == 0 && llama_dart_owner_count() == 0);
  llama_model_free(fixture.model);
  return 0;
}

int test_model_asr_stream_capacity_and_reset(const char *path,
                                             const char *mmproj_path) {
  model_options options;
  options.tracked = false;
  options.cpu_only = true;
  model_fixture fixture = load_model(path, options);
  mtmd_context_params mtmd_params = mtmd_context_params_default();
  mtmd_params.use_gpu = false;
  mtmd_context *mtmd =
      mtmd_init_from_file(mmproj_path, fixture.model, mtmd_params);
  assert(mtmd != nullptr);
  const uint32_t modes = llama_dart_asr_stream_supported_modes();

  auto params = llama_dart_asr_stream_params_default();
  // The old conversion overflowed a 32-bit intermediate at 268436 ms.
  params.max_buffered_ms = 268436;
  constexpr size_t capacity = 4294976;
  llama_dart_asr_test_hooks hooks;
  hooks.max_buffer_samples = capacity;
  llama_dart_test_asr_set_hooks(&hooks);
  llama_dart_asr_stream_status status = LLAMA_DART_ASR_STREAM_STATUS_OK;
  auto *stream = llama_dart_asr_stream_init(fixture.context, mtmd, modes,
                                            &params, &status);
  assert(stream != nullptr && status == LLAMA_DART_ASR_STREAM_STATUS_OK);
  const std::vector<float> audio(capacity + 1, 0.0f);
  size_t accepted = 0;
  assert(llama_dart_asr_stream_push(stream, audio.data(), audio.size(),
                                    &accepted) ==
         LLAMA_DART_ASR_STREAM_STATUS_OK);
  assert(accepted == capacity);

  ++params.max_buffered_ms;
  auto *too_large = llama_dart_asr_stream_init(fixture.context, mtmd, modes,
                                               &params, &status);
  assert(too_large == nullptr &&
         status == LLAMA_DART_ASR_STREAM_STATUS_INVALID_ARGUMENT);

  bool cancelled_during_release = false;
  hooks.data = &cancelled_during_release;
  hooks.before_release = [](llama_dart_asr_stream *current, void *data) {
    std::thread([current] { llama_dart_asr_stream_cancel(current); }).join();
    *static_cast<bool *>(data) = true;
  };
  assert(llama_dart_asr_stream_reset(stream) ==
         LLAMA_DART_ASR_STREAM_STATUS_OK);
  llama_dart_test_asr_set_hooks(nullptr);
  assert(cancelled_during_release);
  llama_dart_asr_stream_progress progress{};
  progress.struct_size = sizeof(progress);
  assert(llama_dart_asr_stream_step(stream, &progress) ==
         LLAMA_DART_ASR_STREAM_STATUS_CANCELLED);
  assert(progress.state == LLAMA_DART_ASR_STREAM_STATE_CANCELLED);
  assert(llama_dart_asr_stream_reset(stream) ==
         LLAMA_DART_ASR_STREAM_STATUS_OK);
  assert(llama_dart_asr_stream_step(stream, &progress) ==
         LLAMA_DART_ASR_STREAM_STATUS_OK);
  assert(progress.state == LLAMA_DART_ASR_STREAM_STATE_NEEDS_AUDIO);

  llama_dart_asr_stream_free(stream);
  if (sizeof(size_t) > sizeof(uint32_t)) {
    params.max_buffered_ms = std::numeric_limits<int32_t>::max();
  }
  stream = llama_dart_asr_stream_init(fixture.context, mtmd, modes, &params,
                                      &status);
  assert(stream != nullptr && status == LLAMA_DART_ASR_STREAM_STATUS_OK);
  hooks = {};
  hooks.before_queue_insert = [] { throw std::bad_alloc(); };
  llama_dart_test_asr_set_hooks(&hooks);
  accepted = 1;
  assert(llama_dart_asr_stream_push(stream, audio.data(), 1, &accepted) ==
         LLAMA_DART_ASR_STREAM_STATUS_UPSTREAM_ERROR);
  llama_dart_test_asr_set_hooks(nullptr);
  assert(accepted == 0);
  assert(llama_dart_asr_stream_step(stream, &progress) ==
         LLAMA_DART_ASR_STREAM_STATUS_INVALID_STATE);
  assert(progress.state == LLAMA_DART_ASR_STREAM_STATE_FAILED);
  assert(progress.samples_buffered == 0);
  llama_dart_asr_stream_free(stream);

  mtmd_free(mtmd);
  llama_free(fixture.context);
  llama_model_free(fixture.model);
  return 0;
}

// A projector without a stream (Qwen3-ASR) is refused and tracks nothing.
int test_model_asr_stream_refused(const char *path, const char *mmproj_path) {
  model_fixture fixture = load_model(path);
  const mtmd_context_params params = mtmd_context_params_default();
  mtmd_context *mtmd =
      llama_dart_mtmd_init_from_file(mmproj_path, fixture.model, &params);
  assert(mtmd != nullptr);
  assert(llama_dart_exit_tracked_count() == 3);
  const uint32_t modes = llama_dart_asr_stream_supported_modes();
  llama_dart_asr_stream_info info{};
  info.struct_size = sizeof(info);
  assert(llama_dart_asr_stream_get_info(fixture.context, mtmd, modes, &info) ==
         LLAMA_DART_ASR_STREAM_STATUS_UNSUPPORTED);
  llama_dart_asr_stream_status status = LLAMA_DART_ASR_STREAM_STATUS_OK;
  assert(llama_dart_asr_stream_init(fixture.context, mtmd, modes, nullptr,
                                    &status) == nullptr);
  assert(status == LLAMA_DART_ASR_STREAM_STATUS_UNSUPPORTED);
  assert(llama_dart_last_error() == nullptr);
  assert(llama_dart_exit_tracked_count() == 3);
  return 0;
}

void throw_on_free(void *) { throw std::runtime_error("free failed"); }

void throw_number_on_free(void *) { throw 42; }

// A message as llama.cpp builds it around the piece of a token: part of a
// character, and more text than the last error holds.
void throw_undecodable_on_free(void *) {
  throw std::runtime_error("piece: \xE2\x96 " + std::string(600, 'x'));
}

// What ggml-vulkan does for a device it does not support.
ggml_backend_t throw_on_init(ggml_backend_dev_t, const char *) {
  throw std::runtime_error("Unsupported device");
}

// And for a query of a device when the loader cannot list its devices.
void throw_on_memory(ggml_backend_dev_t, size_t *free, size_t *total) {
  *free = 1;
  *total = 2;
  throw std::runtime_error("no devices");
}

void throw_on_props(ggml_backend_dev_t, ggml_backend_dev_props *props) {
  props->memory_total = 2;
  throw std::runtime_error("no properties");
}

void report_memory(ggml_backend_dev_t, size_t *free, size_t *total) {
  *free = 3;
  *total = 4;
}

void report_props(ggml_backend_dev_t, ggml_backend_dev_props *props) {
  props->name = "device";
  props->memory_total = 4;
}

// Whether a thread that holds no call in flight sees the registry idle, which
// it is only when every call that threw also ended its call in flight.
// Teardown frees a tracked object only then. It is the last use of the
// registry in a scenario.
bool calls_in_flight_ended() {
  static char probe[] = "probe";
  g_log.clear();
  assert(llama_dart_exit_track(probe, free_named,
                               LLAMA_DART_EXIT_STAGE_SESSION));
  llama_dart_exit_set_wait_ms(100);
  std::thread([] { llama_dart_exit_teardown(); }).join();
  const std::vector<std::string> freed = recorded();
  return !freed.empty() && freed.front() == "probe";
}

// A free that threw has finished like any other: with nothing left to free,
// it does not hold up an exit that a call in flight would otherwise delay.
int test_barrier_free_idle() {
  static char object[] = "object";
  assert(llama_dart_exit_track(object, throw_on_free,
                               LLAMA_DART_EXIT_STAGE_SESSION));
  llama_dart_exit_free(object);
  assert(llama_dart_last_error() != nullptr);
  std::thread([] { llama_dart_exit_call_begin(); }).join();
  llama_dart_exit_set_wait_ms(30000);
  const auto started = std::chrono::steady_clock::now();
  llama_dart_exit_teardown();
  assert(elapsed_ms(started) < 5000);
  return 0;
}

// Every function with a barrier starts without a last error, also when it
// returns for an argument it rejects before it calls anything: its caller
// reads the last error to learn whether this call caught an exception.
void test_barrier_clears_stale_error() {
  const auto stale = [] {
    ggml_backend_device device{};
    device.iface.init_backend = throw_on_init;
    assert(llama_dart_ggml_backend_dev_init(&device, nullptr) == nullptr);
    assert(llama_dart_last_error() != nullptr);
  };
  const auto cleared = [] { return llama_dart_last_error() == nullptr; };
  llama_batch batch{};
  llama_token token = 0;
  int32_t index = 0;
  llama_dart_tts_request request = llama_dart_tts_request_default();
  llama_dart_tts_progress progress{};
  progress.struct_size = sizeof(progress);
  llama_dart_tts_info info{};
  info.struct_size = sizeof(info);
  llama_dart_tts_status status = LLAMA_DART_TTS_STATUS_OK;
  const int8_t flag = 0;

  stale();
  assert(llama_dart_mtmd_init_from_file("missing.gguf", nullptr, nullptr) ==
         nullptr);
  assert(cleared());
  stale();
  assert(llama_dart_tts_set_cancel_flag(nullptr, &flag) ==
         LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
  assert(cleared());
  stale();
  assert(llama_dart_tts_get_info(nullptr, &info) ==
         LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
  assert(cleared());
  stale();
  assert(llama_dart_tts_init(nullptr, nullptr, &status) == nullptr);
  assert(cleared());
  stale();
  assert(llama_dart_tts_start(nullptr, &request) ==
         LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
  assert(cleared());
  stale();
  assert(llama_dart_tts_step(nullptr, &progress) ==
         LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
  assert(cleared());
  stale();
  assert(llama_dart_tts_reset(nullptr) ==
         LLAMA_DART_TTS_STATUS_INVALID_ARGUMENT);
  assert(cleared());

  stale();
  assert(llama_dart_speculative_init(nullptr, nullptr, nullptr,
                                     llama_context_default_params(),
                                     nullptr) == nullptr);
  assert(cleared());
  stale();
  assert(!llama_dart_speculative_begin(nullptr, 0, nullptr, 0));
  assert(cleared());
  stale();
  assert(!llama_dart_speculative_process_batch(nullptr, batch));
  assert(cleared());
  stale();
  assert(!llama_dart_speculative_process_batch(nullptr, batch));
  assert(cleared());
  stale();
  assert(llama_dart_speculative_draft(nullptr, 0, 0, 0, nullptr, 0, 1, &token,
                                      1) == -1);
  assert(cleared());
  stale();
  llama_dart_speculative_accept(nullptr, 0, 0);
  assert(cleared());

  stale();
  assert(llama_dart_sampler_sample_and_accept_n(nullptr, nullptr, &index, 1,
                                                &token, 0, &token, 1) == -1);
  assert(cleared());
  stale();
  assert(llama_dart_sampler_init_reasoning_budget(nullptr, "<think>",
                                                  "</think>", nullptr, 1, false,
                                                  nullptr, nullptr, 0) ==
         nullptr);
  assert(cleared());
  stale();
  assert(llama_dart_memory_clear(nullptr, true));
  assert(cleared());
  stale();
  assert(!llama_dart_exit_track(nullptr, nullptr,
                                LLAMA_DART_EXIT_STAGE_SESSION));
  assert(cleared());
}

// An exception from a tracked object's free function stays inside
// libllamadart and is reported as the calling thread's last error.
int test_barrier_free() {
  static char object[] = "object";
  static char other[] = "other";
  assert(llama_dart_last_error() == nullptr);
  assert(llama_dart_exit_track(other, free_named,
                               LLAMA_DART_EXIT_STAGE_SESSION));
  assert(llama_dart_exit_track(object, throw_on_free,
                               LLAMA_DART_EXIT_STAGE_SESSION));
  llama_dart_exit_free(object);
  assert(llama_dart_last_error() != nullptr);
  assert(std::string(llama_dart_last_error()) == "free failed");
  // A free that catches nothing keeps the error: a finalizer may run it
  // before the caller of the failed call has read the error.
  llama_dart_exit_free(other);
  assert(recorded() == std::vector<std::string>({"other"}));
  assert(std::string(llama_dart_last_error()) == "free failed");
  assert(llama_dart_exit_tracked_count() == 0);

  // Any other call that catches nothing clears it, and so does the caller.
  assert(llama_dart_exit_track(object, free_named,
                               LLAMA_DART_EXIT_STAGE_SESSION));
  assert(llama_dart_last_error() == nullptr);
  assert(llama_dart_exit_track(object, throw_on_free,
                               LLAMA_DART_EXIT_STAGE_SESSION));
  llama_dart_exit_free(object);
  assert(llama_dart_last_error() != nullptr);
  llama_dart_clear_last_error();
  assert(llama_dart_last_error() == nullptr);

  // An exception that is no std::exception has no message of its own.
  assert(llama_dart_exit_track(object, throw_number_on_free,
                               LLAMA_DART_EXIT_STAGE_SESSION));
  llama_dart_exit_free(object);
  assert(std::string(llama_dart_last_error()) == "unknown C++ exception");

  // The last error is valid UTF-8 and bounded whatever the message was.
  assert(llama_dart_exit_track(object, throw_undecodable_on_free,
                               LLAMA_DART_EXIT_STAGE_SESSION));
  llama_dart_exit_free(object);
  const std::string undecodable = llama_dart_last_error();
  assert(undecodable ==
         "piece: \xEF\xBF\xBD\xEF\xBF\xBD " + std::string(511 - 14, 'x'));

  // llama.cpp throws for a speculative type it does not know. The creating
  // function logs that and passes the exception on to its barrier before it
  // has touched the target context.
  int target = 0;
  llama_dart_speculative_params speculative_params{};
  speculative_params.type_names = "no-such-type";
  assert(llama_dart_speculative_init(
             nullptr, nullptr, reinterpret_cast<llama_context *>(&target),
             llama_context_default_params(), &speculative_params) == nullptr);
  assert(std::string(llama_dart_last_error()) ==
         "unknown speculative type: no-such-type");

  // A backend that throws while it is created yields no backend.
  ggml_backend_device device{};
  device.iface.init_backend = throw_on_init;
  assert(llama_dart_ggml_backend_dev_init(&device, nullptr) == nullptr);
  assert(std::string(llama_dart_last_error()) == "Unsupported device");

  // So do the queries of a device, which leave nothing half written.
  size_t memory_free = 9;
  size_t memory_total = 9;
  ggml_backend_dev_props props{};
  device.iface.get_memory = throw_on_memory;
  device.iface.get_props = throw_on_props;
  assert(!llama_dart_ggml_backend_dev_memory(&device, &memory_free,
                                             &memory_total));
  assert(std::string(llama_dart_last_error()) == "no devices");
  assert(memory_free == 0 && memory_total == 0);
  assert(!llama_dart_ggml_backend_dev_get_props(&device, &props));
  assert(std::string(llama_dart_last_error()) == "no properties");
  assert(props.memory_total == 0 && props.name == nullptr);
  device.iface.get_memory = report_memory;
  device.iface.get_props = report_props;
  assert(llama_dart_ggml_backend_dev_memory(&device, &memory_free,
                                            &memory_total));
  assert(memory_free == 3 && memory_total == 4);
  assert(llama_dart_ggml_backend_dev_get_props(&device, &props));
  assert(std::string(props.name) == "device" && props.memory_total == 4);
  assert(llama_dart_last_error() == nullptr);

  test_barrier_clears_stale_error();

  assert(calls_in_flight_ended());
  return 0;
}

llama_sampler *grammar_sampler(const llama_vocab *vocab, llama_token token) {
  const std::string grammar =
      "root ::= \"" + vocabulary_piece(token) + "\"";
  llama_sampler *sampler =
      llama_sampler_init_grammar(vocab, grammar.c_str(), "root");
  assert(sampler != nullptr);
  return sampler;
}

bool is_grammar_stack_error(const char *error) {
  return error != nullptr &&
         strstr(error, "Unexpected empty grammar stack") != nullptr;
}

// A trigger pattern of a lazy grammar is compiled as a regular expression,
// which throws for one that is not valid.
void test_barrier_lazy_grammar(const llama_vocab *vocab) {
  const std::string grammar =
      "root ::= \"" + vocabulary_piece(kGrammarToken) + "\"";
  const char *invalid_pattern = "(";
  assert(llama_dart_sampler_init_grammar_lazy_patterns(
             vocab, grammar.c_str(), "root", &invalid_pattern, 1, nullptr,
             0) == nullptr);
  assert(llama_dart_last_error() != nullptr);

  const char *pattern = "[\\s\\S]*";
  llama_sampler *lazy = llama_dart_sampler_init_grammar_lazy_patterns(
      vocab, grammar.c_str(), "root", &pattern, 1, nullptr, 0);
  assert(lazy != nullptr);
  assert(llama_dart_last_error() == nullptr);
  llama_sampler_free(lazy);

  // A grammar that does not parse is a failure of llama.cpp's own.
  assert(llama_dart_sampler_init_grammar_lazy_patterns(
             vocab, "root ::= \"", "root", &pattern, 1, nullptr, 0) ==
         nullptr);
  assert(llama_dart_last_error() == nullptr);
}

std::atomic<bool> g_dry_teardown_started{false};
std::atomic<bool> g_dry_log_returned{false};

// llama.cpp logs from inside the DRY constructor, which is the one place a
// test can start a teardown while the constructor is in flight. The callback
// outlasts the settle time, so a teardown that does not wait for the call
// frees the probe before the callback returns. A call that ends after
// teardown never returns, so the teardown thread ends the process.
void start_teardown_from_dry_log(ggml_log_level, const char *, void *data) {
  if (g_dry_teardown_started.exchange(true)) return;
  const int start_delay_ms = *static_cast<const int *>(data);
  static char probe[] = "dry-probe";
  g_log.clear();
  assert(llama_dart_exit_track(probe, free_named,
                               LLAMA_DART_EXIT_STAGE_SESSION));
  llama_dart_exit_set_wait_ms(20000);
  std::thread([start_delay_ms] {
    sleep_ms(start_delay_ms);
    llama_dart_exit_teardown();
    assert(g_dry_log_returned.load());
    const std::vector<std::string> freed = recorded();
    assert(!freed.empty() && freed.front() == "dry-probe");
    std::_Exit(0);
  }).detach();
  while (!llama_dart_test_exit_teardown_started()) {
    sleep_ms(1);
  }
  sleep_ms(400);
  g_dry_log_returned = true;
}

// Teardown frees nothing while a DRY constructor is in flight.
int test_dry_teardown_waits(const char *path, int start_delay_ms) {
  llama_backend_init();
  auto model_params = llama_model_default_params();
  model_params.vocab_only = true;
  llama_model *model = llama_dart_model_load_from_file(path, model_params);
  assert(model != nullptr);
  const llama_vocab *vocab = llama_model_get_vocab(model);
  const std::string long_breaker(41, 'z');
  const char *breakers[] = {long_breaker.c_str()};
  llama_log_set(start_teardown_from_dry_log, &start_delay_ms);
  llama_dart_sampler_init_dry(vocab, 0.8f, 1.75f, 2, 64, breakers, 1);
  assert(false);
  return 1;
}

// The DRY constructor tokenizes each multi-character sequence breaker, which
// throws for a byte the vocabulary has no token for.
void test_barrier_dry(const llama_vocab *vocab) {
  // No token of the test vocabulary ends in a "z", so this breaker needs no
  // tokenization.
  const char *breakers[] = {"zz"};
  llama_sampler *dry =
      llama_dart_sampler_init_dry(vocab, 0.8f, 1.75f, 2, 64, breakers, 1);
  assert(dry != nullptr);
  assert(llama_dart_last_error() == nullptr);
  llama_sampler_free(dry);

  // Disabled settings build an empty sampler, not a failure.
  dry = llama_dart_sampler_init_dry(vocab, 0.0f, 1.75f, 2, 64, breakers, 1);
  assert(dry != nullptr);
  assert(llama_dart_last_error() == nullptr);
  llama_sampler_free(dry);

  // Tokens end in an "a", and the vocabulary has no token for the "!" left of
  // the breaker.
  const char *unknown_byte[] = {"a!"};
  assert(llama_dart_sampler_init_dry(vocab, 0.8f, 1.75f, 2, 64, unknown_byte,
                                     1) == nullptr);
  assert(llama_dart_last_error() != nullptr);

  dry = llama_dart_sampler_init_dry(vocab, 0.8f, 1.75f, 2, 64, nullptr, 0);
  assert(dry != nullptr);
  assert(llama_dart_last_error() == nullptr);
  llama_sampler_free(dry);

  // After "1 2 3 1 2" token 3 repeats a sequence of two tokens. The penalty
  // applies only when the allowed length (2) and the window (64) arrive in
  // their own parameters, which swapped would leave a window of two tokens.
  const auto penalty_of_repeated_token = [&](int32_t allowed, int32_t last_n) {
    llama_sampler *sampler =
        llama_dart_sampler_init_dry(vocab, 5.0f, 2.0f, allowed, last_n,
                                    nullptr, 0);
    assert(sampler != nullptr);
    for (const llama_token token : {1, 2, 3, 1, 2}) {
      llama_sampler_accept(sampler, token);
    }
    std::array<llama_token_data, 4> candidates = {
        {{0, 0.0f, 0.0f}, {1, 0.0f, 0.0f}, {2, 0.0f, 0.0f}, {3, 0.0f, 0.0f}}};
    llama_token_data_array array = {candidates.data(), candidates.size(), -1,
                                    false};
    llama_sampler_apply(sampler, &array);
    llama_sampler_free(sampler);
    return candidates[3].logit;
  };
  assert(penalty_of_repeated_token(2, 64) == -5.0f);
  assert(penalty_of_repeated_token(64, 2) == 0.0f);
}

// llama.cpp throws for a token that is not in the vocabulary, such as the
// LLAMA_TOKEN_NULL of a failed sample, and for a text with a byte that the
// vocabulary has no token for.
void test_barrier_tokens(const llama_vocab *vocab) {
  const std::string piece = vocabulary_piece(kGrammarToken);
  char text[8] = {};
  assert(llama_dart_token_to_piece(vocab, kGrammarToken, text, sizeof(text), 0,
                                   false) == 2);
  assert(piece == text);
  assert(llama_dart_last_error() == nullptr);
  assert(llama_dart_token_to_piece(vocab, kGrammarToken, text, 1, 0, false) ==
         -2);
  assert(llama_dart_last_error() == nullptr);
  assert(llama_dart_token_to_piece(vocab, LLAMA_TOKEN_NULL, text, sizeof(text),
                                   0, false) == kExceptionStatus);
  assert(llama_dart_last_error() != nullptr);

  llama_token tokens[4] = {};
  assert(llama_dart_tokenize(vocab, piece.c_str(), 2, tokens, 4, false,
                             false) == 2);
  assert(tokens[0] == kSpaceToken && tokens[1] == kGrammarToken);
  assert(llama_dart_last_error() == nullptr);
  assert(llama_dart_tokenize(vocab, piece.c_str(), 2, tokens, 1, false,
                             false) == -2);
  assert(llama_dart_last_error() == nullptr);
  assert(llama_dart_tokenize(vocab, "!", 1, tokens, 4, false, false) ==
         kExceptionStatus);
  assert(llama_dart_last_error() != nullptr);
}

int test_barrier_bitmap_video() {
  const gguf_file_test::temp_directory dir("llamadart-bitmap-video");
  const auto projector_path = (dir.path / "projector.gguf").u8string();
  auto *metadata = gguf_init_empty();
  gguf_set_val_str(metadata, "clip.projector_type", "mlp");
  gguf_set_val_bool(metadata, "clip.has_vision_encoder", true);
  gguf_set_val_u32(metadata, "clip.vision.embedding_length", 4);
  gguf_set_val_u32(metadata, "clip.vision.attention.head_count", 1);
  gguf_set_val_u32(metadata, "clip.vision.feed_forward_length", 4);
  gguf_set_val_u32(metadata, "clip.vision.block_count", 0);
  gguf_set_val_u32(metadata, "clip.vision.projection_dim", 4);
  gguf_set_val_f32(metadata, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
  gguf_set_val_u32(metadata, "clip.vision.image_size", 2);
  gguf_set_val_u32(metadata, "clip.vision.patch_size", 2);
  const float mean[] = {0.5f, 0.5f, 0.5f};
  gguf_set_arr_data(metadata, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
  gguf_set_arr_data(metadata, "clip.vision.image_std", GGUF_TYPE_FLOAT32, mean, 3);
  auto *weights = ggml_init({4096, nullptr, false});
  auto *patch = ggml_new_tensor_4d(weights, GGML_TYPE_F32, 2, 2, 3, 4);
  ggml_set_name(patch, "v.patch_embd.weight");
  std::memset(patch->data, 0, ggml_nbytes(patch));
  gguf_add_tensor(metadata, patch);
  for (int layer : {0, 2}) {
    const auto prefix = "mm." + std::to_string(layer);
    add_tensor(metadata, weights, prefix + ".weight", 4, 4, false);
    add_tensor(metadata, weights, prefix + ".bias", 4, 0, false);
  }
  assert(gguf_write_to_file(metadata, projector_path.c_str(), false));
  gguf_free(metadata);
  ggml_free(weights);

  init_backends();
  auto params = mtmd_context_params_default();
  params.use_gpu = false;
  params.warmup = false;
  mtmd_context *ctx = llama_dart_mtmd_init_from_file(projector_path.c_str(),
                                                    nullptr, &params);
  assert(ctx != nullptr);

  const unsigned char video[] =
      "YUV4MPEG2 W2 H2 F4:1 Ip A1:1 C420jpeg\nFRAME\n"
      "\x10\x10\x10\x10\x80\x80";
  constexpr size_t video_size = sizeof(video) - 1;
  llama_dart_video_status status{};
  auto *decoder = llama_dart_video_open(ctx, nullptr, video, video_size,
                                        nullptr, &status);
  assert(status == LLAMA_DART_VIDEO_STATUS_OK && decoder != nullptr);
  llama_dart_video_free(decoder);

  assert(llama_dart_mtmd_bitmap_init_from_buf(ctx, video, video_size) == nullptr);
  assert(llama_dart_last_error() == nullptr);
  const auto video_path = dir.path / "frame.y4m";
  gguf_file_test::write_bytes(
      video_path, std::string(reinterpret_cast<const char *>(video), video_size));
  assert(llama_dart_mtmd_bitmap_init_from_file(ctx,
      video_path.u8string().c_str()) == nullptr);
  assert(llama_dart_last_error() == nullptr);
  llama_dart_exit_free(ctx);
  llama_backend_free();
  return 0;
}

// The bitmap constructors pass a decoded input through and report one that
// cannot be decoded as llama.cpp does, which is no exception. An image needs
// no mtmd context.
void test_barrier_bitmaps(const char *model_path) {
  // A red pixel as a 24-bit BMP file.
  const unsigned char image[58] = {
      'B', 'M', 58, 0, 0, 0, 0,  0,    0,  0, 54, 0, 0,    0,  40,
      0,   0,   0,  1, 0, 0, 0,  1,    0,  0, 0,  1, 0,    24, 0,
      0,   0,   0,  0, 4, 0, 0,  0,    19, 11, 0, 0, 19,   11, 0,
      0,   0,   0,  0, 0, 0, 0,  0,    0,  0, 0,  255, 0};
  mtmd_bitmap *bitmap =
      llama_dart_mtmd_bitmap_init_from_buf(nullptr, image, sizeof(image));
  assert(bitmap != nullptr);
  assert(mtmd_bitmap_get_nx(bitmap) == 1 && mtmd_bitmap_get_ny(bitmap) == 1);
  assert(llama_dart_last_error() == nullptr);
  mtmd_bitmap_free(bitmap);

  const unsigned char garbage[] = "not an image";
  assert(llama_dart_mtmd_bitmap_init_from_buf(nullptr, garbage,
                                              sizeof(garbage)) == nullptr);
  assert(llama_dart_last_error() == nullptr);

  const std::string image_path = std::string(model_path) + ".bmp";
  FILE *file = fopen(image_path.c_str(), "wb");
  assert(file != nullptr);
  assert(fwrite(image, 1, sizeof(image), file) == sizeof(image));
  fclose(file);
  bitmap = llama_dart_mtmd_bitmap_init_from_file(nullptr, image_path.c_str());
  assert(bitmap != nullptr);
  mtmd_bitmap_free(bitmap);
  assert(llama_dart_mtmd_bitmap_init_from_file(
             nullptr, (image_path + ".missing").c_str()) == nullptr);
  assert(llama_dart_last_error() == nullptr);

  const float samples[4] = {0.0f, 0.5f, -0.5f, 0.0f};
  bitmap = llama_dart_mtmd_bitmap_init_from_audio(4, samples);
  assert(bitmap != nullptr);
  assert(mtmd_bitmap_is_audio(bitmap));
  mtmd_bitmap_free(bitmap);
}

// llama.cpp throws when a grammar sampler accepts a token that its grammar
// rejects. The wrapper reports that as a failure with a message, on the
// thread that made the call only, and the process goes on. Only the
// vocabulary is loaded, which needs no backend.
int test_barrier_grammar(const char *path) {
  llama_backend_init();
  auto model_params = llama_model_default_params();
  model_params.vocab_only = true;
  llama_model *model = llama_dart_model_load_from_file(path, model_params);
  assert(model != nullptr);
  assert(llama_dart_last_error() == nullptr);
  const llama_vocab *vocab = llama_model_get_vocab(model);

  llama_sampler *rejecting = grammar_sampler(vocab, kGrammarToken);
  assert(!llama_dart_sampler_accept(rejecting, kRejectedToken));
  assert(is_grammar_stack_error(llama_dart_last_error()));
  const std::string error = llama_dart_last_error();
  llama_sampler_free(rejecting);

  // Another thread has no error of its own until it catches one, and neither
  // its error nor clearing it changes this thread's.
  std::thread([vocab] {
    assert(llama_dart_last_error() == nullptr);
    llama_sampler *sampler = grammar_sampler(vocab, kRejectedToken);
    assert(!llama_dart_sampler_accept(sampler, kGrammarToken));
    assert(is_grammar_stack_error(llama_dart_last_error()));
    assert(strstr(llama_dart_last_error(),
                  vocabulary_piece(kGrammarToken).c_str()) != nullptr);
    llama_sampler_free(sampler);
    llama_dart_clear_last_error();
    assert(llama_dart_last_error() == nullptr);
  }).join();
  assert(llama_dart_last_error() != nullptr);
  assert(error == llama_dart_last_error());
  assert(error.find(vocabulary_piece(kRejectedToken)) != std::string::npos);

  // A token that the grammar accepts is no error and clears the last one.
  llama_sampler *accepting = grammar_sampler(vocab, kGrammarToken);
  assert(llama_dart_sampler_accept(accepting, kGrammarToken));
  assert(llama_dart_last_error() == nullptr);
  llama_sampler_free(accepting);

  test_barrier_lazy_grammar(vocab);
  test_barrier_dry(vocab);
  test_barrier_tokens(vocab);
  test_barrier_bitmaps(path);

  assert(calls_in_flight_ended());
  return 0;
}

// Besides </s>, llama.cpp counts these pieces as end of generation.
const llama_token kImEndToken = 240;
const llama_token kEndOfTextToken = 250;
constexpr std::initializer_list<vocabulary_piece_override> kEogPieces = {
    {kImEndToken, "<|im_end|>", LLAMA_TOKEN_TYPE_CONTROL},
    {kEndOfTextToken, "<|endoftext|>", LLAMA_TOKEN_TYPE_CONTROL},
};

llama_model *load_vocabulary(const char *path, bool tracked) {
  llama_backend_init();
  auto params = llama_model_default_params();
  params.vocab_only = true;
  llama_model *model = tracked ? llama_dart_model_load_from_file(path, params)
                               : llama_model_load_from_file(path, params);
  assert(model != nullptr);
  return model;
}

// The guarded read returns what the unguarded per-token loop finds.
int test_model_eog_tokens(const char *path) {
  llama_model *model = load_vocabulary(path, true);
  const llama_vocab *vocab = llama_model_get_vocab(model);
  const int32_t n_vocab = llama_vocab_n_tokens(vocab);
  std::vector<llama_token> expected;
  for (llama_token token = 0; token < n_vocab; ++token) {
    if (llama_vocab_is_eog(vocab, token)) {
      expected.push_back(token);
    }
  }
  assert((expected == std::vector<llama_token>{2, kImEndToken,
                                               kEndOfTextToken}));
  const int32_t count = static_cast<int32_t>(expected.size());

  int32_t vocab_size = -5;
  assert(llama_dart_model_get_eog_tokens(model, &vocab_size, nullptr, 0) ==
         count);
  assert(vocab_size == n_vocab);
  assert(llama_dart_last_error() == nullptr);

  const llama_token guard = -7;
  for (int32_t capacity : {1, count, count + 2}) {
    std::vector<llama_token> buffer(capacity + 2, guard);
    vocab_size = -5;
    assert(llama_dart_model_get_eog_tokens(model, &vocab_size, buffer.data(),
                                           capacity) == count);
    assert(vocab_size == n_vocab);
    const int32_t copied = std::min(capacity, count);
    assert(std::equal(expected.begin(), expected.begin() + copied,
                      buffer.begin()));
    assert(std::all_of(buffer.begin() + copied, buffer.end(),
                       [&](llama_token token) { return token == guard; }));
  }
  assert(llama_dart_model_get_eog_tokens(model, nullptr, nullptr, 0) == count);

  llama_token token = guard;
  vocab_size = -5;
  assert(llama_dart_model_get_eog_tokens(nullptr, &vocab_size, &token, 1) ==
         -1);
  assert(llama_dart_model_get_eog_tokens(model, &vocab_size, &token, -1) ==
         -1);
  assert(llama_dart_model_get_eog_tokens(model, &vocab_size, nullptr, 1) ==
         -1);
  assert(vocab_size == -5 && token == guard);
  assert(llama_dart_last_error() == nullptr);

  assert(calls_in_flight_ended());
  return 0;
}

std::atomic<bool> g_eog_scan_resumed{false};

void free_eog_model(void *object) {
  if (!g_eog_scan_resumed.load()) {
    fprintf(stderr, "teardown freed the model during the EOG scan\n");
    _Exit(EXIT_FAILURE);
  }
  llama_model_free(static_cast<llama_model *>(object));
  record("eog-model");
}

// Teardown begins inside the scan and waits for it past the settle time
// before freeing the model. The call ends after teardown, so it never
// returns; the teardown thread ends the process.
void start_teardown_from_eog_scan() {
  llama_dart_exit_set_wait_ms(2000);
  std::thread([] {
    llama_dart_exit_teardown();
    const std::vector<std::string> freed = recorded();
    assert(freed == std::vector<std::string>{"eog-model"});
    std::_Exit(0);
  }).detach();
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  g_eog_scan_resumed = true;
}

int test_model_eog_teardown_wait(const char *path) {
  llama_model *model = load_vocabulary(path, false);
  assert(llama_dart_exit_track(model, free_eog_model,
                               LLAMA_DART_EXIT_STAGE_MODEL));
  llama_dart_test_set_model_eog_tokens_hook(start_teardown_from_eog_scan);
  llama_dart_model_get_eog_tokens(model, nullptr, nullptr, 0);
  assert(false);
  return 1;
}

void throw_from_eog_scan() { throw std::runtime_error("eog scan failed"); }

// An exception inside the scan is caught and reported, and the model stays
// usable for the next read.
int test_model_eog_barrier(const char *path) {
  llama_model *model = load_vocabulary(path, true);
  llama_token token = -7;
  int32_t vocab_size = -5;
  llama_dart_test_set_model_eog_tokens_hook(throw_from_eog_scan);
  assert(llama_dart_model_get_eog_tokens(model, &vocab_size, &token, 1) ==
         kExceptionStatus);
  assert(llama_dart_last_error() != nullptr);
  assert(strstr(llama_dart_last_error(), "eog scan failed") != nullptr);
  llama_dart_test_set_model_eog_tokens_hook(nullptr);
  assert(llama_dart_model_get_eog_tokens(model, &vocab_size, &token, 1) == 3);
  assert(token == 2 && vocab_size == llama_vocab_n_tokens(
                                         llama_model_get_vocab(model)));
  assert(llama_dart_last_error() == nullptr);
  assert(calls_in_flight_ended());
  return 0;
}

// A model read after teardown blocks even with invalid arguments, since the
// call is admitted before they are checked.
int test_model_eog_after_teardown() {
  llama_dart_exit_teardown();
  static std::atomic<bool> returned{false};
  std::thread([] {
    llama_dart_model_get_eog_tokens(nullptr, nullptr, nullptr, 0);
    returned = true;
  }).detach();
  sleep_ms(300);
  assert(!returned.load());
  std::_Exit(0);
}

int test_tts_context_info_after_teardown() {
  llama_dart_exit_teardown();
  static std::atomic<bool> started{false};
  static std::atomic<bool> returned{false};
  std::thread([] {
    started = true;
    llama_dart_tts_get_info_for_context(nullptr, nullptr, 0, nullptr);
    returned = true;
  }).detach();
  while (!started.load()) {
    std::this_thread::yield();
  }
  sleep_ms(300);
  assert(!returned.load());
  std::_Exit(0);
}

llama_dart_speculative *init_draft_bias_speculative(model_fixture &fixture) {
  llama_dart_speculative_params params{};
  params.type_names = "draft-simple";
  params.draft_token_max = 4;
  params.draft_min_probability = 0.0f;
  const llama_logit_bias biases[] = {{7, 1000.0f}, {2, 1000.0f}};
  auto *speculative = llama_dart_speculative_init_ext(
      fixture.model, fixture.model, fixture.context,
      llama_context_default_params(), &params, biases, 2, true);
  assert(speculative != nullptr);
  clear_memory(fixture);
  assert(llama_dart_decode(fixture.context, prompt(fixture)) == 0);
  assert(llama_dart_speculative_process_batch(speculative, prompt(fixture)));
  llama_token drafted = LLAMA_TOKEN_NULL;
  assert(llama_dart_speculative_draft(
             speculative, 0, static_cast<llama_pos>(fixture.tokens.size()), 6,
             fixture.tokens.data(), static_cast<int32_t>(fixture.tokens.size()),
             1, &drafted, 1) == 1);
  assert(drafted == 7);
  return speculative;
}

// The draft context's bias sampler is detached and freed with its session,
// whether the session is freed or torn down.
int test_model_speculative_draft_bias(const char *path) {
  static model_fixture fixture;
  fixture = load_model(path);
  llama_dart_speculative *speculative = init_draft_bias_speculative(fixture);
  llama_dart_speculative_accept(speculative, 0, 1);
  llama_dart_speculative_free(speculative);
  assert(llama_dart_exit_tracked_count() == 2);

  init_draft_bias_speculative(fixture);
  assert(llama_dart_exit_tracked_count() == 3);
  llama_dart_exit_teardown();
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
}

std::atomic<int> g_eval_failure{0};

// A graph evaluation callback that throws on request, as a backend does when
// it fails in the middle of a decode.
bool throwing_eval_callback(ggml_tensor *, bool ask, void *) {
  switch (g_eval_failure.exchange(0)) {
  case 1:
    throw std::runtime_error("evaluation failed");
  case 2:
    throw 42;
  default:
    return !ask;
  }
}

const char *throwing_accept_name(const llama_sampler *) {
  return "throwing-accept";
}

void throwing_accept(llama_sampler *, llama_token) {
  throw std::runtime_error("accept failed");
}

llama_sampler *throwing_accept_sampler() {
  static llama_sampler_i throwing_interface = [] {
    llama_sampler_i value{};
    value.name = throwing_accept_name;
    value.accept = throwing_accept;
    return value;
  }();
  return llama_sampler_init(&throwing_interface, nullptr);
}

// The same through a decode and the sampling that follows it, as generation
// runs them, and for an exception from inside the decode itself.
int test_model_barrier(const char *path) {
  model_options options;
  options.eval_callback = throwing_eval_callback;
  model_fixture fixture = load_model(path, options);
  const llama_vocab *vocab = llama_model_get_vocab(fixture.model);
  llama_sampler *greedy = greedy_sampler();
  const llama_token sampled = decode_and_sample(fixture, greedy);
  assert(sampled >= 0);
  assert(llama_dart_last_error() == nullptr);

  const llama_token other =
      sampled == kGrammarToken ? kRejectedToken : kGrammarToken;
  const auto rejecting_chain = [vocab, other] {
    llama_sampler *chain = greedy_sampler();
    llama_sampler_chain_add(chain, grammar_sampler(vocab, other));
    return chain;
  };
  // The greedy sampler selects the token before the grammar sees it, and the
  // grammar leaves it at -inf: the sample is refused before the chain accepts
  // it, which would be the exception of a grammar that rejects the token.
  llama_sampler *chain = rejecting_chain();
  assert(llama_dart_sampler_sample(chain, fixture.context, -1) == -1);
  assert(strstr(llama_dart_last_error(), "non-finite") != nullptr);
  llama_sampler_free(chain);

  chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
  llama_sampler_chain_add(chain, llama_sampler_init_greedy());
  llama_sampler_chain_add(chain, throwing_accept_sampler());
  assert(llama_dart_sampler_sample(chain, fixture.context, -1) == -1);
  assert(std::string(llama_dart_last_error()) == "accept failed");
  llama_sampler_free(chain);

  chain = rejecting_chain();
  const int32_t index = -1;
  llama_token draft = 0;
  llama_token accepted = 0;
  assert(llama_dart_sampler_sample_and_accept_n(
             chain, fixture.context, &index, 1, &draft, 0, &accepted, 1) ==
         kExceptionStatus);
  assert(strstr(llama_dart_last_error(), "non-finite") != nullptr);
  llama_sampler_free(chain);

  chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
  llama_sampler_chain_add(chain, llama_sampler_init_greedy());
  llama_sampler_chain_add(chain, throwing_accept_sampler());
  assert(llama_dart_sampler_sample_and_accept_n(
             chain, fixture.context, &index, 1, &draft, 0, &accepted, 1) ==
         kExceptionStatus);
  assert(std::string(llama_dart_last_error()) == "accept failed");
  llama_sampler_free(chain);

  // A sampler's exception leaves the context usable, and a call that
  // succeeds clears the error.
  assert(llama_dart_sampler_sample(greedy, fixture.context, -1) == sampled);
  assert(llama_dart_last_error() == nullptr);

  // A failure that llama.cpp reports itself is not an exception: it keeps
  // its own return value and leaves no last error.
  llama_token invalid = -2;
  clear_memory(fixture);
  const int32_t status =
      llama_dart_decode(fixture.context, llama_batch_get_one(&invalid, 1));
  assert(status != 0 && status != LLAMA_DART_STATUS_EXCEPTION);
  assert(llama_dart_last_error() == nullptr);
  auto context_params = llama_context_default_params();
  context_params.n_seq_max = 1u << 20;
  assert(llama_dart_init_from_model(fixture.model, context_params) == nullptr);
  assert(llama_dart_last_error() == nullptr);
  assert(llama_dart_exit_tracked_count() == 2);
  assert(decode_and_sample(fixture, greedy) == sampled);
  llama_sampler_free(greedy);

  // An exception from inside a decode. The context is only freed afterwards.
  clear_memory(fixture);
  g_eval_failure.store(1);
  assert(llama_dart_decode(fixture.context, prompt(fixture)) ==
         kExceptionStatus);
  assert(std::string(llama_dart_last_error()) == "evaluation failed");
  g_eval_failure.store(2);
  assert(llama_dart_decode(fixture.context, prompt(fixture)) ==
         LLAMA_DART_STATUS_EXCEPTION);
  assert(std::string(llama_dart_last_error()) == "unknown C++ exception");

  assert(calls_in_flight_ended());
  return 0;
}

// Each thrown evaluation gets a fresh context: a failed one is only freed.
int test_model_process_barrier(const char *path) {
  for (int failure : {1, 2}) {
    model_options options;
    options.cpu_only = true;
    options.eval_callback = throwing_eval_callback;
    auto fixture = load_model(path, options);
    auto batch = extended_prompt(fixture);
    g_eval_failure.store(failure);
    assert(llama_dart_process(fixture.context, LLAMA_PROCESS_TYPE_DECODE,
                              batch.get()) == LLAMA_DART_STATUS_EXCEPTION);
    assert(std::string(llama_dart_last_error()) ==
           (failure == 1 ? "evaluation failed" : "unknown C++ exception"));
    // Rejection clears a stale error, and touches no failed context.
    assert(llama_dart_process(nullptr, LLAMA_PROCESS_TYPE_ENCODE, nullptr) ==
           LLAMA_DART_PROCESS_STATUS_UNSUPPORTED_TYPE);
    assert(llama_dart_last_error() == nullptr);
    llama_dart_exit_free(fixture.context);
    llama_dart_exit_free(fixture.model);
  }
  assert(calls_in_flight_ended());
  return 0;
}

// A sampler that selects the tokens of a script, whatever the logits are, and
// records what it is made to accept.
struct scripted_sampler {
  std::vector<llama_token> script;
  size_t next = 0;
  std::vector<llama_token> accepted;
};

const char *scripted_name(const llama_sampler *) { return "scripted"; }

void scripted_accept(llama_sampler *sampler, llama_token token) {
  static_cast<scripted_sampler *>(sampler->ctx)->accepted.push_back(token);
}

void scripted_apply(llama_sampler *sampler, llama_token_data_array *candidates) {
  auto *state = static_cast<scripted_sampler *>(sampler->ctx);
  assert(state->next < state->script.size());
  const llama_token token = state->script[state->next++];
  for (size_t i = 0; i < candidates->size; ++i) {
    if (candidates->data[i].id == token) {
      candidates->selected = static_cast<int64_t>(i);
      return;
    }
  }
  assert(false && "the scripted token is not a candidate");
}

llama_sampler *scripted(scripted_sampler *state) {
  static llama_sampler_i scripted_interface = [] {
    llama_sampler_i value{};
    value.name = scripted_name;
    value.accept = scripted_accept;
    value.apply = scripted_apply;
    return value;
  }();
  return llama_sampler_init(&scripted_interface, state);
}

using tokens = std::vector<llama_token>;

#if LLAMADART_HAS_REASONING_BUDGET_MULTI
struct reasoning_grammar_record {
  tokens accepted;
  int *frees;
  llama_token rejected = LLAMA_TOKEN_NULL;
  reasoning_grammar_record **clone_out = nullptr;
};

using reasoning_sampler_ptr = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

llama_sampler *recording_reasoning_grammar(reasoning_grammar_record *record) {
  static llama_sampler_i interface = [] {
    llama_sampler_i result{};
    result.accept = [](llama_sampler *sampler, llama_token token) {
      auto &state = *static_cast<reasoning_grammar_record *>(sampler->ctx);
      if (state.rejected == token) {
        throw std::runtime_error("reasoning grammar rejected token");
      }
      state.accepted.push_back(token);
    };
    result.apply = [](llama_sampler *, llama_token_data_array *) {};
    result.reset = [](llama_sampler *sampler) {
      static_cast<reasoning_grammar_record *>(sampler->ctx)->accepted.clear();
    };
    result.clone = [](const llama_sampler *sampler) {
      const auto *state =
          static_cast<const reasoning_grammar_record *>(sampler->ctx);
      auto *clone = new reasoning_grammar_record{state->accepted, state->frees,
                                                 state->rejected};
      if (state->clone_out != nullptr) {
        *state->clone_out = clone;
      }
      return recording_reasoning_grammar(clone);
    };
    result.free = [](llama_sampler *sampler) {
      auto *state = static_cast<reasoning_grammar_record *>(sampler->ctx);
      ++*state->frees;
      delete state;
    };
    return result;
  }();
  return llama_sampler_init(&interface, record);
}

tokens reasoning_tokenize(const llama_vocab *vocab, const std::string &text) {
  tokens result(text.size() + 1);
  const int32_t size = llama_tokenize(vocab, text.c_str(), text.size(),
                                     result.data(), result.size(), false, true);
  assert(size > 0);
  result.resize(size);
  return result;
}

void check_reasoning_logits(llama_sampler *sampler, llama_token token,
                            bool forcing) {
  const llama_token distractor = token == 0 ? 1 : 0;
  llama_token_data choices[] = {{token, 1.0f, 0.0f}, {distractor, 1.0f, 0.0f}};
  llama_token_data_array candidates{choices, 2, -1, false};
  llama_sampler_apply(sampler, &candidates);
  assert(std::isfinite(choices[0].logit));
  assert(std::isfinite(choices[1].logit) == !forcing);
}

void check_reasoning_forced(llama_sampler *sampler, const tokens &expected,
                            size_t offset = 0) {
  for (size_t i = offset; i < expected.size(); ++i) {
    check_reasoning_logits(sampler, expected[i], true);
    check_reasoning_logits(sampler, expected[i], true);
    assert(llama_dart_sampler_accept(sampler, expected[i]));
  }
  check_reasoning_logits(sampler, expected.back(), false);
}

int test_reasoning_budget(const char *path, bool qwen35) {
  init_backends();
  auto params = llama_model_default_params();
  static ggml_backend_dev_t no_devices[] = {nullptr};
  params.devices = no_devices;
  params.n_gpu_layers = 0;
  params.vocab_only = true;
  const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
      llama_model_load_from_file(path, params), llama_model_free);
  assert(model);
  const auto *vocab = llama_model_get_vocab(model.get());
  const auto tokenize = [&](const std::string &text) {
    return reasoning_tokenize(vocab, text);
  };
  const char *start = "<think>";
  const char *end = "</think>";
  const char *opener = "<tool_call>";
  const std::vector<const char *> ends = {"\n</think>", end, opener};
  const auto start_tokens = tokenize(start);
  const auto end_tokens = tokenize(end);
  const auto opener_tokens = tokenize(opener);
  assert(start_tokens.size() == 1 && end_tokens.size() == 1 &&
         opener_tokens.size() == 1);
  const auto other = llama_vocab_eos(vocab);
  assert(other != LLAMA_TOKEN_NULL && other != start_tokens[0] &&
         other != end_tokens[0] && other != opener_tokens[0]);
  const auto accept = [](llama_sampler *sampler, const tokens &input) {
    for (llama_token token : input) {
      assert(llama_dart_sampler_accept(sampler, token));
    }
  };
  const auto create = [&](const std::vector<const char *> &natural, int32_t replay,
                          const tokens &prompt, int32_t budget,
                          const char *message, bool pause, llama_sampler *grammar) {
    reasoning_sampler_ptr result(llama_dart_sampler_init_reasoning_budget_multi(
        vocab, start, end, message, natural.data(), natural.size(), replay,
        budget, pause, grammar, prompt.data(), prompt.size()),
        llama_sampler_free);
    assert(result);
    return result;
  };

  {
    int frees = 0;
    auto *record = new reasoning_grammar_record{{}, &frees};
    reasoning_sampler_ptr grammar(recording_reasoning_grammar(record), llama_sampler_free);
    const auto rejected = [&](const llama_vocab *v, const char *s, const char *e,
                              const char *const *n, int32_t count, int32_t replay,
                              int32_t budget, const llama_token *prompt, int32_t size) {
      assert(llama_dart_sampler_init_reasoning_budget_multi(
          v, s, e, nullptr, n, count, replay, budget, true, grammar.get(),
          prompt, size) == nullptr);
      assert(llama_dart_last_error() == nullptr);
      assert(frees == 0);
    };
    rejected(nullptr, start, end, ends.data(), 3, 2, 1, nullptr, 0);
    rejected(vocab, nullptr, end, ends.data(), 3, 2, 1, nullptr, 0);
    rejected(vocab, "", end, ends.data(), 3, 2, 1, nullptr, 0);
    rejected(vocab, start, nullptr, ends.data(), 3, 2, 1, nullptr, 0);
    rejected(vocab, start, "", ends.data(), 3, 2, 1, nullptr, 0);
    rejected(vocab, start, end, nullptr, 3, 2, 1, nullptr, 0);
    rejected(vocab, start, end, ends.data(), 0, -1, 1, nullptr, 0);
    rejected(vocab, start, end, ends.data(), -1, -1, 1, nullptr, 0);
    rejected(vocab, start, end, ends.data(), 3, -2, 1, nullptr, 0);
    rejected(vocab, start, end, ends.data(), 3, 3, 1, nullptr, 0);
    rejected(vocab, start, end, ends.data(), 3, 2, -1, nullptr, 0);
    rejected(vocab, start, end, ends.data(), 3, 2, 1, nullptr, -1);
    rejected(vocab, start, end, ends.data(), 3, 2, 1, nullptr, 1);
    for (const char *bad : {static_cast<const char *>(nullptr), ""}) {
      const char *invalid[] = {end, bad};
      rejected(vocab, start, end, invalid, 2, -1, 1, nullptr, 0);
    }
    accept(grammar.get(), opener_tokens);
    assert(record->accepted == opener_tokens);
    grammar.reset();
    assert(frees == 1);
  }

  const auto then_force = [&](const char *message, size_t exact_count) {
    const std::string text = std::string(message) + end;
    const auto forced = tokenize(text);
    if (qwen35) {
      assert(forced.size() == exact_count);
      std::string decoded(text.size() + 1, '\0');
      const int32_t size = llama_detokenize(vocab, forced.data(), forced.size(),
                                           decoded.data(), decoded.size(), false, true);
      assert(size == static_cast<int32_t>(text.size()));
      decoded.resize(size);
      assert(decoded == text);
      if (exact_count == 3) {
        assert((forced == tokens{248058, 198, 248069}));
      }
    }
    int frees = 0;
    auto *record = new reasoning_grammar_record{{}, &frees};
    auto multi = create(ends, 2, start_tokens, 0, message, true,
                        recording_reasoning_grammar(record));
    check_reasoning_forced(multi.get(), forced);
    assert(record->accepted.empty());
    accept(multi.get(), start_tokens);
    check_reasoning_logits(multi.get(), forced.front(), true);
    multi.reset();
    assert(frees == 1);
  };
  then_force("<tool_call>\n", 3);
  const char *embedded_primary = qwen35
      ? "</think> then <think> <tool_call>\n"
      : "</think><think><tool_call>\n";
  then_force(embedded_primary, 8);
  then_force(qwen35 ? "BUDGET1949 <tool_call> must stay\n"
                    : "<think><tool_call><think>\n", 13);

  {
    auto legacy = [&](const char *message, const tokens &prompt) {
      return reasoning_sampler_ptr(llama_dart_sampler_init_reasoning_budget(
          vocab, start, end, message, 0, false, nullptr, prompt.data(),
          prompt.size()), llama_sampler_free);
    };
    auto opener_is_payload = legacy("<tool_call>\n", start_tokens);
    assert(opener_is_payload);
    check_reasoning_forced(opener_is_payload.get(), tokenize("<tool_call>\n</think>"));
    auto historical_early_end = legacy("</think><tool_call>", start_tokens);
    assert(historical_early_end);
    check_reasoning_forced(historical_early_end.get(), end_tokens);

    auto closed = legacy(nullptr, tokenize("<think></think>"));
    assert(closed);
    check_reasoning_logits(closed.get(), other, false);
    auto reopened = legacy(nullptr, tokenize("<think></think><think>"));
    assert(reopened);
    check_reasoning_forced(reopened.get(), end_tokens);
  }

  {
    int frees = 0;
    reasoning_grammar_record *cloned_record = nullptr;
    auto *record = new reasoning_grammar_record{
        {}, &frees, LLAMA_TOKEN_NULL, &cloned_record};
    const char *message = embedded_primary;
    const auto forced = tokenize(std::string(message) + end);
    auto multi = create(ends, 2, start_tokens, 2, message, true,
                        recording_reasoning_grammar(record));
    check_reasoning_logits(multi.get(), other, false);
    accept(multi.get(), {other, other});
    check_reasoning_logits(multi.get(), forced.front(), true);
    accept(multi.get(), {forced.front()});
    reasoning_sampler_ptr clone(llama_sampler_clone(multi.get()), llama_sampler_free);
    assert(clone);
    assert(cloned_record != nullptr);
    check_reasoning_forced(multi.get(), forced, 1);
    check_reasoning_forced(clone.get(), forced, 1);
    assert(record->accepted.empty());

    accept(multi.get(), start_tokens);
    accept(multi.get(), {other, other});
    check_reasoning_logits(multi.get(), forced.front(), true);
    accept(multi.get(), {forced.front()});
    llama_sampler_reset(multi.get());
    assert(record->accepted.empty());
    check_reasoning_logits(multi.get(), other, false);
    accept(multi.get(), start_tokens);
    check_reasoning_logits(multi.get(), other, false);
    accept(multi.get(), {other, other});
    check_reasoning_forced(multi.get(), forced);
    assert(record->accepted == start_tokens);

    accept(clone.get(), start_tokens);
    check_reasoning_logits(clone.get(), other, false);
    accept(clone.get(), {other, other});
    check_reasoning_forced(clone.get(), forced);
    accept(clone.get(), start_tokens);
    accept(clone.get(), {other, other});
    check_reasoning_logits(clone.get(), forced.front(), true);
    llama_sampler_reset(clone.get());
    check_reasoning_logits(clone.get(), other, false);
    accept(clone.get(), start_tokens);
    accept(clone.get(), {other});
    accept(clone.get(), opener_tokens);
    assert(
        (cloned_record->accepted == tokens{start_tokens[0], opener_tokens[0]}));
    check_reasoning_logits(clone.get(), other, false);
    accept(clone.get(), start_tokens);
    accept(clone.get(), {other, other});
    check_reasoning_forced(clone.get(), forced);
  }

  {
    const tokens partial = {start_tokens[0], opener_tokens[0]};
    const char *alt = "<tool_call><tool_call>";
    const std::vector<const char *> two_token_ends = {ends[0], end, alt};
    const auto alt_tokens = tokenize(alt);
    assert((alt_tokens == tokens{opener_tokens[0], opener_tokens[0]}));
    int frees = 0;
    auto *record = new reasoning_grammar_record{{}, &frees};
    auto multi = create(two_token_ends, 2, start_tokens, 4, nullptr, true,
                        recording_reasoning_grammar(record));
    accept(multi.get(), {opener_tokens[0], other, opener_tokens[0]});
    assert(record->accepted.empty());
    accept(multi.get(), {opener_tokens[0]});
    assert(record->accepted == alt_tokens);
    check_reasoning_logits(multi.get(), other, false);
    accept(multi.get(), {other, other});
    assert((record->accepted == tokens{opener_tokens[0], opener_tokens[0], other, other}));

    auto prefilled_partial = create(two_token_ends, -1, partial, 0, nullptr, true, nullptr);
    check_reasoning_forced(prefilled_partial.get(), end_tokens);
    auto prefilled_complete = create(two_token_ends, -1,
        {start_tokens[0], opener_tokens[0], opener_tokens[0]}, 0, nullptr, true, nullptr);
    check_reasoning_logits(prefilled_complete.get(), other, false);
  }

  for (bool pause : {true, false}) {
    int frees = 0;
    auto *record = new reasoning_grammar_record{{}, &frees};
    auto multi = create(ends, 2, start_tokens, 1, nullptr, pause,
                        recording_reasoning_grammar(record));
    accept(multi.get(), opener_tokens);
    assert(record->accepted == opener_tokens);
    check_reasoning_logits(multi.get(), other, false);
    accept(multi.get(), {other});
    assert((record->accepted == tokens{opener_tokens[0], other}));
  }

  {
    // A standalone three-byte UTF-8 lead byte exhausts the budget mid-character.
    llama_token incomplete = LLAMA_TOKEN_NULL;
    const auto vocab_size = llama_vocab_n_tokens(vocab);
    for (llama_token token = 0; token < vocab_size; ++token) {
      char piece;
      if (llama_token_to_piece(vocab, token, &piece, 1, 0, false) == 1 &&
          piece == '\xe2') {
        incomplete = token;
        break;
      }
    }
    assert(incomplete != LLAMA_TOKEN_NULL);
    int frees = 0;
    auto *record = new reasoning_grammar_record{{}, &frees};
    auto multi = create(ends, 2, start_tokens, 1, nullptr, true,
                        recording_reasoning_grammar(record));
    accept(multi.get(), {incomplete});
    check_reasoning_logits(multi.get(), opener_tokens[0], false);
    assert(record->accepted.empty());
    accept(multi.get(), opener_tokens);
    check_reasoning_logits(multi.get(), other, false);
    assert(record->accepted == opener_tokens);
    accept(multi.get(), {other});
    assert((record->accepted == tokens{opener_tokens[0], other}));
  }

  {
    int frees = 0;
    auto *record = new reasoning_grammar_record{{}, &frees};
    auto multi = create(ends, 2, start_tokens, 0, "<tool_call>\n", false,
                        recording_reasoning_grammar(record));
    const auto expected = tokenize("<tool_call>\n</think>");
    check_reasoning_forced(multi.get(), expected);
    assert(record->accepted == expected);
  }

  {
    int frees = 0;
    auto *record = new reasoning_grammar_record{{}, &frees, opener_tokens[0]};
    auto multi = create(ends, 2, start_tokens, 1, nullptr, true,
                        recording_reasoning_grammar(record));
    assert(!llama_dart_sampler_accept(multi.get(), opener_tokens[0]));
    assert(std::string(llama_dart_last_error()) == "reasoning grammar rejected token");
    accept(multi.get(), {other});
    assert((record->accepted == tokens{other}));
  }

  {
    int frees = 0;
    auto *record = new reasoning_grammar_record{{}, &frees};
    auto multi = create(ends, -1, start_tokens, 1, nullptr, true,
                        recording_reasoning_grammar(record));
    accept(multi.get(), opener_tokens);
    assert(record->accepted.empty());
    check_reasoning_logits(multi.get(), other, false);

    const auto closed = tokenize("<think><tool_call>");
    auto *prefilled_record = new reasoning_grammar_record{{}, &frees};
    auto prefilled = create(ends, 2, closed, 0, nullptr, true,
                            recording_reasoning_grammar(prefilled_record));
    assert(prefilled_record->accepted.empty());
    check_reasoning_logits(prefilled.get(), other, false);
    accept(prefilled.get(), {other});
    assert((prefilled_record->accepted == tokens{other}));
    auto reopened = create(ends, -1, tokenize("<think><tool_call><think>"), 0,
                           nullptr, true, nullptr);
    check_reasoning_forced(reopened.get(), end_tokens);
  }

  {
    int frees = 0;
    auto *record = new reasoning_grammar_record{{}, &frees};
    const auto with_newline = tokenize(ends[0]);
    assert(with_newline.size() > end_tokens.size() && with_newline.back() == end_tokens[0]);
    auto multi = create(ends, 0, start_tokens, with_newline.size(), nullptr, true,
                        recording_reasoning_grammar(record));
    accept(multi.get(), with_newline);
    assert(record->accepted == with_newline);
    auto *bare_record = new reasoning_grammar_record{{}, &frees};
    auto bare = create(ends, 0, start_tokens, 1, nullptr, true,
                       recording_reasoning_grammar(bare_record));
    accept(bare.get(), end_tokens);
    assert(bare_record->accepted.empty());
    check_reasoning_logits(bare.get(), other, false);
    accept(bare.get(), {other});
    assert((bare_record->accepted == tokens{other}));
  }
  return 0;
}
#endif

// llama_dart_sampler_sample_and_accept_n makes the sampler accept each token
// it returns exactly once, also when the context's backend sampler chose it,
// and stops at an end-of-generation token that the draft predicted, as
// llama.cpp's common_sampler_sample_and_accept_n does.
int test_model_sample_accept(const char *path) {
  init_backends();
  auto model_params = llama_model_default_params();
  // On the CPU, where every device can run the backend sampler's argmax: the
  // Metal device of a virtual machine cannot.
  static ggml_backend_dev_t no_devices[] = {nullptr};
  model_params.n_gpu_layers = 0;
  model_params.devices = no_devices;
  llama_model *model = llama_dart_model_load_from_file(path, model_params);
  assert(model != nullptr);
  const llama_vocab *vocab = llama_model_get_vocab(model);
  const llama_token eog = llama_vocab_eos(vocab);
  assert(eog != LLAMA_TOKEN_NULL && llama_vocab_is_eog(vocab, eog));

  // Four positions with logits, as a target decode of a draft has them.
  tokens input = {7, 8, 9, 10};
  std::vector<llama_pos> positions = {0, 1, 2, 3};
  std::vector<int32_t> sequence_counts(input.size(), 1);
  llama_seq_id sequence = 0;
  std::vector<llama_seq_id *> sequences(input.size(), &sequence);
  std::vector<int8_t> outputs(input.size(), 1);
  const llama_batch batch = {static_cast<int32_t>(input.size()),
                             input.data(),
                             nullptr,
                             positions.data(),
                             sequence_counts.data(),
                             sequences.data(),
                             outputs.data()};
  const std::vector<int32_t> indices = {0, 1, 2, 3};
  tokens sampled(indices.size(), LLAMA_TOKEN_NULL);
  const auto sample_and_accept = [&](llama_context *context,
                                     scripted_sampler &state,
                                     const tokens &draft) {
    llama_sampler *sampler = scripted(&state);
    const int32_t count = llama_dart_sampler_sample_and_accept_n(
        sampler, context, indices.data(),
        static_cast<int32_t>(draft.size()) + 1, draft.data(),
        static_cast<int32_t>(draft.size()), sampled.data(),
        static_cast<int32_t>(sampled.size()));
    llama_sampler_free(sampler);
    assert(count >= 0);
    return tokens(sampled.begin(), sampled.begin() + count);
  };

  auto context_params = llama_context_default_params();
  context_params.n_ctx = 64;
  llama_context *context = llama_dart_init_from_model(model, context_params);
  assert(context != nullptr);
  assert(llama_dart_decode(context, batch) == 0);

  // Every draft token matches: one more token is sampled after them.
  scripted_sampler all_match{{20, 21, 22, 23}};
  assert(sample_and_accept(context, all_match, {20, 21, 22}) ==
         tokens({20, 21, 22, 23}));
  assert(all_match.accepted == tokens({20, 21, 22, 23}));

  // The first mismatch ends it with the sampler's own token.
  scripted_sampler mismatch{{20, 30, 22, 23}};
  assert(sample_and_accept(context, mismatch, {20, 21, 22}) ==
         tokens({20, 30}));
  assert(mismatch.accepted == tokens({20, 30}));

  // An end of generation that the draft predicted ends it too: the draft
  // tokens after it are not output and must not reach the sampler.
  scripted_sampler stops{{20, eog, 22, 23}};
  const tokens after_eog = sample_and_accept(context, stops, {20, eog, 22});
  assert(after_eog == tokens({20, eog}));
  assert(stops.accepted == tokens({20, eog}));

  // As the last draft token it is still followed by the target's own sample.
  scripted_sampler last{{20, 21, eog, 23}};
  assert(sample_and_accept(context, last, {20, 21, eog}) ==
         tokens({20, 21, eog, 23}));
  assert(last.accepted == tokens({20, 21, eog, 23}));
  llama_dart_exit_free(context);

  // A context with a backend sampler has chosen the token already.
  llama_sampler *backend_chain = greedy_sampler();
  llama_sampler_seq_config backend_sampler = {0, backend_chain};
  context_params.samplers = &backend_sampler;
  context_params.n_samplers = 1;
  context = llama_dart_init_from_model(model, context_params);
  assert(context != nullptr);
  llama_token last_input = input.back();
  assert(llama_dart_decode(context, llama_batch_get_one(&last_input, 1)) == 0);
  const llama_token chosen = llama_get_sampled_token_ith(context, -1);
  assert(chosen != LLAMA_TOKEN_NULL);

  scripted_sampler plain;
  llama_sampler *sampler = scripted(&plain);
  assert(llama_dart_sampler_sample(sampler, context, -1) == chosen);
  llama_sampler_free(sampler);
  assert(plain.accepted == tokens({chosen}));

  scripted_sampler counted;
  sampler = scripted(&counted);
  const int32_t last_index = -1;
  llama_token draft = 0;
  assert(llama_dart_sampler_sample_and_accept_n(sampler, context, &last_index,
                                                1, &draft, 0, sampled.data(),
                                                1) == 1);
  llama_sampler_free(sampler);
  assert(sampled[0] == chosen);
  assert(counted.accepted == tokens({chosen}));

  llama_dart_exit_free(context);
  llama_sampler_free(backend_chain);
  llama_dart_exit_free(model);
  return 0;
}

// A sampler that sets every candidate's logit to a value from its
// `after`-th apply on, as a chain does when its filters leave nothing finite.
struct logit_override {
  float value;
  int after = 0;
  int applied = 0;
};

const char *logit_override_name(const llama_sampler *) {
  return "logit-override";
}

void logit_override_apply(llama_sampler *sampler,
                          llama_token_data_array *candidates) {
  auto *state = static_cast<logit_override *>(sampler->ctx);
  if (state->applied++ < state->after) {
    return;
  }
  for (size_t i = 0; i < candidates->size; ++i) {
    candidates->data[i].logit = state->value;
  }
}

llama_sampler *logit_override_sampler(logit_override *state) {
  static llama_sampler_i logit_override_interface = [] {
    llama_sampler_i value{};
    value.name = logit_override_name;
    value.apply = logit_override_apply;
    return value;
  }();
  return llama_sampler_init(&logit_override_interface, state);
}

// A sampler selection with a logit that is not finite is rejected before the
// sampler accepts it, by both sampling exports. Accepting it ends the
// process when a grammar has not finished: an end-of-generation token reaches
// GGML_ABORT in llama_grammar_accept_impl.
int test_model_nonfinite_selection(const char *path) {
  init_backends();
  auto model_params = llama_model_default_params();
  static ggml_backend_dev_t no_devices[] = {nullptr};
  model_params.n_gpu_layers = 0;
  model_params.devices = no_devices;
  llama_model *model = llama_dart_model_load_from_file(path, model_params);
  assert(model != nullptr);
  const llama_vocab *vocab = llama_model_get_vocab(model);
  const llama_token eog = llama_vocab_eos(vocab);
  assert(eog != LLAMA_TOKEN_NULL && llama_vocab_is_eog(vocab, eog));

  tokens input = {7, 8, 9, 10};
  std::vector<llama_pos> positions = {0, 1, 2, 3};
  std::vector<int32_t> sequence_counts(input.size(), 1);
  llama_seq_id sequence = 0;
  std::vector<llama_seq_id *> sequences(input.size(), &sequence);
  std::vector<int8_t> outputs(input.size(), 1);
  const llama_batch batch = {static_cast<int32_t>(input.size()),
                             input.data(),
                             nullptr,
                             positions.data(),
                             sequence_counts.data(),
                             sequences.data(),
                             outputs.data()};
  const std::vector<int32_t> indices = {0, 1, 2, 3};
  auto context_params = llama_context_default_params();
  context_params.n_ctx = 64;
  llama_context *context = llama_dart_init_from_model(model, context_params);
  assert(context != nullptr);
  assert(llama_dart_decode(context, batch) == 0);

  const auto has_error = [](const char *fragment) {
    const char *error = llama_dart_last_error();
    return error != nullptr && strstr(error, fragment) != nullptr;
  };
  const llama_token kUntouched = 12345;
  const auto sample_n = [&](llama_sampler *sampler, int32_t count,
                            tokens draft, tokens &out) {
    // The export rejects a null draft pointer, which an empty vector has.
    draft.push_back(LLAMA_TOKEN_NULL);
    return llama_dart_sampler_sample_and_accept_n(
        sampler, context, indices.data(), count, draft.data(), count - 1,
        out.data(), static_cast<int32_t>(out.size()));
  };

  // Every candidate is -inf under an unfinished grammar and the chain still
  // selects the end of generation.
  for (const bool batched : {false, true}) {
    logit_override masked{-INFINITY};
    scripted_sampler selects_eog{{eog}};
    llama_sampler *chain =
        llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, logit_override_sampler(&masked));
    llama_sampler_chain_add(chain, grammar_sampler(vocab, kGrammarToken));
    llama_sampler_chain_add(chain, scripted(&selects_eog));
    tokens out = {kUntouched};
    if (batched) {
      assert(sample_n(chain, 1, {}, out) == kExceptionStatus);
      assert(out[0] == kUntouched);
    } else {
      assert(llama_dart_sampler_sample(chain, context, -1) ==
             LLAMA_TOKEN_NULL);
    }
    assert(has_error("non-finite"));
    assert(selects_eog.accepted.empty());
    llama_sampler_free(chain);
  }

  // NaN and +inf are not finite either, and a chain that selects nothing
  // reports it where llama.cpp's own sampling asserts.
  for (const float value : {NAN, INFINITY}) {
    logit_override override_state{value};
    scripted_sampler script{{20}};
    llama_sampler *chain =
        llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, logit_override_sampler(&override_state));
    llama_sampler_chain_add(chain, scripted(&script));
    assert(llama_dart_sampler_sample(chain, context, -1) == LLAMA_TOKEN_NULL);
    assert(has_error("non-finite"));
    assert(script.accepted.empty());
    llama_sampler_free(chain);
  }
  {
    logit_override unchanged{0.0f, 1 << 30};
    llama_sampler *chain =
        llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, logit_override_sampler(&unchanged));
    assert(llama_dart_sampler_sample(chain, context, -1) == LLAMA_TOKEN_NULL);
    assert(has_error("selected no candidate"));
    tokens out = {kUntouched};
    assert(sample_n(chain, 1, {}, out) == kExceptionStatus);
    assert(has_error("selected no candidate"));
    assert(out[0] == kUntouched);
    llama_sampler_free(chain);
  }

  // The batched export stops at the failing step: the token before it was
  // accepted and the failing one neither accepted nor output.
  {
    logit_override masked_second{-INFINITY, 1};
    scripted_sampler script{{20, 21}};
    llama_sampler *chain =
        llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, logit_override_sampler(&masked_second));
    llama_sampler_chain_add(chain, scripted(&script));
    tokens out = {kUntouched, kUntouched};
    assert(sample_n(chain, 2, {20}, out) == kExceptionStatus);
    assert(has_error("non-finite"));
    assert(script.accepted == tokens({20}));
    assert(out[1] == kUntouched);
    llama_sampler_free(chain);
  }

  // A valid selection is unchanged, accepts once and clears the error.
  {
    logit_override finite{0.0f, 1 << 30};
    scripted_sampler script{{20, 21}};
    llama_sampler *chain =
        llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, logit_override_sampler(&finite));
    llama_sampler_chain_add(chain, scripted(&script));
    assert(llama_dart_sampler_sample(chain, context, -1) == 20);
    assert(llama_dart_last_error() == nullptr);
    tokens out = {kUntouched};
    assert(sample_n(chain, 1, {}, out) == 1 && out[0] == 21);
    assert(llama_dart_last_error() == nullptr);
    assert(script.accepted == tokens({20, 21}));
    llama_sampler_free(chain);
  }
  llama_sampler *greedy = greedy_sampler();
  assert(llama_dart_sampler_sample(greedy, context, -1) >= 0);
  assert(llama_dart_last_error() == nullptr);
  llama_sampler_free(greedy);

  llama_dart_exit_free(context);
  llama_dart_exit_free(model);
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  const std::string scenario = argc > 1 ? argv[1] : "";
  const char *first = argc > 2 ? argv[2] : nullptr;
  const char *second = argc > 3 ? argv[3] : nullptr;
  // Forks, so it runs before anything starts a thread.
  if (scenario == "exit-status") {
    return test_exit_status();
  }
#if defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__)
  if (scenario.rfind("gpu-exit-", 0) == 0) {
    return test_gpu_hardware_exit(scenario, first, second, argc > 4 ? atoi(argv[4]) : 300);
  }
  if (scenario == "exit-gpu-fork-child") {
    return test_exit_gpu_fork_child();
  }
  if (scenario.rfind("exit-gpu-", 0) == 0 || scenario == "exit-no-gpu-not-armed") {
    return test_exit_gpu(scenario, first, second);
  }
#endif
  // Keeps llama.cpp's device, load and decode logs out of the test output.
  llama_dart_set_log_level(3);
  if (scenario == "process-type") {
    return test_process_type();
  }
  if (scenario == "dispose") {
    return test_dispose();
  }
  if (scenario == "order") {
    return test_order();
  }
  if (scenario == "repeat") {
    return test_repeat();
  }
  if (scenario == "in-flight") {
    return test_in_flight();
  }
  if (scenario == "nested") {
    return test_nested();
  }
  if (scenario == "settle") {
    return test_settle();
  }
  if (scenario == "timeout") {
    return test_timeout();
  }
  if (scenario == "default-wait") {
    return test_default_wait();
  }
  if (scenario == "default-timeout") {
    return test_default_timeout();
  }
  if (scenario == "asr-step-wait") {
    return test_asr_step_wait();
  }
  if (scenario == "idle-wait") {
    return test_idle_wait();
  }
  if (scenario == "own-call") {
    return test_own_call();
  }
  if (scenario == "blocked") {
    return test_blocked();
  }
  if (scenario == "exit") {
    return test_exit();
  }
  if (scenario == "exit-in-flight") {
    return test_exit_in_flight();
  }
  if (scenario == "eog-after-teardown") {
    return test_model_eog_after_teardown();
  }
  if (scenario == "tts-context-info-after-teardown") {
    return test_tts_context_info_after_teardown();
  }
  if (scenario == "exit-late-calls") {
    return test_exit_late_calls();
  }
  if (scenario == "late-static") {
    return test_late_static();
  }
  if (scenario == "free-in-flight") {
    return test_free_in_flight();
  }
  if (scenario == "free-timeout") {
    return test_free_timeout();
  }
  if (scenario == "graph") {
    return test_graph();
  }
  if (scenario == "barrier-free") {
    return test_barrier_free();
  }
  if (scenario == "barrier-free-idle") {
    return test_barrier_free_idle();
  }
  if (scenario == "barrier-bitmap-video") {
    return test_barrier_bitmap_video();
  }
  if (first != nullptr) {
    if (scenario == "make-model") {
      return make_model(first, false);
    }
    if (scenario == "make-video-vocabulary-model") {
      return make_model(first, false, true, false, false,
                        {{224, "V"}, {225, "i"}, {226, "d"},
                         {227, "e"}, {228, "o"}, {229, ":"}});
    }
    if (scenario == "make-vocabulary-model") {
      return make_model(first, false, true);
    }
    if (scenario == "make-diffusion-model") {
      return write_diffusion_model(first, "llada") ? 0 : 1;
    }
    if (scenario == "model-diffusion-session" ||
        scenario == "model-diffusion-session-untracked") {
      return test_model_diffusion_session(first,
                                          scenario == "model-diffusion-session");
    }
    if (scenario == "model-diffusion-step-wait") {
      return test_model_diffusion_step_wait(first);
    }
    if (scenario == "model-asr-mrope-refusal") {
      return test_model_asr_mrope_refusal(first);
    }
    if (scenario == "model-asr-context-size") {
      return test_model_asr_context_size(first);
    }
    if (scenario == "model-asr-step-sync") {
      return test_model_asr_step_sync(first);
    }
    if (scenario == "model-asr-step-exception-teardown") {
      return test_model_asr_step_exception_teardown(first);
    }
    if (scenario == "make-short-vocabulary-model") {
      return make_model(first, false, true, false, false, {}, 255);
    }
#if LLAMADART_MTMD_HAS_LFM3A_GEN && LLAMADART_MTMD_HAS_CHATTERBOX && LLAMADART_MTMD_HAS_GEN_VOICES
    if (scenario == "make-tts-template-model") {
      return make_model(first, false, true, false, false, {}, 256, true);
    }
    if (scenario == "model-tts-context-info" && second != nullptr) {
      return test_model_tts_context_info(first, second);
    }
#endif
    if (scenario == "make-grammar-top-k-model") {
      return make_model(first, false, true, false, false,
                        grammar_top_k_pieces, 512);
    }
    if (scenario == "make-shared-mtp-target") {
      return make_model(first, false, true, false, true);
    }
    if (scenario == "make-shared-mtp-head") {
      return make_model(first, false, true, true, true);
    }
    if (scenario == "make-mtp-model") {
      return make_model(first, false, true, true);
    }
    if (scenario == "make-speculative-draft" && second != nullptr) {
      return make_speculative_draft_model(first, second);
    }
#if defined(__APPLE__)
    if (scenario == "reasoning-budget-exit-wait") {
      return test_reasoning_budget_exit_wait(first, false);
    }
#if LLAMADART_HAS_REASONING_BUDGET_MULTI
    if (scenario == "reasoning-budget-multi-exit-wait") {
      return test_reasoning_budget_exit_wait(first, true);
    }
#endif
#endif
#if LLAMADART_HAS_REASONING_BUDGET_MULTI
    if (scenario == "reasoning-budget" || scenario == "reasoning-budget-qwen35") {
      return test_reasoning_budget(first, scenario == "reasoning-budget-qwen35");
    }
#endif
    if (scenario == "barrier-grammar") {
      return test_barrier_grammar(first);
    }
    if (scenario == "barrier-dry-wait") {
      return test_dry_teardown_waits(first, 0);
    }
    if (scenario == "barrier-dry-wait-late") {
      return test_dry_teardown_waits(first, 600);
    }
    if (scenario == "make-eog-model") {
      return make_model(first, false, true, false, false, kEogPieces);
    }
    if (scenario == "model-eog-tokens") {
      return test_model_eog_tokens(first);
    }
    if (scenario == "model-eog-teardown-wait") {
      return test_model_eog_teardown_wait(first);
    }
    if (scenario == "model-eog-barrier") {
      return test_model_eog_barrier(first);
    }
    if (scenario == "model-speculative-draft-bias") {
      return test_model_speculative_draft_bias(first);
    }
    if (scenario == "model-barrier") {
      return test_model_barrier(first);
    }
    if (scenario == "model-sample-accept") {
      return test_model_sample_accept(first);
    }
    if (scenario == "model-nonfinite-selection") {
      return test_model_nonfinite_selection(first);
    }
    if (scenario == "make-encoder-model") {
      return make_model(first, true);
    }
    if (scenario == "model-asr-embedding-parity") {
      return test_model_audio_embedding_rows(first, false);
    }
    if (scenario == "model-decode-null-token-embeddings") {
      return test_model_audio_embedding_rows(first, true);
    }
    if (scenario == "model-process") {
      return test_model_process(first);
    }
    if (scenario == "model-process-barrier") {
      return test_model_process_barrier(first);
    }
    if (scenario == "model-process-wait") {
      return test_evaluation_wait(first, process_prompt, false);
    }
    if (scenario == "model-decode-wait") {
      return test_evaluation_wait(first, decode_prompt, false);
    }
    if (scenario == "model-encode-wait") {
      return test_evaluation_wait(first, encode_prompt, true);
    }
    if (scenario == "model-mtmd-wait") {
      return test_evaluation_wait(first, eval_text_chunk, false);
    }
    if (scenario == "model-idle") {
      return test_model_idle(first, true);
    }
    if (scenario == "model-idle-untracked") {
      return test_model_idle(first, false);
    }
    if (scenario == "model-dispose") {
      return test_model_dispose(first);
    }
    if (scenario == "model-sync") {
      return test_model_sync(first);
    }
    if (scenario == "model-speculative-process") {
      return test_model_speculative_process(argv[2]);
    }
    if (scenario == "model-wrappers") {
      return test_model_wrappers(first);
    }
    if (scenario == "model-session-load-log" ||
        scenario == "model-session-save-log") {
      return test_model_session_file_log(first,
                                         scenario == "model-session-save-log");
    }
    if (scenario == "model-order") {
      return test_model_order(first, second);
    }
    if (scenario == "model-session") {
      return test_model_session(first);
    }
    if (scenario == "model-embedding-toggle") {
      return test_model_embedding_toggle(first);
    }
    if (scenario == "model-speculative-moe-cache") {
      return test_model_draft_moe_cache(first, nullptr);
    }
    if (scenario == "model-mtp-moe-cache") {
      assert(second != nullptr);
      return test_model_draft_moe_cache(first, second);
    }
    if (scenario == "model-freed") {
      return test_model_freed(first, second);
    }
    if (scenario == "model-session-untracked") {
      return test_model_session_untracked(first);
    }
    if (scenario == "model-decode") {
      return test_model_decode(first);
    }
    if (scenario == "model-exit-idle") {
      return test_model_exit_idle(first);
    }
    if (scenario == "model-exit-join-idle") {
      return test_model_exit_join_idle(first);
    }
    if (scenario == "model-exit-join-generating") {
      return test_model_exit_join_generating(first);
    }
    if (scenario == "model-unguarded-decode") {
      return test_model_unguarded_decode(first);
    }
    if (scenario == "model-late-load") {
      return test_model_late_load(first);
    }
    if (scenario == "model-load") {
      return test_model_load(first);
    }
    if (scenario == "model-load-wait") {
      return test_model_load_wait(first);
    }
    if (scenario == "model-fit-wait") {
      return test_model_fit_wait(first);
    }
    if (scenario == "model-free-in-flight") {
      return test_model_free_in_flight(first);
    }
    if (scenario == "model-tts-get-output-info-wait") {
      return test_model_tts_read_guard_wait(first, 1);
    }
    if (scenario == "model-tts-read-pcm-wait") {
      return test_model_tts_read_guard_wait(first, 2);
    }
    if (second != nullptr) {
      if (scenario == "model-mtmd") {
        return test_model_mtmd(first, second);
      }
      if (scenario == "model-mtp") {
        return test_model_mtp(first, second);
      }
      if (scenario == "model-tts") {
        return test_model_tts(first, second);
      }
      if (scenario == "model-tts-kokoro") {
        return test_model_tts(first, second, 1u << LLAMA_DART_TTS_MODEL_TYPE_KOKORO);
      }
      if (scenario == "model-tts-voxcpm2") {
        return test_model_tts(first, second, 1u << LLAMA_DART_TTS_MODEL_TYPE_VOXCPM2);
      }
      if (scenario == "model-asr-stream") {
        return test_model_asr_stream(first, second);
      }
      if (scenario == "model-asr-stream-untracked") {
        return test_model_asr_stream_untracked(first, second);
      }
      if (scenario == "model-asr-stream-capacity-and-reset") {
        return test_model_asr_stream_capacity_and_reset(first, second);
      }
      if (scenario == "model-asr-stream-owner-close") {
        return test_model_asr_stream_owner_close(first, second);
      }
      if (scenario == "model-asr-stream-refused") {
        return test_model_asr_stream_refused(first, second);
      }
    }
  }
  fprintf(stderr, "usage: %s <scenario> [model.gguf [second.gguf]]\n", argv[0]);
  return 2;
}
