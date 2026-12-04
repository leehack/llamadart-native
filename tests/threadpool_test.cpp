#ifdef NDEBUG
#error "Wrapper contract tests require active assertions in every configuration"
#endif

#include "llama_dart_wrapper.h"
#include "llama_dart_threadpool_test_hooks.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace {

// Other platforms start threads of their own for libraries now and then, so
// only Linux can say that the thread list holds nothing but the pool workers.
#if defined(__linux__)
#define ASSERT_EXACT_THREADS(condition) assert(condition)
#else
#define ASSERT_EXACT_THREADS(condition) ((void)0)
#endif

using thread_set = std::set<uint64_t>;

thread_set live_threads() {
  thread_set threads;
#if defined(__linux__)
  DIR *directory = opendir("/proc/self/task");
  assert(directory != nullptr);
  while (const dirent *entry = readdir(directory)) {
    if (entry->d_name[0] != '.') {
      threads.insert(std::strtoull(entry->d_name, nullptr, 10));
    }
  }
  closedir(directory);
#elif defined(__APPLE__)
  thread_act_array_t list = nullptr;
  mach_msg_type_number_t count = 0;
  assert(task_threads(mach_task_self(), &list, &count) == KERN_SUCCESS);
  for (mach_msg_type_number_t i = 0; i < count; ++i) {
    threads.insert(static_cast<uint64_t>(list[i]));
    mach_port_deallocate(mach_task_self(), list[i]);
  }
  vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(list),
                count * sizeof(thread_t));
#endif
  return threads;
}

// A worker that has been joined may stay listed for a moment.
bool settles_to(const thread_set &expected) {
  for (int i = 0; i < 500; ++i) {
    if (live_threads() == expected) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

// Every thread that exists while a decode runs, apart from the sampler itself.
// A persistent pool adds none during a decode; a pool that ggml starts for
// every graph compute adds its workers each time.
class thread_sampler {
 public:
  thread_sampler() {
    const thread_set known = live_threads();
    worker_ = std::thread([this] { run(); });
    while (!started_.load()) std::this_thread::yield();
    self_ = without(live_threads(), known);
  }
  ~thread_sampler() { stop(); }

  thread_set stop() {
    if (worker_.joinable()) {
      stop_.store(true);
      worker_.join();
      // The joined sampler stays listed for a moment, and would show up as a
      // thread of the code under test in whatever is sampled next.
      for (int i = 0; i < 500; ++i) {
        if (without(self_, without(self_, live_threads())).empty()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    }
    return without(seen_, self_);
  }

 private:
  static thread_set without(thread_set set, const thread_set &other) {
    for (uint64_t id : other) set.erase(id);
    return set;
  }

  void run() {
    started_.store(true);
    while (!stop_.load()) {
      for (uint64_t id : live_threads()) seen_.insert(id);
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }

  std::atomic<bool> started_{false};
  std::atomic<bool> stop_{false};
  thread_set seen_;
  thread_set self_;
  std::thread worker_;
};

std::mutex g_events_mutex;
std::vector<int32_t> g_events;

void record_event(int32_t event) {
  std::lock_guard<std::mutex> lock(g_events_mutex);
  g_events.push_back(event);
}

std::vector<int32_t> take_events() {
  std::lock_guard<std::mutex> lock(g_events_mutex);
  std::vector<int32_t> events;
  events.swap(g_events);
  return events;
}

bool cpu_backend_uses_openmp() {
  const auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
  assert(cpu != nullptr);
  const auto reg = ggml_backend_dev_backend_reg(cpu);
  const auto get_features = reinterpret_cast<ggml_backend_get_features_t>(
      ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features"));
  assert(get_features != nullptr);
  for (auto feature = get_features(reg); feature->name != nullptr; ++feature) {
    if (std::strcmp(feature->name, "OPENMP") == 0) {
      return std::strcmp(feature->value, "1") == 0;
    }
  }
  return false;
}

void init_backends() {
#if defined(LLAMADART_TEST_CPU_BACKEND)
  assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#endif
  llama_backend_init();
  assert(cpu_backend_uses_openmp() == (LLAMADART_TEST_OPENMP != 0));
  llama_dart_test_set_threadpool_observer(record_event);
}

llama_model_params cpu_model_params() {
  static ggml_backend_dev_t no_devices[] = {nullptr};
  llama_model_params params = llama_model_default_params();
  params.n_gpu_layers = 0;
  params.devices = no_devices;
  params.load_mode = LLAMA_LOAD_MODE_MMAP;
  return params;
}

llama_context_params context_params(int32_t n_threads,
                                    int32_t n_threads_batch) {
  llama_context_params params = llama_context_default_params();
  params.n_ctx = 256;
  params.n_threads = n_threads;
  params.n_threads_batch = n_threads_batch;
  return params;
}

struct fixture {
  llama_model *model = nullptr;
  llama_context *context = nullptr;
  std::vector<llama_token> tokens;
};

fixture load(const char *path, int32_t n_threads, int32_t n_threads_batch,
             llama_model_params params = cpu_model_params()) {
  fixture loaded;
  loaded.model = llama_dart_model_load_from_file(path, params);
  assert(loaded.model != nullptr);
  loaded.context = llama_dart_init_from_model(
      loaded.model, context_params(n_threads, n_threads_batch));
  assert(loaded.context != nullptr);
  // Token ids that every vocabulary has, so no tokenizer is needed.
  for (llama_token token = 1; token <= 32; ++token) {
    loaded.tokens.push_back(token);
  }
  return loaded;
}

void decode(fixture &loaded, llama_context *context = nullptr) {
  context = context != nullptr ? context : loaded.context;
  assert(llama_dart_memory_clear(llama_get_memory(context), true));
  assert(llama_dart_decode(
             context, llama_batch_get_one(
                          loaded.tokens.data(),
                          static_cast<int32_t>(loaded.tokens.size()))) == 0);
}

// Decodes enough times that a pool started for each graph compute is seen.
thread_set decode_sampled(fixture &loaded, int32_t decodes,
                          llama_context *context = nullptr) {
  thread_sampler sampler;
  for (int32_t i = 0; i < decodes; ++i) decode(loaded, context);
  return sampler.stop();
}

thread_set without(thread_set set, const thread_set &other) {
  for (uint64_t id : other) set.erase(id);
  return set;
}

// None of the pool workers is left. The model's own threads, such as the ones
// the platform starts for its libraries, are not compared.
bool workers_gone(const thread_set &workers) {
  for (int i = 0; i < 500; ++i) {
    if (without(workers, without(workers, live_threads())).empty()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

// Decodes the target and the draft context that follows it, so that a draft
// context left without pools is seen too.
thread_set decode_drafted(fixture &loaded, llama_dart_speculative *speculative,
                          int32_t decodes) {
  llama_context *draft = llama_dart_speculative_get_draft_context(speculative);
  const int32_t count = static_cast<int32_t>(loaded.tokens.size());
  thread_sampler sampler;
  for (int32_t i = 0; i < decodes; ++i) {
    assert(llama_dart_memory_clear(llama_get_memory(loaded.context), true));
    assert(llama_dart_memory_clear(llama_get_memory(draft), true));
    llama_batch batch = llama_batch_init(count, 0, 1);
    batch.n_tokens = count;
    for (int32_t j = 0; j < count; ++j) {
      batch.token[j] = loaded.tokens[j];
      batch.pos[j] = j;
      batch.n_seq_id[j] = 1;
      batch.seq_id[j][0] = 0;
      batch.logits[j] = true;
    }
    assert(llama_dart_decode(loaded.context, batch) == 0);
    assert(llama_dart_speculative_process_batch(speculative, batch));
    llama_batch_free(batch);
  }
  return sampler.stop();
}

constexpr int32_t kDecodes = 60;

bool settles_to_at_most(size_t count) {
  for (int i = 0; i < 500; ++i) {
    if (live_threads().size() <= count) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

void check_openmp_decodes(fixture &loaded, size_t limit) {
  decode(loaded);
  ASSERT_EXACT_THREADS(settles_to_at_most(limit));
  const size_t warmed = live_threads().size();
  for (int32_t i = 0; i < kDecodes; ++i) decode(loaded);
  ASSERT_EXACT_THREADS(settles_to_at_most(warmed));
}

// The threads of ctx are exactly the pool workers, they stay the same through
// decodes, and llama_dart_exit_free removes them after the context.
int test_attach(const char *path, int32_t n_threads, int32_t n_threads_batch,
                size_t workers) {
  fixture loaded = load(path, n_threads, n_threads_batch);
  const thread_set loaded_threads = live_threads();
  // The decode thread of ggml's Metal and BLAS paths is not a pool worker, so
  // the baseline is taken once the model and context exist.
  assert(llama_dart_threadpool_api_version() == 1);
  take_events();

  assert(llama_dart_context_attach_threadpool(loaded.context, 50) == 1);
  const thread_set attached = live_threads();
  if (LLAMADART_TEST_OPENMP) {
    ASSERT_EXACT_THREADS(attached.size() == loaded_threads.size());
    check_openmp_decodes(
        loaded, attached.size() + std::max(n_threads, n_threads_batch) - 1);
    const size_t before_reattach = live_threads().size();
    assert(llama_dart_context_attach_threadpool(loaded.context, 50) == 1);
    ASSERT_EXACT_THREADS(live_threads().size() == before_reattach);
  } else {
    ASSERT_EXACT_THREADS(attached.size() == loaded_threads.size() + workers);

    const thread_set seen = decode_sampled(loaded, kDecodes);
    ASSERT_EXACT_THREADS(without(seen, attached).empty());
    ASSERT_EXACT_THREADS(settles_to(attached));

    assert(llama_dart_context_attach_threadpool(loaded.context, 50) == 1);
    ASSERT_EXACT_THREADS(settles_to(attached));
  }

  llama_dart_exit_free(loaded.context);
  assert(take_events() == (std::vector<int32_t>{1, 2}));
  if (!LLAMADART_TEST_OPENMP) {
    assert(workers_gone(without(attached, loaded_threads)));
  }
  llama_dart_exit_free(loaded.model);
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
}

// A context without pools starts and joins one per graph compute: nothing
// stays behind, and the decode runs the same.
int test_baseline_disposable(const char *path) {
  fixture loaded = load(path, 4, 4);
  const thread_set before = live_threads();
  if (LLAMADART_TEST_OPENMP) {
    check_openmp_decodes(loaded, before.size() + 3);
  } else {
    const thread_set seen = decode_sampled(loaded, kDecodes);
    assert(!without(seen, before).empty());
    assert(workers_gone(without(seen, before)));
  }
  llama_dart_exit_free(loaded.context);
  llama_dart_exit_free(loaded.model);
  return 0;
}

int test_contract(const char *path) {
  fixture loaded = load(path, 4, 4);
  const thread_set before = live_threads();

  llama_dart_clear_last_error();
  assert(llama_dart_context_attach_threadpool(nullptr, 50) == -1);
  assert(llama_dart_last_error() != nullptr);
  assert(llama_dart_context_attach_threadpool(loaded.context, 101) == -1);
  assert(llama_dart_last_error() != nullptr);
  ASSERT_EXACT_THREADS(live_threads() == before);

  llama_context *untracked =
      llama_init_from_model(loaded.model, context_params(4, 4));
  assert(untracked != nullptr);
  const thread_set with_untracked = live_threads();
  assert(llama_dart_context_attach_threadpool(untracked, 50) == -1);
  assert(llama_dart_last_error() != nullptr);
  ASSERT_EXACT_THREADS(live_threads() == with_untracked);
  llama_free(untracked);

  assert(llama_dart_context_attach_threadpool(loaded.context, 0) == 1);
  if (LLAMADART_TEST_OPENMP) {
    ASSERT_EXACT_THREADS(live_threads().size() == before.size());
  } else {
    ASSERT_EXACT_THREADS(live_threads().size() == before.size() + 3);
  }
  const thread_set attached = live_threads();
  assert(llama_dart_context_attach_threadpool(loaded.context, 100) == 1);
  if (LLAMADART_TEST_OPENMP) {
    ASSERT_EXACT_THREADS(live_threads().size() == attached.size());
  } else {
    ASSERT_EXACT_THREADS(settles_to(attached));
  }

  take_events();
  llama_dart_exit_free(loaded.context);
  assert(llama_dart_context_attach_threadpool(loaded.context, 50) == -1);
  if (!LLAMADART_TEST_OPENMP) {
    assert(workers_gone(without(attached, before)));
  }
  llama_dart_exit_free(loaded.model);
  return 0;
}

// A context that leaves the registry is freed by its caller: its pools are
// freed and detached then, and a context created after it gets pools of its
// own.
int test_untrack(const char *path) {
  fixture loaded = load(path, 4, 4);
  void *owner = llama_dart_owner_create();
  assert(owner != nullptr && llama_dart_owner_activate(owner));
  const thread_set before = live_threads();

  llama_model *owned_model =
      llama_dart_owner_model_load_from_file(owner, path, cpu_model_params());
  assert(owned_model != nullptr);

  for (const bool owned : {false, true}) {
    llama_model *model = owned ? owned_model : loaded.model;
    llama_context *context =
        owned ? llama_dart_owner_init_from_model(owner, model,
                                                 context_params(4, 4))
              : loaded.context;
    assert(context != nullptr);
    const size_t before_attach = live_threads().size();
    assert(llama_dart_context_attach_threadpool(context, 50) == 1);
    const thread_set attached = live_threads();
    if (LLAMADART_TEST_OPENMP) {
      ASSERT_EXACT_THREADS(attached.size() == before_attach);
    } else {
      ASSERT_EXACT_THREADS(attached.size() == before.size() + 3);
    }

    take_events();
    assert(owned ? llama_dart_owner_untrack(owner, context)
                 : llama_dart_exit_untrack(context));
    assert(take_events() == (std::vector<int32_t>{2}));
    if (!LLAMADART_TEST_OPENMP) {
      assert(workers_gone(without(attached, before)));
    }
    assert(llama_dart_context_attach_threadpool(context, 50) == -1);

    // The decode without pools started workers of its own; a joined one may
    // stay listed, and would count as a pool worker below.
    decode(loaded, context);
    llama_free(context);
    const size_t post_decode = live_threads().size();
    if (LLAMADART_TEST_OPENMP) {
      ASSERT_EXACT_THREADS(settles_to_at_most(before.size() + 3));
    } else {
      ASSERT_EXACT_THREADS(settles_to(before));
    }

    llama_context *next =
        llama_dart_init_from_model(model, context_params(4, 4));
    assert(next != nullptr);
    assert(llama_dart_context_attach_threadpool(next, 50) == 1);
    const thread_set next_attached = live_threads();
    if (LLAMADART_TEST_OPENMP) {
      ASSERT_EXACT_THREADS(next_attached.size() == post_decode);
    } else {
      ASSERT_EXACT_THREADS(next_attached.size() == before.size() + 3);
    }
    take_events();
    llama_dart_exit_free(next);
    assert(take_events() == (std::vector<int32_t>{1, 2}));
    if (!LLAMADART_TEST_OPENMP) {
      assert(workers_gone(without(next_attached, before)));
    }
  }

  llama_dart_owner_release(owner);
  llama_dart_exit_free(loaded.model);
  return 0;
}

int test_owner(const char *path) {
  void *owner = llama_dart_owner_create();
  assert(owner != nullptr && llama_dart_owner_activate(owner));
  llama_model *model =
      llama_dart_owner_model_load_from_file(owner, path, cpu_model_params());
  assert(model != nullptr);
  llama_context *context =
      llama_dart_init_from_model(model, context_params(3, 3));
  assert(context != nullptr);
  const thread_set loaded_threads = live_threads();
  assert(llama_dart_context_attach_threadpool(context, 50) == 1);
  const thread_set attached = live_threads();
  if (LLAMADART_TEST_OPENMP) {
    ASSERT_EXACT_THREADS(attached.size() == loaded_threads.size());
  } else {
    ASSERT_EXACT_THREADS(attached.size() == loaded_threads.size() + 2);
  }
  take_events();
  llama_dart_owner_release(owner);
  assert(take_events() == (std::vector<int32_t>{1, 2}));
  if (!LLAMADART_TEST_OPENMP) {
    assert(workers_gone(without(attached, loaded_threads)));
  }
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
}

int test_teardown(const char *path) {
  fixture loaded = load(path, 4, 2);
  const thread_set loaded_threads = live_threads();
  assert(llama_dart_context_attach_threadpool(loaded.context, 50) == 1);
  const thread_set attached = live_threads();
  if (LLAMADART_TEST_OPENMP) {
    ASSERT_EXACT_THREADS(attached.size() == loaded_threads.size());
  } else {
    ASSERT_EXACT_THREADS(attached.size() == loaded_threads.size() + 3 + 1);
  }
  take_events();
  llama_dart_exit_teardown();
  assert(take_events() == (std::vector<int32_t>{1, 2}));
  if (!LLAMADART_TEST_OPENMP) {
    assert(workers_gone(without(attached, loaded_threads)));
  }
  assert(llama_dart_exit_tracked_count() == 0);
  return 0;
}

llama_model *load_draft_model(const char *mtp_path) {
  auto params = cpu_model_params();
  params.load_mtp = true;
  llama_model *model = llama_dart_model_load_from_file(mtp_path, params);
  assert(model != nullptr);
  return model;
}

llama_dart_speculative *init_draft(fixture &loaded, llama_model *draft_model,
                                   int32_t n_threads) {
  llama_dart_speculative_params params{};
  params.type_names = "draft-mtp";
  params.draft_token_max = 4;
  auto *speculative = llama_dart_speculative_init(
      loaded.model, draft_model, loaded.context,
      context_params(n_threads, n_threads), &params);
  assert(speculative != nullptr);
  assert(llama_dart_speculative_get_draft_context(speculative) != nullptr);
  return speculative;
}

// A draft context shares the target's pools only when both of its thread
// counts match; otherwise it gets its own, freed with it.
int test_speculative(const char *path, const char *mtp_path, bool equal) {
  fixture loaded = load(path, 4, 4);
  llama_model *draft_model = load_draft_model(mtp_path);
  const thread_set loaded_threads = live_threads();
  assert(llama_dart_context_attach_threadpool(loaded.context, 50) == 1);
  const thread_set attached = live_threads();
  if (LLAMADART_TEST_OPENMP) {
    ASSERT_EXACT_THREADS(attached.size() == loaded_threads.size());
  } else {
    ASSERT_EXACT_THREADS(attached.size() == loaded_threads.size() + 3);
  }

  take_events();
  auto *speculative = init_draft(loaded, draft_model, equal ? 4 : 2);
  const thread_set with_draft = live_threads();
  size_t openmp_limit = 0;
  if (LLAMADART_TEST_OPENMP) {
    openmp_limit = loaded_threads.size() + 3;
    ASSERT_EXACT_THREADS(settles_to_at_most(openmp_limit));
    check_openmp_decodes(loaded, openmp_limit);
    // Compare two batches that end on the same draft team size.
    decode_drafted(loaded, speculative, 1);
    ASSERT_EXACT_THREADS(settles_to_at_most(openmp_limit));
    const size_t warmed = live_threads().size();
    decode_drafted(loaded, speculative, kDecodes);
    ASSERT_EXACT_THREADS(settles_to_at_most(warmed));
  } else {
    if (equal) {
      ASSERT_EXACT_THREADS(with_draft == attached);
    } else {
      ASSERT_EXACT_THREADS(with_draft.size() == attached.size() + 1);
    }

    ASSERT_EXACT_THREADS(without(decode_sampled(loaded, kDecodes), with_draft).empty());
    ASSERT_EXACT_THREADS(
        without(decode_drafted(loaded, speculative, kDecodes), with_draft)
            .empty());
    ASSERT_EXACT_THREADS(settles_to(with_draft));
  }

  llama_dart_speculative_free(speculative);
  if (equal) {
    assert(take_events() == (std::vector<int32_t>{1}));
    if (!LLAMADART_TEST_OPENMP) {
      ASSERT_EXACT_THREADS(settles_to(attached));
    }
  } else {
    assert(take_events() == (std::vector<int32_t>{1, 2}));
    if (!LLAMADART_TEST_OPENMP) {
      assert(workers_gone(without(with_draft, attached)));
    }
  }

  // The target's own pools outlive the draft's.
  if (LLAMADART_TEST_OPENMP) {
    check_openmp_decodes(loaded, openmp_limit);
  } else {
    ASSERT_EXACT_THREADS(without(decode_sampled(loaded, 3), attached).empty());
    ASSERT_EXACT_THREADS(settles_to(attached));
  }
  llama_dart_exit_free(loaded.context);
  assert(take_events() == (std::vector<int32_t>{1, 2}));
  if (!LLAMADART_TEST_OPENMP) {
    assert(workers_gone(without(attached, loaded_threads)));
  }
  llama_dart_exit_free(draft_model);
  llama_dart_exit_free(loaded.model);
  return 0;
}

int test_device_list(const char *path) {
  const auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
  assert(cpu != nullptr);
  ggml_backend_dev_t cpu_devices[] = {cpu, nullptr};
  for (const bool listed_cpu : {false, true}) {
    auto params = cpu_model_params();
    params.split_mode = LLAMA_SPLIT_MODE_LAYER;
    if (listed_cpu) params.devices = cpu_devices;

    std::string log;
    ggml_log_callback previous_log;
    void *previous_data;
    llama_log_get(&previous_log, &previous_data);
    llama_log_set([](ggml_log_level, const char *line, void *data) {
      static_cast<std::string *>(data)->append(line);
    }, &log);
    fixture loaded = load(path, 4, 4, params);
    llama_log_set(previous_log, previous_data);
    assert(log.find("llama_model_loader: loaded meta data") != std::string::npos);
    assert((log.find("using device CPU") != std::string::npos) == listed_cpu);

    const thread_set loaded_threads = live_threads();
    assert(llama_dart_context_attach_threadpool(loaded.context, 50) == 1);
    const thread_set attached = live_threads();
    if (LLAMADART_TEST_OPENMP) {
      ASSERT_EXACT_THREADS(attached.size() == loaded_threads.size());
      check_openmp_decodes(loaded, attached.size() + 3);
    } else {
      ASSERT_EXACT_THREADS(attached.size() == loaded_threads.size() + 3);
      const auto extra = without(decode_sampled(loaded, kDecodes), attached);
      if (listed_cpu) {
        ASSERT_EXACT_THREADS(!extra.empty());
        ASSERT_EXACT_THREADS(workers_gone(extra));
      } else {
        ASSERT_EXACT_THREADS(extra.empty());
        ASSERT_EXACT_THREADS(settles_to(attached));
      }
    }

    take_events();
    llama_dart_exit_free(loaded.context);
    assert(take_events() == (std::vector<int32_t>{1, 2}));
    if (!LLAMADART_TEST_OPENMP) {
      assert(workers_gone(without(attached, loaded_threads)));
    }
    llama_dart_exit_free(loaded.model);
    assert(llama_dart_exit_tracked_count() == 0);
  }
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  assert(argc == 3 || argc == 4);
  init_backends();
  const std::string scenario = argv[1];
  const char *path = argv[2];
  const char *mtp_path = argc == 4 ? argv[3] : nullptr;
  if (scenario == "attach-equal") return test_attach(path, 4, 4, 3);
  if (scenario == "attach-unequal") return test_attach(path, 4, 2, 3 + 1);
  if (scenario == "disposable") return test_baseline_disposable(path);
  if (scenario == "device-list") return test_device_list(path);
  if (scenario == "contract") return test_contract(path);
  if (scenario == "owner") return test_owner(path);
  if (scenario == "teardown") return test_teardown(path);
  if (scenario == "untrack") return test_untrack(path);
  assert(mtp_path != nullptr || scenario.rfind("speculative", 0) != 0);
  if (scenario == "speculative-shared")
    return test_speculative(path, mtp_path, true);
  if (scenario == "speculative-own")
    return test_speculative(path, mtp_path, false);
  std::fprintf(stderr, "unknown scenario %s\n", scenario.c_str());
  return 2;
}
