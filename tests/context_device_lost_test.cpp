#ifdef NDEBUG
#error "Wrapper contract tests require active assertions in every configuration"
#endif

#include "ggml-backend-impl.h"
#include "llama_dart_wrapper.h"
#include "tiny_llama_fixture.h"

#include <array>
#include <atomic>
#include <bitset>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// An attached DFly2 draft needs a model of its own architecture, so the test
// sets the private links that its constructor would.
#define private public
#include "llama-context.h"
#undef private

// Frees a context whose device was lost, without a GPU: the CPU backend's wait
// throws what ggml-vulkan throws. It shows on every compiler, MSVC included,
// that the catch of patch 0017 around an extern "C" ggml call is compiled in.

namespace {

std::atomic<bool> lost{false};
ggml_backend_t (*init_cpu)(ggml_backend_dev_t, const char *);

void synchronize(ggml_backend_t) {
  if (lost) {
    throw std::runtime_error("vk::Queue::submit: ErrorDeviceLost");
  }
}

ggml_backend_t init_backend(ggml_backend_dev_t device, const char *params) {
  auto *backend = init_cpu(device, params);
  if (backend != nullptr) {
    backend->iface.synchronize = synchronize;
  }
  return backend;
}

} // namespace

int main(int argc, char **argv) {
  assert(argc == 2);
  assert(tiny_llama_fixture::make_model(argv[1], false, true) == 0);
  llama_dart_set_log_level(0);
#if defined(LLAMADART_TEST_CPU_BACKEND)
  assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND) != nullptr);
#endif
  auto *cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
  assert(cpu != nullptr);
  init_cpu = cpu->iface.init_backend;
  cpu->iface.init_backend = init_backend;

  auto model_params = llama_model_default_params();
  ggml_backend_dev_t devices[] = {nullptr};
  model_params.devices = devices;
  model_params.n_gpu_layers = 0;
  auto *model = llama_dart_model_load_from_file(argv[1], model_params);
  assert(model != nullptr);
  auto context_params = llama_context_default_params();
  context_params.n_ctx = 64;
  context_params.n_batch = 16;
  context_params.n_threads = context_params.n_threads_batch = 2;
  auto *context = llama_dart_init_from_model(model, context_params);
  assert(context != nullptr);

  auto *draft = llama_dart_init_from_model(model, context_params);
  assert(draft != nullptr);

  llama_token token = 7;
  assert(llama_dart_decode(context, llama_batch_get_one(&token, 1)) == 0);
  assert(!llama_dart_gpu_device_lost());

  draft->ctx_parent = context;
  draft->dfly_inputs = std::make_unique<llama_dfly_inputs>();
  context->n_dfly = 1;
  lost = true;
  assert(llama_dart_decode(context, llama_batch_get_one(&token, 1)) ==
         LLAMA_DART_STATUS_EXCEPTION);
  assert(std::strstr(llama_dart_last_error(), "ErrorDeviceLost") != nullptr);
  assert(llama_dart_gpu_device_lost());

  llama_dart_clear_last_error();
  llama_dart_exit_free(draft);
  assert(context->n_dfly == 0);
  llama_dart_exit_free(context);
  llama_dart_exit_free(model);
  assert(llama_dart_last_error() == nullptr);
  assert(llama_dart_exit_tracked_count() == 0);
  std::puts("freed after the loss");
  return 0;
}
