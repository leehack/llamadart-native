#include "llama_dart_exit_test_hooks.h"
#include "llama_dart_wrapper.h"

#include "ggml-backend-impl.h"

#ifdef NDEBUG
#error "Wrapper contract tests require active assertions"
#endif

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

static_assert(sizeof(llama_dart_gpu_device_info) == 344);
static_assert(offsetof(llama_dart_gpu_device_info, type) == 4);
static_assert(offsetof(llama_dart_gpu_device_info, free_bytes) == 8);
static_assert(offsetof(llama_dart_gpu_device_info, total_bytes) == 16);
static_assert(offsetof(llama_dart_gpu_device_info, name) == 24);
static_assert(offsetof(llama_dart_gpu_device_info, description) == 88);

ggml_backend_reg empty_backend(const char *name) {
  ggml_backend_reg reg{};
  reg.api_version = GGML_BACKEND_API_VERSION;
  reg.context = const_cast<char *>(name);
  reg.iface.get_name = [](ggml_backend_reg_t r) {
    return static_cast<const char *>(r->context);
  };
  reg.iface.get_device_count = [](ggml_backend_reg_t) -> size_t { return 0; };
  return reg;
}

struct device_data {
  enum ggml_backend_dev_type type;
  const char *name;
  const char *description;
};

ggml_backend_device fake_device(device_data &data) {
  ggml_backend_device dev{};
  dev.context = &data;
  dev.iface.get_type = [](ggml_backend_dev_t d) {
    return static_cast<device_data *>(d->context)->type;
  };
  dev.iface.get_name = [](ggml_backend_dev_t d) {
    return static_cast<device_data *>(d->context)->name;
  };
  dev.iface.get_description = [](ggml_backend_dev_t d) {
    return static_cast<device_data *>(d->context)->description;
  };
  dev.iface.get_memory = [](ggml_backend_dev_t, size_t *free, size_t *total) {
    *free = 3;
    *total = 4;
  };
  dev.iface.init_backend = [](ggml_backend_dev_t,
                              const char *) -> ggml_backend_t { std::abort(); };
  return dev;
}

void check_refused() {
  llama_dart_gpu_device_info info{};
  info.struct_size = sizeof(info);
  info.total_bytes = 9;
  assert(llama_dart_gpu_device_count() == LLAMA_DART_GPU_EXITING);
  assert(llama_dart_gpu_device_get_info(0, &info) == LLAMA_DART_GPU_EXITING);
  assert(info.total_bytes == 9);
}

void test_registry() {
  if (auto metal = ggml_backend_reg_by_name("MTL"))
    ggml_backend_unload(metal);
  auto rpc = empty_backend("RPC");
  auto zdnn = empty_backend("zDNN");
  ggml_backend_register(&rpc);
  ggml_backend_register(&zdnn);
  llama_dart_gpu_device_info info{};
  info.struct_size = sizeof(info);
  info.total_bytes = 9;
  assert(llama_dart_gpu_device_count() == LLAMA_DART_GPU_NO_BACKEND);
  assert(llama_dart_gpu_device_get_info(0, &info) == LLAMA_DART_GPU_NO_BACKEND);

  auto vulkan = empty_backend("Vulkan");
  ggml_backend_register(&vulkan);
  assert(llama_dart_gpu_device_count() == LLAMA_DART_GPU_NO_DEVICE);
  assert(llama_dart_gpu_device_get_info(0, &info) == LLAMA_DART_GPU_NO_DEVICE);
  assert(info.total_bytes == 9);
#if defined(__linux__)
  assert(llama_dart_test_exit_registrations() == 0);
#endif

  std::string long_name = std::string(62, 'n') + "\xe2\x82\xac";
  const std::string long_description = std::string(253, 'd') + "\xc3\xa9" + "z";
  device_data cpu{GGML_BACKEND_DEVICE_TYPE_CPU, "CPU", "CPU"};
  device_data integrated{GGML_BACKEND_DEVICE_TYPE_IGPU, long_name.c_str(),
                         long_description.c_str()};
  device_data accelerator{GGML_BACKEND_DEVICE_TYPE_ACCEL, "Accel", "Accel"};
  device_data discrete{GGML_BACKEND_DEVICE_TYPE_GPU, "GPU1", ""};
  auto cpu_dev = fake_device(cpu);
  auto integrated_dev = fake_device(integrated);
  auto accel_dev = fake_device(accelerator);
  auto discrete_dev = fake_device(discrete);
  for (auto *dev : {&cpu_dev, &integrated_dev, &accel_dev, &discrete_dev})
    ggml_backend_device_register(dev);

  assert(llama_dart_gpu_device_count() == 2);
  struct {
    llama_dart_gpu_device_info info;
    uint64_t sentinel;
  } extended{};
  extended.info.struct_size = sizeof(extended);
  extended.sentinel = 123;
  assert(llama_dart_gpu_device_get_info(0, &extended.info) ==
         LLAMA_DART_GPU_OK);
  assert(extended.info.struct_size == sizeof(extended) &&
         extended.sentinel == 123);
  assert(extended.info.type == LLAMA_DART_GPU_DEVICE_INTEGRATED);
  assert(extended.info.total_bytes == 4 && extended.info.free_bytes == 3);
  long_name[0] = 'x';
  assert(std::string(extended.info.name) == std::string(62, 'n'));
  assert(std::string(extended.info.description) ==
         long_description.substr(0, 255));
  discrete.description = nullptr;
  assert(llama_dart_gpu_device_get_info(1, &info) == LLAMA_DART_GPU_OK);
  assert(info.type == LLAMA_DART_GPU_DEVICE_DISCRETE);
  assert(std::strcmp(info.name, "GPU1") == 0 && info.description[0] == '\0');

  assert(llama_dart_gpu_device_get_info(-1, &info) ==
         LLAMA_DART_GPU_INVALID_ARGUMENT);
  assert(llama_dart_gpu_device_get_info(2, &info) ==
         LLAMA_DART_GPU_INVALID_ARGUMENT);
  assert(llama_dart_gpu_device_get_info(0, nullptr) ==
         LLAMA_DART_GPU_INVALID_ARGUMENT);
  info.struct_size = sizeof(info) - 1;
  assert(llama_dart_gpu_device_get_info(0, &info) ==
         LLAMA_DART_GPU_INVALID_ARGUMENT);
  assert(std::strcmp(info.name, "GPU1") == 0 && info.total_bytes == 4);
  info.struct_size = sizeof(info);

  info.name[0] = 'X';
  info.total_bytes = 9;
  discrete_dev.iface.get_description = [](ggml_backend_dev_t) -> const char * {
    throw std::runtime_error("device description failed");
  };
  assert(llama_dart_gpu_device_get_info(1, &info) == LLAMA_DART_GPU_EXCEPTION);
  const char *error = llama_dart_last_error();
  assert(error != nullptr &&
         std::strcmp(error, "device description failed") == 0);
  assert(std::strcmp(info.name, "XPU1") == 0 && info.total_bytes == 9);
  llama_dart_exit_teardown();
  std::thread(check_refused).join();
}

std::atomic<bool> query_blocked{false};
std::atomic<bool> query_advanced{false};
llama_dart_gpu_device_info exit_info{sizeof(exit_info)};

void wait_for(bool (*condition)()) {
  using namespace std::chrono;
  const auto deadline = steady_clock::now() + seconds(20);
  while (!condition()) {
    assert(steady_clock::now() < deadline);
    std::this_thread::sleep_for(milliseconds(1));
  }
}

void start_query_and_exit() {
  std::thread([] {
    assert(llama_dart_gpu_device_get_info(0, &exit_info) == LLAMA_DART_GPU_OK);
  }).detach();
  wait_for([] { return query_blocked.load(); });
  std::exit(EXIT_SUCCESS);
}

#if defined(__APPLE__)
void check_metal(const llama_dart_gpu_device_info &info) {
  assert(std::strncmp(info.name, "MTL", 3) == 0);
  assert(info.description[0] != '\0' && info.total_bytes > 0);
  assert(info.type == LLAMA_DART_GPU_DEVICE_DISCRETE ||
         info.type == LLAMA_DART_GPU_DEVICE_INTEGRATED);
}

void test_metal() {
  assert(llama_dart_gpu_device_count() > 0);
  llama_dart_gpu_device_info info{};
  info.struct_size = sizeof(info);
  assert(llama_dart_gpu_device_get_info(0, &info) == LLAMA_DART_GPU_OK);
  check_metal(info);
}

void test_exit_metal() {
  assert(std::atexit([] {
           assert(query_advanced.load());
           assert(llama_dart_test_exit_in_flight_calls() == 0);
           check_metal(exit_info);
           check_refused();
         }) == 0);
  // Observe lazy Metal initialization during the first wrapper call, while
  // the registry is still being constructed on the worker.
  ggml_log_set(
      [](enum ggml_log_level, const char *text, void *) {
        if (std::strstr(text, "ggml_metal_device_init: GPU name:") == nullptr ||
            query_blocked.exchange(true))
          return;
        wait_for(llama_dart_test_exit_teardown_started);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        query_advanced = true;
      },
      nullptr);
  start_query_and_exit();
}
#endif

#if defined(__linux__)
void test_exit_linux() {
  assert(std::atexit([] {
           assert(query_advanced.load());
           assert(llama_dart_test_exit_in_flight_calls() == 0);
           assert(std::strcmp(exit_info.name, "Vulkan0") == 0);
           assert(exit_info.free_bytes == 5 && exit_info.total_bytes == 8);
         }) == 0);
  static device_data data{GGML_BACKEND_DEVICE_TYPE_GPU, "Vulkan0",
                          "Stand-in GPU"};
  static auto dev = fake_device(data);
  dev.iface.get_memory = [](ggml_backend_dev_t, size_t *free, size_t *total) {
    query_blocked = true;
    wait_for(llama_dart_test_linux_exit_requested);
    std::thread(check_refused).join();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    *free = 5;
    *total = 8;
    query_advanced = true;
  };
  ggml_backend_device_register(&dev);
  start_query_and_exit();
}
#endif

} // namespace

int main(int argc, char **argv) {
  assert(argc == 2);
  const std::string scenario = argv[1];
  if (scenario == "registry")
    test_registry();
#if defined(__APPLE__)
  else if (scenario == "metal")
    test_metal();
  else if (scenario == "exit-metal")
    test_exit_metal();
#elif defined(__linux__)
  else if (scenario == "exit-linux")
    test_exit_linux();
#endif
  else
    return 2;
  return 0;
}
