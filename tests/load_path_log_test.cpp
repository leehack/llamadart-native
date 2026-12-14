#include "ggml-backend.h"
#include "gguf.h"
#include "gguf_file_test_support.h"
#include "llama_dart_wrapper.h"
#include "mtmd.h"

#include <cassert>
#include <string>
#include <string_view>
#include <vector>

#ifdef NDEBUG
#error "Wrapper contract tests require active assertions"
#endif

namespace ft = gguf_file_test;

int main(int argc, char **argv) {
  assert(argc == 2);
  const std::string_view scenario(argv[1]);
#ifdef LLAMADART_TEST_CPU_BACKEND
  assert(ggml_backend_load(LLAMADART_TEST_CPU_BACKEND));
#else
  ggml_backend_load_all();
#endif
  llama_backend_init();
  auto model_params = llama_model_default_params();
  model_params.n_gpu_layers = 0;
  auto mtmd_params = mtmd_context_params_default();
  mtmd_params.use_gpu = false;

  constexpr const char *private_dir = "private load path";
  const ft::temp_directory dir("llamadart-load-path-log");
#ifdef _WIN32
  const auto windows_path = (dir.path / private_dir / "missing.gguf").u8string();
#else
  // Exercise Windows separators even where backslashes are literal.
  const auto windows_path = std::string("Z:\\") + private_dir + "\\missing.gguf";
#endif
  const auto model_path = dir.path / private_dir / "model-00001-of-00002.gguf";
  if (scenario == "split") {
    assert(ft::fs::create_directory(model_path.parent_path()));
    auto *gguf = gguf_init_empty();
    gguf_set_val_u16(gguf, "split.count", 2);
    gguf_set_val_u16(gguf, "split.no", 0);
    assert(gguf_write_to_file(gguf, model_path.u8string().c_str(), true));
    gguf_free(gguf);
  }

  const auto capture = [&](int level, auto load) {
    llama_dart_set_log_level(level);
    auto log = ft::capture_stderr(dir.path / "stderr.log", load);
    ft::check_private(log, private_dir, argv[1]);
    return log;
  };
  const auto load_lora = [&] {
    assert(llama_dart_adapter_lora_init(nullptr, windows_path.c_str()) ==
           nullptr);
  };

  if (scenario == "model" || scenario == "split") {
    const auto log = capture(1, [&] {
      assert(llama_dart_model_load_from_file(model_path.u8string().c_str(),
                                            model_params) == nullptr);
    });
    const char *file = scenario == "model" ? "model-00001-of-00002.gguf"
                                           : "model-00002-of-00002.gguf";
    assert(log.find(std::string("failed to open GGUF file '") + file + "' (") !=
           std::string::npos);
    assert(log.find("failed to load model") != std::string::npos);
  } else if (scenario == "fit") {
    auto context_params = llama_context_default_params();
    std::vector<float> split(llama_max_devices());
    std::vector<llama_model_tensor_buft_override> overrides(
        llama_max_tensor_buft_overrides());
    std::vector<size_t> margins(llama_max_devices());
    const auto log = capture(4, [&] {
      assert(llama_dart_fit_params(
                 model_path.u8string().c_str(), &model_params, &context_params,
                 split.data(), overrides.data(), margins.data(), 0, nullptr) ==
             LLAMA_DART_FIT_STATUS_ERROR);
    });
    assert(log.find("failed to open GGUF file 'model-00001-of-00002.gguf' (") !=
           std::string::npos);
  } else if (scenario == "lora") {
    const auto log = capture(1, load_lora);
    assert(log.find("loading lora adapter from 'missing.gguf' ...") !=
           std::string::npos);
    assert(log.find("failed to open 'missing.gguf': ") != std::string::npos);
  } else if (scenario == "mmproj") {
    const auto log = capture(4, [&] {
      assert(llama_dart_mtmd_init_from_file(windows_path.c_str(), nullptr,
                                            &mtmd_params) == nullptr);
    });
    assert(log.find("failed to load mmproj model from missing.gguf.") !=
           std::string::npos);
    assert(log.find("Does this file exist?") != std::string::npos);
  } else if (scenario == "bitmap") {
    const auto log = capture(4, [&] {
      assert(llama_dart_mtmd_bitmap_init_from_file(nullptr,
                                                  windows_path.c_str()) ==
             nullptr);
    });
    assert(log.find("Unable to open file missing.gguf: ") != std::string::npos);
  } else {
    assert(scenario == "levels");
    assert(capture(0, [&] {
             assert(llama_dart_mtmd_init_from_file(windows_path.c_str(), nullptr,
                                                   &mtmd_params) == nullptr);
             assert(llama_dart_mtmd_bitmap_init_from_file(
                        nullptr, windows_path.c_str()) == nullptr);
           }).empty());
    assert(capture(0, load_lora).empty());
    const auto log = capture(4, load_lora);
    assert(log.find("loading lora adapter") == std::string::npos);
    assert(log.find("failed to open 'missing.gguf': ") != std::string::npos);
  }
  llama_backend_free();
}
