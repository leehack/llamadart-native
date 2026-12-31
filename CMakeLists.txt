cmake_minimum_required(VERSION 3.22)
project(llamadart_native)

find_package(Threads REQUIRED)

option(LLAMADART_BUILD_TESTS "Build libllamadart wrapper tests" OFF)
option(LLAMADART_BUILD_TTS_SMOKE "Build the local TTS smoke tools" OFF)
option(LLAMADART_BUILD_ASR_STREAM_SMOKE "Build the local live ASR smoke tool" OFF)
option(LLAMADART_BUILD_EMBEDDING_SMOKE "Build the local EmbeddingGemma-2 qualification tool" OFF)
option(LLAMADART_BUILD_KLEIDIAI_TESTS "Build standalone KleidiAI dispatch and compute qualification" OFF)

set(llamadart_video_default OFF)
if (CMAKE_SYSTEM_NAME MATCHES "^(Darwin|Linux|Windows)$")
    set(llamadart_video_default ON)
endif()
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    include(CheckCXXSymbolExists)
    check_cxx_symbol_exists(posix_spawn_file_actions_addclosefrom_np "spawn.h"
        LLAMADART_VIDEO_HAS_SPAWN_CLOSEFROM)
    if (NOT LLAMADART_VIDEO_HAS_SPAWN_CLOSEFROM)
        set(llamadart_video_default OFF)
    endif()
endif()
option(LLAMADART_VIDEO_SUBPROCESS "Enable desktop ffmpeg video sessions" ${llamadart_video_default})
if (NOT llamadart_video_default)
    set(LLAMADART_VIDEO_SUBPROCESS OFF)
endif()

# Keep all targets PIC-safe for shared linking.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Apple targets use a single consolidated dylib by default.
if (APPLE)
    set(LLAMADART_CONSOLIDATE ON CACHE BOOL "Consolidate llama.cpp + ggml into libllamadart on Apple")
else()
    set(LLAMADART_CONSOLIDATE OFF CACHE BOOL "Consolidate llama.cpp + ggml into libllamadart on Apple")
endif()

set(LLAMADART_CPU_REQUIRED_FEATURES "" CACHE STRING
    "Semicolon-separated GGML_USE_* defines for Android and Linux arm64 CPU backend scoring")
set(LLAMADART_MSVC_LLAMA_COMMON_IPO OFF CACHE BOOL
    "Enable MSVC IPO/LTCG for llama-common")
set(LLAMADART_MSVC_MTMD_IPO OFF CACHE BOOL
    "Enable MSVC IPO/LTCG for mtmd")

function(llamadart_disable_ipo)
    foreach(target_name ${ARGN})
        if (TARGET ${target_name})
            set_target_properties(${target_name} PROPERTIES
                INTERPROCEDURAL_OPTIMIZATION OFF
                INTERPROCEDURAL_OPTIMIZATION_RELEASE OFF
                INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO OFF
                INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL OFF
            )
        endif()
    endforeach()
endfunction()

function(llamadart_attach_arm_cpu_backend_score target_name)
    if (NOT TARGET ${target_name} OR NOT GGML_CPU_ARM_ARCH)
        return()
    endif()
    # Android scores every variant. The Linux baseline stays unscored: it is
    # the unsuffixed module ggml loads when no variant scores.
    if (NOT ANDROID AND NOT (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND LLAMADART_CPU_REQUIRED_FEATURES))
        return()
    endif()

    set(score_target ${target_name}-llamadart-feats)
    add_library(${score_target} OBJECT third_party/llama.cpp/ggml/src/ggml-cpu/arch/arm/cpu-feats.cpp)
    target_include_directories(${score_target} PRIVATE
        third_party/llama.cpp/ggml/src
        third_party/llama.cpp/ggml/include
    )
    target_compile_definitions(${score_target} PRIVATE
        GGML_BACKEND_DL
        GGML_BACKEND_BUILD
        GGML_BACKEND_SHARED
        ${LLAMADART_CPU_REQUIRED_FEATURES}
    )
    set_target_properties(${score_target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_options(${score_target} PRIVATE -fno-lto)
    target_sources(${target_name} PRIVATE $<TARGET_OBJECTS:${score_target}>)
endfunction()

if (APPLE AND LLAMADART_CONSOLIDATE)
    # Consolidated Apple strategy: static deps + one shared wrapper dylib.
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries" FORCE)
    set(GGML_BACKEND_DL OFF CACHE BOOL "Build ggml backends as dynamic libraries" FORCE)
else()
    # Non-Apple strategy: shared core + dynamic backend modules.
    set(BUILD_SHARED_LIBS ON CACHE BOOL "Build shared libraries" FORCE)
    set(GGML_BACKEND_DL ON CACHE BOOL "Build ggml backends as dynamic libraries" FORCE)
endif()

# Add llama.cpp as a subdirectory
set(LLAMA_BUILD_NUMBER 0 CACHE STRING "Llama build number" FORCE)
set(LLAMA_INSTALL_VERSION 0.0.0 CACHE STRING "Llama install version" FORCE)

# Common llama.cpp options
set(LLAMA_BUILD_COMMON ON CACHE BOOL "Build llama.cpp common library" FORCE)
# Let llama.cpp add mtmd from its own directory scope so its version variables
# resolve before CMake assigns the shared-library VERSION and SOVERSION.
set(LLAMA_BUILD_MTMD ON CACHE BOOL "Build llama.cpp mtmd library" FORCE)
# The built-in decoder takes precedence over the custom hook for WebP.
set(MTMD_VIDEO OFF CACHE BOOL "Use only the wrapper's bounded decoder" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "Build llama.cpp tests" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "Build llama.cpp examples" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "Build llama.cpp server" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "Build llama.cpp tools" FORCE)
set(LLAMA_HTTPLIB OFF CACHE BOOL "Disable httplib" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "Disable OpenSSL" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "Disable native CPU optimizations for portability" FORCE)

if (NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
    message(FATAL_ERROR "Missing submodule: third_party/llama.cpp. Run: git submodule update --init --recursive")
endif()

set(LLAMADART_VULKAN_HEADERS_INCLUDE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/Vulkan-Headers/include")
if (NOT EXISTS "${LLAMADART_VULKAN_HEADERS_INCLUDE}/vulkan/vulkan_core.h")
    message(FATAL_ERROR "Missing submodule: third_party/Vulkan-Headers. Run: git submodule update --init --recursive")
endif()
if (GGML_VULKAN)
    set(Vulkan_INCLUDE_DIR "${LLAMADART_VULKAN_HEADERS_INCLUDE}" CACHE PATH
        "Pinned compile-time Vulkan headers" FORCE)
endif()

# Set defaults for Release builds
if (CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
endif()

if (APPLE)
    # Default Metal options for macOS/iOS (allow presets/CLI overrides)
    if (NOT DEFINED GGML_BLAS)
        set(GGML_BLAS OFF CACHE BOOL "Disable BLAS backend on Apple by default")
    endif()
    if (NOT DEFINED GGML_CPU_KLEIDIAI)
        set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "Disable KleidiAI on Apple by default")
    endif()
    if (NOT DEFINED GGML_METAL)
        set(GGML_METAL ON CACHE BOOL "Enable Metal")
    endif()
    if (NOT DEFINED GGML_METAL_EMBED_LIBRARY)
        set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "Embed Metal library")
    endif()
    if (NOT DEFINED GGML_METAL_USE_BF16)
        set(GGML_METAL_USE_BF16 OFF CACHE BOOL "Use BF16 in Metal")
    endif()
endif()

add_subdirectory(third_party/llama.cpp)
include(cmake/llama_cpp_patches.cmake)
llamadart_apply_llama_cpp_patches()
if (MSVC)
    # Patches 0017 and 0018 catch what an extern "C" ggml call throws. As in
    # llamadart_lib below, /EHsc would drop those catches.
    foreach(source src/llama-context.cpp src/llama-moe-cache.cpp)
        set_property(SOURCE
            "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp-patched/${source}"
            TARGET_DIRECTORY llama
            APPEND PROPERTY COMPILE_OPTIONS /EHsc-)
    endforeach()
endif()
include(cmake/kleidiai_windows.cmake)
llamadart_configure_kleidiai_windows_assembly()

# Probe declarations without calling upstream symbols or running target code.
# Recheck after switching upstream revisions in an existing build.
include(CheckCXXSourceCompiles)
# Compile only: a linked probe also depends on whether the compiler emits an
# inline function from the headers and on the library that defines it. GCC
# emits chat.h's jinja functions, so a linked LFM3 probe failed on Linux and
# compiled speech output out of the release bundles (llamadart-native#146).
function(llamadart_probe_declaration result source)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    check_cxx_source_compiles("${source}" ${result})
endfunction()
include(CMakePushCheckState)
# Match the wrapper's C++17 contract when probing common.h (std::filesystem).
set(CMAKE_CXX_STANDARD 17)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_INCLUDES
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/tools/mtmd")
unset(LLAMADART_GGML_HAS_PREC_ACC CACHE)
llamadart_probe_declaration(LLAMADART_GGML_HAS_PREC_ACC
    "#include <ggml.h>
int main() { return sizeof(decltype(&ggml_prec_set_acc)) == 0; }")
unset(LLAMADART_MTMD_HELPER_HAS_OPTIONS CACHE)
llamadart_probe_declaration(LLAMADART_MTMD_HELPER_HAS_OPTIONS
    "#include <mtmd-helper.h>
int main() { return sizeof(decltype(mtmd_helper_init_opt_default())) == 0; }")
unset(LLAMADART_MTMD_HELPER_HAS_EMBD_BATCH CACHE)
llamadart_probe_declaration(LLAMADART_MTMD_HELPER_HAS_EMBD_BATCH
    "#include <mtmd-helper.h>
int main() { return sizeof(mtmd_helper_embd_batch) == 0; }")
unset(LLAMADART_MTMD_AUDIO_HAS_TEMP CACHE)
llamadart_probe_declaration(LLAMADART_MTMD_AUDIO_HAS_TEMP
    "#include <mtmd-helper.h>
int main() { return sizeof(decltype(mtmd_helper_gen_audio_inp::temp)) == 0; }")
unset(LLAMADART_MTMD_AUDIO_HAS_SPEED CACHE)
llamadart_probe_declaration(LLAMADART_MTMD_AUDIO_HAS_SPEED
    "#include <mtmd-helper.h>
int main() { return sizeof(decltype(mtmd_helper_gen_audio_inp::speed)) == 0; }")
unset(LLAMADART_MTMD_HAS_GEN_STATE CACHE)
llamadart_probe_declaration(LLAMADART_MTMD_HAS_GEN_STATE
    "#include <mtmd.h>
int main() { return sizeof(decltype(&mtmd_gen_state_init)) == 0; }")
unset(LLAMADART_MTMD_HAS_SOPRANO CACHE)
llamadart_probe_declaration(LLAMADART_MTMD_HAS_SOPRANO
    "#include <mtmd.h>
int main() { return MTMD_GEN_AUDIO_TYPE_SOPRANO == MTMD_GEN_AUDIO_TYPE_NONE; }")
# Predefined voices as voice bitmaps (upstream v0.9.0, #31429).
unset(LLAMADART_MTMD_HAS_GEN_VOICES CACHE)
llamadart_probe_declaration(LLAMADART_MTMD_HAS_GEN_VOICES
    "#include <mtmd.h>
int main() {
  mtmd_gen_audio_info info{};
  return info.n_voices != 0 ||
         sizeof(decltype(&mtmd_gen_audio_voice_name)) == 0 ||
         sizeof(decltype(&mtmd_gen_audio_get_voice)) == 0 ||
         sizeof(decltype(&mtmd_bitmap_is_voice)) == 0;
}")
unset(LLAMADART_MTMD_HAS_CHATTERBOX CACHE)
llamadart_probe_declaration(LLAMADART_MTMD_HAS_CHATTERBOX
    "#include <mtmd.h>
int main() {
  return MTMD_GEN_AUDIO_TYPE_CHATTERBOX == MTMD_GEN_AUDIO_TYPE_NONE ||
         sizeof(decltype(&mtmd_gen_audio_read_tensor)) == 0;
}")
unset(LLAMADART_MTMD_HAS_KOKORO CACHE)
llamadart_probe_declaration(LLAMADART_MTMD_HAS_KOKORO
    "#include <mtmd.h>
int main() { return MTMD_GEN_AUDIO_TYPE_KOKORO == MTMD_GEN_AUDIO_TYPE_NONE; }")
unset(LLAMADART_MTMD_HAS_VOXCPM2 CACHE)
llamadart_probe_declaration(LLAMADART_MTMD_HAS_VOXCPM2
    "#include <mtmd.h>
int main() { return MTMD_GEN_AUDIO_TYPE_VOXCPM2 == MTMD_GEN_AUDIO_TYPE_NONE; }")
list(APPEND CMAKE_REQUIRED_INCLUDES
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor")
unset(LLAMADART_HAS_REASONING_BUDGET_MULTI CACHE)
llamadart_probe_declaration(LLAMADART_HAS_REASONING_BUDGET_MULTI
    "#include <reasoning-budget.h>
#include <type_traits>
static_assert(std::is_invocable_r_v<llama_sampler *,
    decltype(&common_reasoning_budget_init), const llama_vocab *,
    const std::vector<llama_tokens> &, const std::vector<llama_tokens> &,
    const llama_tokens &, int32_t, common_reasoning_budget_state>);
static_assert(std::is_invocable_r_v<const llama_tokens *,
    decltype(&common_reasoning_budget_get_end_match), const llama_sampler *>);
int main() { return 0; }")
unset(LLAMADART_SPECULATIVE_HAS_COMMON_BATCH CACHE)
llamadart_probe_declaration(LLAMADART_SPECULATIVE_HAS_COMMON_BATCH
    "#include <common.h>
int main() { return sizeof(common_batch) == 0; }")
# common_batch predates its separate MTP state-input API (v0.6.0 lacks it).
unset(LLAMADART_SPECULATIVE_HAS_BATCH_STATE CACHE)
llamadart_probe_declaration(LLAMADART_SPECULATIVE_HAS_BATCH_STATE
    "#include <common.h>
int main() { return sizeof(decltype(&common_batch::set_embd_state)) == 0; }")
# v1.1.0 adds the DFlash2 and LiliCorr block drafts before the n-gram types.
unset(LLAMADART_SPECULATIVE_HAS_DFLASH2 CACHE)
llamadart_probe_declaration(LLAMADART_SPECULATIVE_HAS_DFLASH2
    "#include <common.h>
int main() { return COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 + COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR == 0; }")
# common_fit_params and common_get_device_memory_data take a list of model
# paths, and the latter reports the skipped layers, from v1.0.0 on; v0.8.0 and
# v0.9.0 take a single path.
unset(LLAMADART_FIT_HAS_PATH_LIST CACHE)
llamadart_probe_declaration(LLAMADART_FIT_HAS_PATH_LIST
    "#include <fit.h>
int main() {
  common_params_fit_status (*fit)(const std::vector<std::string> &,
      llama_model_params *, llama_context_params *, float *,
      llama_model_tensor_buft_override *, size_t *, uint32_t,
      const common_fit_extra_model *, ggml_log_level) = &common_fit_params;
  return fit == nullptr;
}")
unset(LLAMADART_FIT_HAS_LOADED_OUTPUT CACHE)
llamadart_probe_declaration(LLAMADART_FIT_HAS_LOADED_OUTPUT
    "#include <fit.h>
int main() {
  common_device_memory_data_vec (*measure)(const std::vector<std::string> &,
      const llama_model_params *, const llama_context_params *,
      std::vector<ggml_backend_dev_t> &, uint32_t &, uint32_t &, uint32_t &,
      uint32_t &, common_fit_loaded *, ggml_log_level) = &common_get_device_memory_data;
  return measure == nullptr;
}")
unset(LLAMADART_FIT_HAS_NGL_SKIP CACHE)
if (LLAMADART_FIT_HAS_LOADED_OUTPUT)
    set(LLAMADART_FIT_HAS_NGL_SKIP ON)
else()
    llamadart_probe_declaration(LLAMADART_FIT_HAS_NGL_SKIP
        "#include <fit.h>
int main() {
  common_device_memory_data_vec (*measure)(const std::vector<std::string> &,
      const llama_model_params *, const llama_context_params *,
      std::vector<ggml_backend_dev_t> &, uint32_t &, uint32_t &, uint32_t &,
      uint32_t &, ggml_log_level) = &common_get_device_memory_data;
  return measure == nullptr;
}")
endif()
unset(LLAMADART_MTMD_HAS_LFM3A_GEN CACHE)
llamadart_probe_declaration(LLAMADART_MTMD_HAS_LFM3A_GEN
    "#include <chat.h>
#include <mtmd-helper.h>
int main() {
  return MTMD_GEN_AUDIO_TYPE_LFM3A == 0 ||
         sizeof(decltype(&mtmd_helper_gen_audio_next_is_text)) == 0 ||
         sizeof(decltype(&common_chat_get_tts_prompt)) == 0;
}")
if (NOT LLAMADART_MTMD_HAS_GEN_VOICES OR NOT LLAMADART_MTMD_HAS_LFM3A_GEN)
    set(LLAMADART_MTMD_HAS_KOKORO OFF)
endif()
unset(LLAMADART_CONTEXT_HAS_MOE_CPU_SHARE CACHE)
llamadart_probe_declaration(LLAMADART_CONTEXT_HAS_MOE_CPU_SHARE
    "#include <llama.h>
int main() { return sizeof(decltype(llama_context_params::moe_cache_cpu_share)) == 0; }")
unset(LLAMADART_CONTEXT_HAS_MOE_CACHE CACHE)
llamadart_probe_declaration(LLAMADART_CONTEXT_HAS_MOE_CACHE
    "#include <llama.h>
int main() { return sizeof(decltype(llama_context_params::moe_cache_size)) == 0; }")
unset(LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE CACHE)
llamadart_probe_declaration(LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE
    "#include <llama.h>
int main() { return sizeof(decltype(llama_context_params::moe_cache_host_size)) == 0; }")
unset(LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH CACHE)
llamadart_probe_declaration(LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH
    "#include <llama.h>
int main() { return sizeof(decltype(&llama_model_n_embd_nextn)) == 0; }")
unset(LLAMADART_PROBE_LLAMA_PROCESS CACHE)
llamadart_probe_declaration(LLAMADART_PROBE_LLAMA_PROCESS
    "#include <llama.h>
int main() { return sizeof(decltype(&llama_process)) == 0; }")
if (NOT LLAMADART_PROBE_LLAMA_PROCESS)
    message(FATAL_ERROR "llama.cpp must declare llama_process (extended-batch API)")
endif()
list(APPEND CMAKE_REQUIRED_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/src")
unset(LLAMADART_PROBE_DECISION_API CACHE)
llamadart_probe_declaration(LLAMADART_PROBE_DECISION_API
    "#include <llama-ext.h>
#include <type_traits>
static_assert(std::is_enum_v<llama_pool_span_type>);
static_assert(std::is_same_v<decltype(&llama_model_decision_label),
    const char * (*)(const llama_model *, uint32_t)>);
static_assert(std::is_same_v<decltype(&llama_batch_ext_set_pool_span),
    bool (*)(llama_batch_ext *, int32_t, int32_t)>);
static_assert(std::is_same_v<decltype(&llama_batch_ext_set_pool_span_type),
    bool (*)(llama_batch_ext *, int32_t, llama_pool_span_type)>);
static_assert(std::is_same_v<decltype(&llama_n_spans_max),
    uint32_t (*)(const llama_context *)>);
static_assert(std::is_same_v<decltype(&llama_get_embeddings_pool_span),
    float * (*)(llama_context *, int32_t)>);")
if (NOT LLAMADART_PROBE_DECISION_API)
    message(FATAL_ERROR "llama.cpp decision label or pool-span declarations changed")
endif()
cmake_pop_check_state()

if (MSVC AND NOT LLAMADART_MSVC_LLAMA_COMMON_IPO)
    # MSVC link.exe can access-violate while linking llama-common.dll with
    # LTCG. Keep IPO elsewhere, but compile this utility stack without LTCG.
    llamadart_disable_ipo(llama-common llama-common-base cpp-httplib)
endif()

if (MSVC AND NOT LLAMADART_MSVC_MTMD_IPO)
    # CMake's WINDOWS_EXPORT_ALL_SYMBOLS scanner cannot read MSVC LTCG object
    # files when generating mtmd.dll's exports. Keep IPO enabled globally, but
    # emit ordinary COFF objects for this shared library.
    llamadart_disable_ipo(mtmd)
endif()

llamadart_attach_arm_cpu_backend_score(ggml-cpu)

# Retain owned statics in every Linux runtime library and backend module.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    include(cmake/linux_static_destructors.cmake)
    llamadart_drop_static_destructors(
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp")
endif()

add_library(llamadart_lib SHARED
    "src/llama_dart_wrapper.cpp"
    "src/llama_dart_build_identity.cpp"
    "src/llama_dart_openvino.cpp"
    "src/llama_dart_file_sha256.cpp"
    "src/llama_dart_image_token_limit.cpp"
    "src/llama_dart_device_memory.cpp"
    "src/llama_dart_vulkan_device_info.cpp")
include(cmake/build_identity.cmake)
llamadart_add_build_identity(llamadart_lib)
if (TARGET ggml-openvino)
    if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
        NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" OR
        NOT GGML_BACKEND_DL OR NOT LLAMADART_OPENVINO_RUNTIME_BUILD OR
        NOT LLAMADART_OPENCL_CPP_HEADERS)
        message(FATAL_ERROR "OpenVINO needs a Linux x64 module build with the pinned SDK from tools/build.py")
    endif()
    target_sources(ggml-openvino PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/llama_dart_openvino_shim.cpp")
    target_include_directories(ggml-openvino PRIVATE
        third_party/llama.cpp/include third_party/llama.cpp/ggml/src/ggml-openvino)
    target_include_directories(ggml-openvino SYSTEM PRIVATE "${LLAMADART_OPENCL_CPP_HEADERS}")
    target_compile_definitions(ggml-openvino PRIVATE
        LLAMADART_OPENVINO_RUNTIME_BUILD="${LLAMADART_OPENVINO_RUNTIME_BUILD}")
    llamadart_use_build_identity(ggml-openvino)
    target_link_options(ggml-openvino PRIVATE "LINKER:--disable-new-dtags")
    set_target_properties(ggml-openvino PROPERTIES
        OUTPUT_NAME llamadart-openvino
        BUILD_WITH_INSTALL_RPATH ON
        INSTALL_RPATH "$ORIGIN")
endif()
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(llamadart_lib PRIVATE
        $<TARGET_OBJECTS:llamadart_static_destructors>)
    # Held objects and native finalizer callbacks may outlive a dlclose.
    # Retain the wrapper together with the owned statics.
    target_link_options(llamadart_lib PRIVATE -Wl,-z,nodelete)
endif()
# The Vulkan device facts need only the Vulkan types: the loader is opened at
# run time, so libllamadart links no Vulkan library and loads without one.
target_include_directories(llamadart_lib SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor/hash"
    "${LLAMADART_VULKAN_HEADERS_INCLUDE}")
target_link_libraries(llamadart_lib PRIVATE ${CMAKE_DL_LIBS})
if (WIN32 AND LLAMADART_VIDEO_SUBPROCESS)
    target_link_libraries(llamadart_lib PRIVATE advapi32)
endif()
if (MSVC)
    # /EHsc lets the compiler assume that an extern "C" function never throws,
    # and it then drops the wrapper's catch around every llama.cpp call. With
    # /EHsc- (/EHs without that assumption) the exception barrier is kept.
    target_compile_options(llamadart_lib PRIVATE /EHsc-)
endif()
target_compile_definitions(llamadart_lib PRIVATE
    LLAMADART_VIDEO_SUBPROCESS=$<BOOL:${LLAMADART_VIDEO_SUBPROCESS}>
    LLAMADART_HAS_REASONING_BUDGET_MULTI=$<BOOL:${LLAMADART_HAS_REASONING_BUDGET_MULTI}>
    LLAMADART_FIT_HAS_PATH_LIST=$<BOOL:${LLAMADART_FIT_HAS_PATH_LIST}>
    LLAMADART_FIT_HAS_LOADED_OUTPUT=$<BOOL:${LLAMADART_FIT_HAS_LOADED_OUTPUT}>
    LLAMADART_FIT_HAS_NGL_SKIP=$<BOOL:${LLAMADART_FIT_HAS_NGL_SKIP}>
    LLAMADART_CONTEXT_HAS_MOE_CACHE=$<BOOL:${LLAMADART_CONTEXT_HAS_MOE_CACHE}>
    LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE=$<BOOL:${LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE}>
    LLAMADART_MTMD_HELPER_HAS_EMBD_BATCH=$<BOOL:${LLAMADART_MTMD_HELPER_HAS_EMBD_BATCH}>
    LLAMADART_MTMD_HAS_GEN_STATE=$<BOOL:${LLAMADART_MTMD_HAS_GEN_STATE}>
    LLAMADART_MTMD_HAS_LFM3A_GEN=$<BOOL:${LLAMADART_MTMD_HAS_LFM3A_GEN}>
    LLAMADART_MTMD_HAS_SOPRANO=$<BOOL:${LLAMADART_MTMD_HAS_SOPRANO}>
    LLAMADART_MTMD_HAS_GEN_VOICES=$<BOOL:${LLAMADART_MTMD_HAS_GEN_VOICES}>
    LLAMADART_MTMD_HAS_VOXCPM2=$<BOOL:${LLAMADART_MTMD_HAS_VOXCPM2}>
    LLAMADART_MTMD_HAS_KOKORO=$<BOOL:${LLAMADART_MTMD_HAS_KOKORO}>
    LLAMADART_MTMD_HAS_CHATTERBOX=$<BOOL:${LLAMADART_MTMD_HAS_CHATTERBOX}>
    LLAMADART_SPECULATIVE_HAS_COMMON_BATCH=$<BOOL:${LLAMADART_SPECULATIVE_HAS_COMMON_BATCH}>
    LLAMADART_SPECULATIVE_HAS_BATCH_STATE=$<BOOL:${LLAMADART_SPECULATIVE_HAS_BATCH_STATE}>
    LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH=$<BOOL:${LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH}>
    LLAMADART_SPECULATIVE_HAS_DFLASH2=$<BOOL:${LLAMADART_SPECULATIVE_HAS_DFLASH2}>
    LLAMADART_MTMD_HELPER_HAS_OPTIONS=$<BOOL:${LLAMADART_MTMD_HELPER_HAS_OPTIONS}>
    LLAMADART_MTMD_AUDIO_HAS_TEMP=$<BOOL:${LLAMADART_MTMD_AUDIO_HAS_TEMP}>
    LLAMADART_MTMD_AUDIO_HAS_SPEED=$<BOOL:${LLAMADART_MTMD_AUDIO_HAS_SPEED}>)

if (DEFINED LLAMADART_EXPECTED_TTS_MODEL_TYPES)
    target_compile_definitions(llamadart_lib PRIVATE
        LLAMADART_EXPECTED_TTS_MODEL_TYPES=${LLAMADART_EXPECTED_TTS_MODEL_TYPES})
endif()

if (MINGW)
    target_link_options(llamadart_lib PRIVATE -Wl,--export-all-symbols)
endif()

if (APPLE AND LLAMADART_CONSOLIDATE)
    # Ensure static libs are fully embedded into libllamadart.dylib.
    target_link_libraries(llamadart_lib PUBLIC
        -Wl,-force_load llama
        -Wl,-force_load mtmd
        -Wl,-force_load llama-common)
else()
    # Thin wrapper library; llama.cpp / ggml remain separate dynamic libraries.
    target_link_libraries(llamadart_lib PUBLIC llama mtmd llama-common)
endif()

target_compile_features(llamadart_lib PRIVATE cxx_std_17)

set_target_properties(llamadart_lib PROPERTIES
    OUTPUT_NAME llamadart
    LIBRARY_OUTPUT_NAME llamadart
)

target_include_directories(llamadart_lib PRIVATE
    third_party/llama.cpp/include
    third_party/llama.cpp/ggml/src
    third_party/llama.cpp/src
    third_party/llama.cpp/common
    src
)

function(llamadart_add_backend_test name)
    add_test(NAME ${name} COMMAND ${ARGN})
    if (APPLE AND GGML_METAL)
        # Metal shader compilation shares a cache between processes. This
        # lock coordinates one CTest run, so other checkouts can still race.
        set_property(TEST ${name} APPEND PROPERTY RESOURCE_LOCK llamadart_metal_shader_cache)
    endif()
endfunction()

if (LLAMADART_BUILD_TESTS)
    enable_testing()
    target_compile_definitions(llamadart_lib PRIVATE LLAMADART_TESTING=1)
    if (NOT CMAKE_CROSSCOMPILING AND (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_SYSTEM_NAME STREQUAL "Darwin"))
        set(hexagon_dir ggml/src/ggml-hexagon)
        set(hexagon_host_source ${hexagon_dir}/ggml-hexagon.cpp)
        set(hexagon_upstream ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/${hexagon_dir})
        if (hexagon_host_source IN_LIST LLAMADART_LLAMA_CPP_PATCHED_SOURCES)
            set(hexagon_host_source "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp-patched/${hexagon_host_source}")
        else()
            set(hexagon_host_source "${hexagon_upstream}/ggml-hexagon.cpp")
        endif()
        add_executable(llamadart_hexagon_startup_test
            tests/hexagon_startup_test.cpp
            "${hexagon_upstream}/htp-fusion.cpp"
            "${hexagon_upstream}/htp-kparams.cpp"
            "${hexagon_upstream}/htp-lower.cpp"
            "${hexagon_upstream}/htp-opnode.cpp"
            "${hexagon_upstream}/htp-repack.cpp")
        target_compile_features(llamadart_hexagon_startup_test PRIVATE cxx_std_17)
        if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm)")
            # GCC defines __fp16 only on Arm; the host Hexagon sources use it for sizes and storage.
            target_compile_definitions(llamadart_hexagon_startup_test PRIVATE __fp16=_Float16)
        endif()
        target_compile_definitions(llamadart_hexagon_startup_test PRIVATE
            "LLAMADART_HEXAGON_HOST_SOURCE=\"${hexagon_host_source}\"")
        target_include_directories(llamadart_hexagon_startup_test PRIVATE
            tests/fixtures/hexagon_fastrpc src third_party/llama.cpp/include
            third_party/llama.cpp/ggml/src "${hexagon_upstream}")
        target_link_libraries(llamadart_hexagon_startup_test PRIVATE llamadart_lib)
        foreach(scenario IN ITEMS cleanup-ok cleanup-fail group-rollback constructed-abort)
            add_test(NAME llamadart_hexagon_startup_${scenario}
                COMMAND llamadart_hexagon_startup_test ${scenario})
            set_tests_properties(llamadart_hexagon_startup_${scenario} PROPERTIES TIMEOUT 30)
        endforeach()
    endif()

    include(cmake/openvino_tests.cmake)
    add_executable(llamadart_f16_dot_accumulation_test tests/f16_dot_accumulation_test.cpp)
    target_compile_features(llamadart_f16_dot_accumulation_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_f16_dot_accumulation_test PRIVATE
        LLAMADART_GGML_HAS_PREC_ACC=$<BOOL:${LLAMADART_GGML_HAS_PREC_ACC}>
        LLAMADART_TEST_LLAMAFILE=$<BOOL:${GGML_LLAMAFILE}>
        LLAMADART_TEST_F32_QUERY=$<BOOL:${LLAMADART_CONTEXT_HAS_MOE_CPU_SHARE}>)
    target_include_directories(llamadart_f16_dot_accumulation_test PRIVATE
        third_party/llama.cpp/ggml/src third_party/llama.cpp/ggml/src/ggml-cpu)
    target_link_libraries(llamadart_f16_dot_accumulation_test PRIVATE ${CMAKE_DL_LIBS})
    target_link_libraries(llamadart_f16_dot_accumulation_test PRIVATE ggml ggml-base)
    if (GGML_BACKEND_DL)
        target_compile_definitions(llamadart_f16_dot_accumulation_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        add_dependencies(llamadart_f16_dot_accumulation_test ggml-cpu)
    else()
        target_link_libraries(llamadart_f16_dot_accumulation_test PRIVATE ggml-cpu)
    endif()
    add_test(NAME llamadart_f16_dot_accumulation_test COMMAND llamadart_f16_dot_accumulation_test)
    add_test(NAME llamadart_f16_residual_kernels_test
        COMMAND llamadart_f16_dot_accumulation_test --residual)
    set_tests_properties(llamadart_f16_residual_kernels_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
    set_tests_properties(llamadart_f16_dot_accumulation_test PROPERTIES TIMEOUT 30)

    add_library(llamadart_owner_creation_gate SHARED tests/owner_creation_gate.cpp)
    target_compile_features(llamadart_owner_creation_gate PRIVATE cxx_std_17)
    target_include_directories(llamadart_owner_creation_gate PRIVATE
        src third_party/llama.cpp/include third_party/llama.cpp/ggml/include)
    target_link_libraries(llamadart_owner_creation_gate PRIVATE Threads::Threads)

    add_executable(llamadart_owner_api_test tests/owner_api_test.cpp)
    add_dependencies(llamadart_owner_api_test llamadart_owner_creation_gate)
    target_compile_features(llamadart_owner_api_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_owner_api_test PRIVATE
        LLAMADART_CONTEXT_HAS_MOE_CACHE=$<BOOL:${LLAMADART_CONTEXT_HAS_MOE_CACHE}>
        LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE=$<BOOL:${LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE}>
        LLAMADART_SPECULATIVE_HAS_BATCH_STATE=$<BOOL:${LLAMADART_SPECULATIVE_HAS_BATCH_STATE}>
        LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH=$<BOOL:${LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH}>
        LLAMADART_SPECULATIVE_HAS_COMMON_BATCH=$<BOOL:${LLAMADART_SPECULATIVE_HAS_COMMON_BATCH}>)
    target_link_libraries(llamadart_owner_api_test PRIVATE llamadart_lib Threads::Threads)
    target_include_directories(llamadart_owner_api_test PRIVATE src
        third_party/llama.cpp/common third_party/llama.cpp/tools/mtmd)
    add_test(NAME llamadart_owner_api_test COMMAND llamadart_owner_api_test)
    foreach(scenario unowned-first owned-first all-unowned same-owner foreign-owner)
        add_test(NAME llamadart_owner_dependency_${scenario}
            COMMAND llamadart_owner_api_test dependency-${scenario})
        set_tests_properties(llamadart_owner_dependency_${scenario} PROPERTIES TIMEOUT 15)
    endforeach()
    add_test(NAME llamadart_owner_specialized_process_exit COMMAND llamadart_owner_api_test specialized-process-exit)
    add_test(NAME llamadart_owner_process_exit COMMAND llamadart_owner_api_test process-exit)
    add_test(NAME llamadart_owner_process_exit_race COMMAND llamadart_owner_api_test process-exit-race)
    set_tests_properties(llamadart_owner_api_test llamadart_owner_process_exit
        llamadart_owner_process_exit_race llamadart_owner_specialized_process_exit PROPERTIES TIMEOUT 30)

    add_executable(llamadart_owner_reentrancy_test tests/owner_reentrancy_test.cpp)
    target_compile_features(llamadart_owner_reentrancy_test PRIVATE cxx_std_17)
    target_link_libraries(llamadart_owner_reentrancy_test PRIVATE llamadart_lib Threads::Threads)
    target_include_directories(llamadart_owner_reentrancy_test PRIVATE src)
    foreach(scenario nested ordinary concurrent-drain concurrent-free ancestor-free ancestor-ordinary-free)
        add_test(NAME llamadart_owner_reentrant_${scenario}
            COMMAND llamadart_owner_reentrancy_test ${scenario})
        set_tests_properties(llamadart_owner_reentrant_${scenario} PROPERTIES TIMEOUT 15)
    endforeach()

    add_executable(llamadart_speculative_api_test tests/speculative_api_test.cpp)
    target_compile_features(llamadart_speculative_api_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_speculative_api_test PRIVATE
        LLAMADART_TESTING=1
        LLAMADART_CONTEXT_HAS_MOE_CACHE=$<BOOL:${LLAMADART_CONTEXT_HAS_MOE_CACHE}>
        LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE=$<BOOL:${LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE}>
        LLAMADART_SPECULATIVE_HAS_COMMON_BATCH=$<BOOL:${LLAMADART_SPECULATIVE_HAS_COMMON_BATCH}>
        LLAMADART_SPECULATIVE_HAS_BATCH_STATE=$<BOOL:${LLAMADART_SPECULATIVE_HAS_BATCH_STATE}>
        LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH=$<BOOL:${LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH}>
        LLAMADART_SPECULATIVE_HAS_DFLASH2=$<BOOL:${LLAMADART_SPECULATIVE_HAS_DFLASH2}>)
    target_link_libraries(llamadart_speculative_api_test PRIVATE llamadart_lib)
    target_include_directories(llamadart_speculative_api_test PRIVATE
        third_party/llama.cpp/common
        third_party/llama.cpp/src
        third_party/llama.cpp/ggml/src
        src
    )
    add_test(NAME llamadart_speculative_api_test COMMAND llamadart_speculative_api_test)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    if (UNIX AND NOT CMAKE_CROSSCOMPILING)
        foreach(scenario unset missing-dynamic missing-static unreadable-dynamic)
            add_test(NAME llamadart_speculative_ngram_cache_log_${scenario}
                COMMAND "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_ngram_cache_log_contract.py"
                    "$<TARGET_FILE:llamadart_speculative_api_test>" ${scenario})
            set_tests_properties(llamadart_speculative_ngram_cache_log_${scenario}
                PROPERTIES TIMEOUT 30)
        endforeach()
    endif()

    add_executable(llamadart_tts_api_test tests/tts_api_test.c)
    target_link_libraries(llamadart_tts_api_test PRIVATE llamadart_lib)
    target_include_directories(llamadart_tts_api_test PRIVATE src)
    add_test(NAME llamadart_deprecated_batch_calls
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_deprecated_batch_calls.py")
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" tools/expected_tts_model_types.py --require-floor
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_VARIABLE expected_tts_model_types
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    add_test(NAME llamadart_tts_api_test COMMAND llamadart_tts_api_test)
    set_tests_properties(llamadart_tts_api_test PROPERTIES
        ENVIRONMENT "LLAMADART_EXPECTED_TTS_MODEL_TYPES=${expected_tts_model_types}")

    add_executable(llamadart_tts_types_test tests/tts_types_test.cpp)
    target_compile_features(llamadart_tts_types_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_tts_types_test PRIVATE
        LLAMADART_MTMD_HAS_LFM3A_GEN=$<BOOL:${LLAMADART_MTMD_HAS_LFM3A_GEN}>
        LLAMADART_MTMD_HAS_SOPRANO=$<BOOL:${LLAMADART_MTMD_HAS_SOPRANO}>
        LLAMADART_MTMD_HAS_GEN_VOICES=$<BOOL:${LLAMADART_MTMD_HAS_GEN_VOICES}>
        LLAMADART_MTMD_HAS_VOXCPM2=$<BOOL:${LLAMADART_MTMD_HAS_VOXCPM2}>
        LLAMADART_MTMD_HAS_KOKORO=$<BOOL:${LLAMADART_MTMD_HAS_KOKORO}>
        LLAMADART_MTMD_HAS_CHATTERBOX=$<BOOL:${LLAMADART_MTMD_HAS_CHATTERBOX}>)
    target_include_directories(llamadart_tts_types_test PRIVATE
        src
        third_party/llama.cpp/include
        third_party/llama.cpp/ggml/include
        third_party/llama.cpp/tools/mtmd
    )
    add_test(NAME llamadart_tts_types_test COMMAND llamadart_tts_types_test)

    add_executable(llamadart_asr_stream_api_test tests/asr_stream_api_test.c)
    target_link_libraries(llamadart_asr_stream_api_test PRIVATE llamadart_lib)
    target_include_directories(llamadart_asr_stream_api_test PRIVATE src)
    add_test(NAME llamadart_asr_stream_api_test COMMAND llamadart_asr_stream_api_test)

    add_executable(llamadart_asr_stream_meter_test tests/asr_stream_meter_test.cpp)
    target_compile_features(llamadart_asr_stream_meter_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_asr_stream_meter_test PRIVATE LLAMADART_TESTING=1)
    target_link_libraries(llamadart_asr_stream_meter_test PRIVATE llamadart_lib Threads::Threads)
    target_include_directories(llamadart_asr_stream_meter_test PRIVATE
        src
        third_party/llama.cpp/include
        third_party/llama.cpp/ggml/include
    )
    add_test(NAME llamadart_asr_stream_meter_test COMMAND llamadart_asr_stream_meter_test)

    add_executable(llamadart_diffusion_c_api_test tests/diffusion_c_api_test.c)
    target_link_libraries(llamadart_diffusion_c_api_test PRIVATE llamadart_lib)
    target_include_directories(llamadart_diffusion_c_api_test PRIVATE src)
    add_test(NAME llamadart_diffusion_c_api_test COMMAND llamadart_diffusion_c_api_test)

    add_executable(llamadart_decision_api_test tests/decision_api_test.cpp)
    target_compile_features(llamadart_decision_api_test PRIVATE cxx_std_17)
    target_link_libraries(llamadart_decision_api_test PRIVATE llamadart_lib)
    target_include_directories(llamadart_decision_api_test PRIVATE
        src third_party/llama.cpp/include third_party/llama.cpp/ggml/include
        third_party/llama.cpp/src)
    if (GGML_BACKEND_DL)
        target_compile_definitions(llamadart_decision_api_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        add_dependencies(llamadart_decision_api_test ggml-cpu)
    endif()
    llamadart_add_backend_test(llamadart_decision_api_test
        llamadart_decision_api_test "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(llamadart_decision_api_test PROPERTIES TIMEOUT 60)

    add_executable(llamadart_decision_c_api_test tests/decision_c_api_test.c)
    set_target_properties(llamadart_decision_c_api_test PROPERTIES
        C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
    target_link_libraries(llamadart_decision_c_api_test PRIVATE llamadart_lib)
    target_include_directories(llamadart_decision_c_api_test PRIVATE src)
    add_test(NAME llamadart_decision_c_api_test COMMAND llamadart_decision_c_api_test)

    # Upstream's loop is compiled here only, as the parity reference.
    add_executable(llamadart_diffusion_api_test tests/diffusion_api_test.cpp
        third_party/llama.cpp/examples/diffusion/diffusion.cpp)
    target_compile_features(llamadart_diffusion_api_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_diffusion_api_test PRIVATE LLAMADART_TESTING=1)
    target_include_directories(llamadart_diffusion_api_test PRIVATE
        src
        third_party/llama.cpp/common
        third_party/llama.cpp/examples/diffusion)
    target_link_libraries(llamadart_diffusion_api_test PRIVATE llamadart_lib)
    if (LLAMADART_CONSOLIDATE)
        # The library exports upstream's symbols, and a second static copy
        # would have its own backend registry.
        target_include_directories(llamadart_diffusion_api_test PRIVATE
            third_party/llama.cpp/include
            third_party/llama.cpp/ggml/include
            third_party/llama.cpp/vendor)
    else()
        target_link_libraries(llamadart_diffusion_api_test PRIVATE llama-common llama)
    endif()
    if (GGML_BACKEND_DL)
        target_compile_definitions(llamadart_diffusion_api_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        add_dependencies(llamadart_diffusion_api_test ggml-cpu)
    endif()
    llamadart_add_backend_test(llamadart_diffusion_api_test
        llamadart_diffusion_api_test "${CMAKE_CURRENT_BINARY_DIR}")

    add_executable(llamadart_tts_stream_test tests/tts_stream_test.cpp)
    target_compile_features(llamadart_tts_stream_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_tts_stream_test PRIVATE LLAMADART_TESTING=1)
    target_link_libraries(llamadart_tts_stream_test PRIVATE llamadart_lib)
    target_include_directories(llamadart_tts_stream_test PRIVATE
        src
        third_party/llama.cpp/include
        third_party/llama.cpp/ggml/include
        third_party/llama.cpp/tools/mtmd
    )
    add_test(NAME llamadart_tts_stream_test COMMAND llamadart_tts_stream_test)

    add_executable(llamadart_upstream_abi_test tests/upstream_abi_test.cpp)
    target_compile_features(llamadart_upstream_abi_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_upstream_abi_test PRIVATE src)
    target_link_libraries(llamadart_upstream_abi_test PRIVATE llamadart_lib)
    add_test(NAME llamadart_upstream_abi_test COMMAND llamadart_upstream_abi_test)

    add_executable(llamadart_build_identity_test tests/build_identity_test.c)
    target_link_libraries(llamadart_build_identity_test PRIVATE llamadart_lib)
    target_include_directories(llamadart_build_identity_test PRIVATE
        src "${LLAMADART_BUILD_IDENTITY_INCLUDE}")
    add_dependencies(llamadart_build_identity_test llamadart_build_identity)
    add_test(NAME llamadart_build_identity_test COMMAND llamadart_build_identity_test)

    add_executable(llamadart_tts_eval_test tests/tts_eval_test.cpp)
    target_compile_features(llamadart_tts_eval_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_tts_eval_test PRIVATE
        src third_party/llama.cpp/ggml/src)
    target_link_libraries(llamadart_tts_eval_test PRIVATE ggml Threads::Threads)
    set_target_properties(llamadart_tts_eval_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    llamadart_add_backend_test(llamadart_tts_eval_test llamadart_tts_eval_test)

    add_executable(llamadart_tts_seed_test tests/tts_seed_test.cpp)
    target_compile_features(llamadart_tts_seed_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_tts_seed_test PRIVATE
        src
        third_party/llama.cpp/include
        third_party/llama.cpp/ggml/include
    )
    add_test(NAME llamadart_tts_seed_test COMMAND llamadart_tts_seed_test)

    add_executable(llamadart_tts_batch_test tests/tts_batch_test.cpp)
    target_compile_features(llamadart_tts_batch_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_tts_batch_test PRIVATE src)
    add_test(NAME llamadart_tts_batch_test COMMAND llamadart_tts_batch_test)

    add_executable(llamadart_tts_sampler_test tests/tts_sampler_test.cpp)
    target_compile_features(llamadart_tts_sampler_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_tts_sampler_test PRIVATE src)
    target_link_libraries(llamadart_tts_sampler_test PRIVATE llama)
    add_test(NAME llamadart_tts_sampler_test COMMAND llamadart_tts_sampler_test)

    add_executable(llamadart_image_token_limit_test tests/image_token_limit_test.cpp)
    target_compile_features(llamadart_image_token_limit_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_image_token_limit_test PRIVATE
        src third_party/llama.cpp/include third_party/llama.cpp/tools/mtmd)
    target_link_libraries(llamadart_image_token_limit_test PRIVATE llamadart_lib ggml-base)
    if (GGML_BACKEND_DL AND NOT APPLE)
        target_compile_definitions(llamadart_image_token_limit_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        add_dependencies(llamadart_image_token_limit_test ggml-cpu)
    endif()
    llamadart_add_backend_test(llamadart_image_token_limit_test llamadart_image_token_limit_test)

    add_executable(llamadart_control_vector_test tests/control_vector_test.cpp)
    target_compile_features(llamadart_control_vector_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_control_vector_test PRIVATE
        src third_party/llama.cpp/include third_party/llama.cpp/ggml/include
        third_party/llama.cpp/common)
    target_compile_definitions(llamadart_control_vector_test PRIVATE LLAMADART_TESTING=1)
    target_link_libraries(llamadart_control_vector_test PRIVATE llamadart_lib)
    if (GGML_BACKEND_DL AND NOT APPLE)
        target_compile_definitions(llamadart_control_vector_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        add_dependencies(llamadart_control_vector_test ggml-cpu)
    endif()
    llamadart_add_backend_test(llamadart_control_vector_test llamadart_control_vector_test)

    add_executable(llamadart_fit_api_test tests/fit_api_test.cpp)
    target_compile_features(llamadart_fit_api_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_fit_api_test PRIVATE
        src third_party/llama.cpp/include third_party/llama.cpp/ggml/include
        third_party/llama.cpp/ggml/src)
    target_link_libraries(llamadart_fit_api_test PRIVATE llamadart_lib Threads::Threads)
    if (GGML_BACKEND_DL AND NOT APPLE)
        target_compile_definitions(llamadart_fit_api_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        add_dependencies(llamadart_fit_api_test ggml-cpu)
    endif()
    target_compile_definitions(llamadart_fit_api_test PRIVATE
        LLAMADART_TESTING=1
        LLAMADART_FIT_HAS_NGL_SKIP=$<BOOL:${LLAMADART_FIT_HAS_NGL_SKIP}>)
    llamadart_add_backend_test(llamadart_fit_api_test llamadart_fit_api_test)
    set_tests_properties(llamadart_fit_api_test PROPERTIES TIMEOUT 300)

    add_executable(llamadart_auto_fa_kv_layout_test tests/auto_fa_kv_layout_test.cpp)
    target_compile_features(llamadart_auto_fa_kv_layout_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_auto_fa_kv_layout_test PRIVATE
        src third_party/llama.cpp/include third_party/llama.cpp/ggml/include
        third_party/llama.cpp/ggml/src)
    if (APPLE AND LLAMADART_CONSOLIDATE)
        target_link_libraries(llamadart_auto_fa_kv_layout_test PRIVATE
            "$<TARGET_FILE:llamadart_lib>")
        add_dependencies(llamadart_auto_fa_kv_layout_test llamadart_lib)
        set_target_properties(llamadart_auto_fa_kv_layout_test PROPERTIES
            BUILD_RPATH "$<TARGET_FILE_DIR:llamadart_lib>")
    else()
        target_link_libraries(llamadart_auto_fa_kv_layout_test PRIVATE llamadart_lib ggml-base)
    endif()
    if (GGML_BACKEND_DL AND NOT APPLE)
        target_compile_definitions(llamadart_auto_fa_kv_layout_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        add_dependencies(llamadart_auto_fa_kv_layout_test ggml-cpu)
    endif()
    llamadart_add_backend_test(llamadart_auto_fa_kv_layout_test llamadart_auto_fa_kv_layout_test)
    set_tests_properties(llamadart_auto_fa_kv_layout_test PROPERTIES TIMEOUT 60)

    add_executable(llamadart_mtmd_compat_test tests/mtmd_compat_test.cpp)
    target_compile_features(llamadart_mtmd_compat_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_mtmd_compat_test PRIVATE src)
    target_compile_definitions(llamadart_mtmd_compat_test PRIVATE
        LLAMADART_MTMD_HELPER_HAS_EMBD_BATCH=$<BOOL:${LLAMADART_MTMD_HELPER_HAS_EMBD_BATCH}>
        LLAMADART_MTMD_HELPER_HAS_OPTIONS=$<BOOL:${LLAMADART_MTMD_HELPER_HAS_OPTIONS}>
        LLAMADART_MTMD_AUDIO_HAS_TEMP=$<BOOL:${LLAMADART_MTMD_AUDIO_HAS_TEMP}>
        LLAMADART_MTMD_AUDIO_HAS_SPEED=$<BOOL:${LLAMADART_MTMD_AUDIO_HAS_SPEED}>)
    target_link_libraries(llamadart_mtmd_compat_test PRIVATE mtmd)
    add_test(NAME llamadart_mtmd_compat_test COMMAND llamadart_mtmd_compat_test)

    add_executable(llamadart_barrier_test tests/barrier_test.cpp)
    target_compile_features(llamadart_barrier_test PRIVATE cxx_std_17)
    target_link_libraries(llamadart_barrier_test PRIVATE llamadart_lib)
    target_include_directories(llamadart_barrier_test PRIVATE
        third_party/llama.cpp/tools/mtmd
        src
    )
    add_test(NAME llamadart_barrier_test COMMAND llamadart_barrier_test)

    add_executable(llamadart_context_device_lost_test tests/context_device_lost_test.cpp)
    target_compile_features(llamadart_context_device_lost_test PRIVATE cxx_std_17)
    target_link_libraries(llamadart_context_device_lost_test PRIVATE llamadart_lib llama ggml)
    if (GGML_BACKEND_DL)
        target_compile_definitions(llamadart_context_device_lost_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        add_dependencies(llamadart_context_device_lost_test ggml-cpu)
    endif()
    target_include_directories(llamadart_context_device_lost_test PRIVATE
        src
        third_party/llama.cpp/ggml/src
        third_party/llama.cpp/tools/mtmd
    )
    if (MSVC)
        target_compile_options(llamadart_context_device_lost_test PRIVATE /UNDEBUG)
    else()
        target_compile_options(llamadart_context_device_lost_test PRIVATE -UNDEBUG)
    endif()
    add_test(NAME llamadart_context_device_lost_test
        COMMAND llamadart_context_device_lost_test
            "${CMAKE_CURRENT_BINARY_DIR}/context_device_lost_test_model.gguf")

    add_executable(llamadart_vocab_eog_test tests/vocab_eog_test.cpp)
    target_compile_features(llamadart_vocab_eog_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_vocab_eog_test PRIVATE
        src
        third_party/llama.cpp/include
        third_party/llama.cpp/ggml/include
    )
    add_test(NAME llamadart_vocab_eog_test COMMAND llamadart_vocab_eog_test)

    add_executable(llamadart_vulkan_device_info_test
        tests/vulkan_device_info_test.cpp)
    target_compile_features(llamadart_vulkan_device_info_test PRIVATE cxx_std_17)
    target_link_libraries(llamadart_vulkan_device_info_test PRIVATE
        llamadart_lib)
    target_include_directories(llamadart_vulkan_device_info_test SYSTEM PRIVATE
        "${LLAMADART_VULKAN_HEADERS_INCLUDE}")
    target_include_directories(llamadart_vulkan_device_info_test PRIVATE src)
    add_test(NAME llamadart_vulkan_device_info_test
        COMMAND llamadart_vulkan_device_info_test)

    add_executable(llamadart_device_memory_test tests/device_memory_test.cpp)
    target_compile_features(llamadart_device_memory_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_device_memory_test PRIVATE src)
    if (WIN32)
        target_link_libraries(llamadart_device_memory_test PRIVATE dxgi)
    endif()
    add_test(NAME llamadart_device_memory_test COMMAND llamadart_device_memory_test)

    add_executable(llamadart_cancel_flag_test tests/cancel_flag_test.cpp)
    target_compile_features(llamadart_cancel_flag_test PRIVATE cxx_std_17)
    target_link_libraries(llamadart_cancel_flag_test PRIVATE
        llamadart_lib ggml Threads::Threads)
    target_include_directories(llamadart_cancel_flag_test PRIVATE
        third_party/llama.cpp/tools/mtmd
        src
    )
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(llamadart_cancel_flag_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
    endif()
    add_test(NAME llamadart_cancel_flag_flag
        COMMAND llamadart_cancel_flag_test flag)

    add_executable(llamadart_file_sha256_test tests/file_sha256_test.cpp)
    target_compile_features(llamadart_file_sha256_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_file_sha256_test PRIVATE LLAMADART_TESTING=1)
    target_include_directories(llamadart_file_sha256_test PRIVATE src)
    target_link_libraries(llamadart_file_sha256_test PRIVATE llamadart_lib Threads::Threads)
    add_test(NAME llamadart_file_sha256_contract COMMAND llamadart_file_sha256_test)
    set_tests_properties(llamadart_file_sha256_contract PROPERTIES TIMEOUT 30)

    add_executable(llamadart_load_path_log_test tests/load_path_log_test.cpp)
    target_compile_features(llamadart_load_path_log_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_load_path_log_test PRIVATE
        src third_party/llama.cpp/include third_party/llama.cpp/tools/mtmd
        third_party/llama.cpp/ggml/include)
    if (APPLE AND LLAMADART_CONSOLIDATE)
        # Configure the loggers in the packaged dylib, not a second
        # force-loaded copy of MTMD in the test executable.
        target_link_libraries(llamadart_load_path_log_test PRIVATE
            "$<TARGET_FILE:llamadart_lib>")
        add_dependencies(llamadart_load_path_log_test llamadart_lib)
        set_target_properties(llamadart_load_path_log_test PROPERTIES
            BUILD_RPATH "$<TARGET_FILE_DIR:llamadart_lib>")
    else()
        target_link_libraries(llamadart_load_path_log_test PRIVATE llamadart_lib ggml-base)
    endif()
    if (GGML_BACKEND_DL AND NOT APPLE)
        target_compile_definitions(llamadart_load_path_log_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        add_dependencies(llamadart_load_path_log_test ggml-cpu)
    endif()
    foreach(scenario model split fit lora mmproj bitmap levels)
        llamadart_add_backend_test(llamadart_load_path_log_${scenario}
            llamadart_load_path_log_test ${scenario})
    endforeach()

    add_executable(llamadart_model_fd_test tests/model_fd_test.cpp)
    target_compile_features(llamadart_model_fd_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_model_fd_test PRIVATE LLAMADART_TESTING=1)
    target_link_libraries(llamadart_model_fd_test PRIVATE llamadart_lib)
    target_include_directories(llamadart_model_fd_test PRIVATE src)
    llamadart_add_backend_test(llamadart_model_fd_contract llamadart_model_fd_test)
    set_tests_properties(llamadart_model_fd_contract PROPERTIES TIMEOUT 30)

    add_executable(llamadart_threadpool_test tests/threadpool_test.cpp)
    target_compile_features(llamadart_threadpool_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_threadpool_test PRIVATE
        LLAMADART_TESTING=1
        LLAMADART_TEST_OPENMP=$<BOOL:${GGML_OPENMP_ENABLED}>)
    target_link_libraries(llamadart_threadpool_test PRIVATE
        llamadart_lib Threads::Threads)
    target_include_directories(llamadart_threadpool_test PRIVATE src)

    add_executable(llamadart_exit_teardown_test tests/exit_teardown_test.cpp)
    target_compile_features(llamadart_exit_teardown_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_exit_teardown_test PRIVATE
        LLAMADART_TESTING=1
        LLAMADART_HAS_REASONING_BUDGET_MULTI=$<BOOL:${LLAMADART_HAS_REASONING_BUDGET_MULTI}>
        LLAMADART_MTMD_HAS_LFM3A_GEN=$<BOOL:${LLAMADART_MTMD_HAS_LFM3A_GEN}>
        LLAMADART_MTMD_HAS_VOXCPM2=$<BOOL:${LLAMADART_MTMD_HAS_VOXCPM2}>
        LLAMADART_MTMD_HAS_KOKORO=$<BOOL:${LLAMADART_MTMD_HAS_KOKORO}>
        LLAMADART_MTMD_HAS_CHATTERBOX=$<BOOL:${LLAMADART_MTMD_HAS_CHATTERBOX}>
        LLAMADART_MTMD_HAS_GEN_VOICES=$<BOOL:${LLAMADART_MTMD_HAS_GEN_VOICES}>
        LLAMADART_SPECULATIVE_HAS_COMMON_BATCH=$<BOOL:${LLAMADART_SPECULATIVE_HAS_COMMON_BATCH}>
        LLAMADART_SPECULATIVE_HAS_BATCH_STATE=$<BOOL:${LLAMADART_SPECULATIVE_HAS_BATCH_STATE}>
        LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH=$<BOOL:${LLAMADART_SPECULATIVE_HAS_NEXTN_WIDTH}>
        LLAMADART_CONTEXT_HAS_MOE_CACHE=$<BOOL:${LLAMADART_CONTEXT_HAS_MOE_CACHE}>
        LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE=$<BOOL:${LLAMADART_CONTEXT_HAS_MOE_HOST_CACHE}>)
    target_link_libraries(llamadart_exit_teardown_test PRIVATE
        llamadart_lib Threads::Threads)
    target_include_directories(llamadart_exit_teardown_test PRIVATE
        third_party/llama.cpp/tools/mtmd
        third_party/llama.cpp/ggml/src
        src
    )
    foreach(scenario process-type dispose order repeat in-flight nested settle timeout
            default-wait default-timeout asr-step-wait
            idle-wait own-call blocked exit exit-in-flight
            free-in-flight free-timeout barrier-free barrier-free-idle
            eog-after-teardown tts-context-info-after-teardown
            decision-label-count-after-teardown decision-label-after-teardown
            decision-span-limit-after-teardown decision-span-score-after-teardown)
        add_test(NAME llamadart_exit_teardown_${scenario}
            COMMAND llamadart_exit_teardown_test ${scenario})
    endforeach()
    llamadart_add_backend_test(llamadart_exit_teardown_late-static
        llamadart_exit_teardown_test late-static)
    find_program(LLAMADART_TEST_FFMPEG ffmpeg)
    find_program(LLAMADART_TEST_FFPROBE ffprobe)
    if (LLAMADART_VIDEO_SUBPROCESS AND LLAMADART_TEST_FFMPEG AND LLAMADART_TEST_FFPROBE)
        llamadart_add_backend_test(llamadart_exit_teardown_barrier-bitmap-video
            llamadart_exit_teardown_test barrier-bitmap-video)
        set_tests_properties(llamadart_exit_teardown_barrier-bitmap-video
            PROPERTIES TIMEOUT 30)
    endif()
    # A grammar sampler needs a vocabulary, which loads without a backend, so
    # this scenario runs on every platform. The test writes the model.
    set(exit_teardown_vocabulary_model
        "${CMAKE_CURRENT_BINARY_DIR}/exit_teardown_test_vocabulary_model.gguf")
    add_test(NAME llamadart_exit_teardown_make-vocabulary-model
        COMMAND llamadart_exit_teardown_test make-vocabulary-model
            "${exit_teardown_vocabulary_model}")
    set_tests_properties(llamadart_exit_teardown_make-vocabulary-model
        PROPERTIES FIXTURES_SETUP llamadart_exit_teardown_vocabulary_model)
    foreach(tool ffmpeg ffprobe)
        add_executable(llamadart_fake_${tool} tests/fake_ffmpeg.c)
        set_target_properties(llamadart_fake_${tool} PROPERTIES
            OUTPUT_NAME "${tool}" RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/video-fake")
    endforeach()
    if (LLAMADART_VIDEO_SUBPROCESS)
        add_executable(llamadart_video_process_test tests/video_process_test.cpp)
        target_include_directories(llamadart_video_process_test PRIVATE src)
        target_compile_definitions(llamadart_video_process_test PRIVATE
            LLAMADART_VIDEO_SUBPROCESS=1 LLAMADART_TESTING=1)
        target_link_libraries(llamadart_video_process_test PRIVATE Threads::Threads)
        add_dependencies(llamadart_video_process_test llamadart_fake_ffmpeg llamadart_fake_ffprobe)
        set(video_process_scenarios cancel_flag session_cancel teardown stall
            probe_stall stderr_flood partial_frame missing)
        if (WIN32)
            target_link_libraries(llamadart_video_process_test PRIVATE advapi32)
            list(APPEND video_process_scenarios buffer_staging buffer_unicode buffer_long
                stage_retry stage_acl stage_write_cancel stage_disk_full)
        else()
            list(APPEND video_process_scenarios orphan already_reaped sigpipe retry_reap close_fds blocked_feed)
        endif()
        foreach(scenario IN LISTS video_process_scenarios)
            add_test(NAME llamadart_video_process_${scenario}
                COMMAND llamadart_video_process_test ${scenario}
                "${CMAKE_CURRENT_BINARY_DIR}/video-tests/process_${scenario}"
                $<TARGET_FILE:llamadart_fake_ffmpeg> $<TARGET_FILE:llamadart_fake_ffprobe>)
            set_tests_properties(llamadart_video_process_${scenario} PROPERTIES TIMEOUT 30)
        endforeach()

        # Keep the upstream decoder available as a parity reference in this test.
        add_executable(llamadart_video_api_test tests/video_api_test.cpp
            third_party/llama.cpp/tools/mtmd/mtmd-helper-video-ffmpeg.cpp)
        target_include_directories(llamadart_video_api_test PRIVATE
            src third_party/llama.cpp/tools/mtmd)
        target_compile_definitions(llamadart_video_api_test PRIVATE
            LLAMADART_VIDEO_SUBPROCESS=1 LLAMADART_TESTING=1 MTMD_VIDEO)
        target_link_libraries(llamadart_video_api_test PRIVATE
            llamadart_lib Threads::Threads vendor::sheredom)
        if (WIN32)
            target_link_libraries(llamadart_video_api_test PRIVATE advapi32)
        endif()
        if (GGML_BACKEND_DL)
            target_compile_definitions(llamadart_video_api_test PRIVATE
                LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
            add_dependencies(llamadart_video_api_test ggml-cpu)
        endif()
        add_dependencies(llamadart_video_api_test llamadart_fake_ffmpeg
            llamadart_fake_ffprobe llamadart_exit_teardown_test)
        set(video_api_scenarios api_audio api_audio_cancel api_cancel_open api_cancel_step
            api_limits api_partial_frame api_locale api_probe_crlf api_open_guards api_bitmap_guards
            api_audio_cap api_argv_parity)
        if (LLAMADART_TEST_FFMPEG AND LLAMADART_TEST_FFPROBE)
            if (WIN32)
                add_test(NAME llamadart_video_process_buffer_real
                    COMMAND llamadart_video_process_test buffer_real
                    "${CMAKE_CURRENT_BINARY_DIR}/video-tests/process_buffer_real"
                    "${LLAMADART_TEST_FFMPEG}" "${LLAMADART_TEST_FFPROBE}")
                set_tests_properties(llamadart_video_process_buffer_real PROPERTIES
                    TIMEOUT 60 RUN_SERIAL TRUE)
            endif()
            set(video_tokenize_model "${CMAKE_CURRENT_BINARY_DIR}/video-tokenize.gguf")
            add_test(NAME llamadart_video_make-vocabulary-model
                COMMAND llamadart_exit_teardown_test make-video-vocabulary-model "${video_tokenize_model}")
            set_tests_properties(llamadart_video_make-vocabulary-model PROPERTIES
                FIXTURES_SETUP llamadart_video_vocabulary_model TIMEOUT 30)
            list(APPEND video_api_scenarios api_buffer_real api_tokenize process_path_forms api_parity)
        endif()
        set(webp_scenarios webp_missing webp_non_image webp_one_frame
            webp_probe_stall webp_frame_stall webp_total_deadline
            webp_probe_teardown webp_frame_teardown webp_dimensions webp_final_deadline)
        if (WIN32)
            list(APPEND webp_scenarios webp_stage_retry)
        else()
            list(APPEND webp_scenarios bitmap_fifo_exit)
        endif()
        if (CMAKE_SYSTEM_NAME STREQUAL "Darwin")
            list(APPEND webp_scenarios webp_exit)
        endif()
        if (LLAMADART_TEST_FFMPEG AND LLAMADART_TEST_FFPROBE)
            list(APPEND webp_scenarios webp_real)
        endif()
        foreach(scenario IN LISTS webp_scenarios)
            llamadart_add_backend_test(llamadart_video_${scenario} llamadart_video_api_test
                ${scenario} "${CMAKE_CURRENT_BINARY_DIR}/video-tests/${scenario}"
                $<TARGET_FILE_DIR:llamadart_fake_ffmpeg> unused)
            if (scenario STREQUAL "webp_stage_retry")
                set_tests_properties(llamadart_video_${scenario} PROPERTIES TIMEOUT 60)
            else()
                set_tests_properties(llamadart_video_${scenario} PROPERTIES TIMEOUT 17)
            endif()
        endforeach()
        set(video_exit_scenarios video-step video-idle)
        if (CMAKE_SYSTEM_NAME STREQUAL "Darwin")
            list(APPEND video_exit_scenarios video-exit)
        endif()
        foreach(scenario IN LISTS video_api_scenarios video_exit_scenarios)
            if (scenario IN_LIST video_exit_scenarios)
                set(name llamadart_exit_teardown_${scenario})
            else()
                set(name llamadart_video_${scenario})
            endif()
            set(video_model "${exit_teardown_vocabulary_model}")
            set(video_fixture llamadart_exit_teardown_vocabulary_model)
            if (scenario STREQUAL "api_tokenize")
                set(video_model "${video_tokenize_model}")
                set(video_fixture llamadart_video_vocabulary_model)
            endif()
            llamadart_add_backend_test(${name} llamadart_video_api_test ${scenario}
                "${CMAKE_CURRENT_BINARY_DIR}/video-tests/${scenario}"
                $<TARGET_FILE_DIR:llamadart_fake_ffmpeg> "${video_model}")
            set_tests_properties(${name} PROPERTIES
                FIXTURES_REQUIRED ${video_fixture} TIMEOUT 45)
            if (WIN32 AND scenario STREQUAL "api_buffer_real")
                set_tests_properties(${name} PROPERTIES RUN_SERIAL TRUE)
            endif()
        endforeach()
        add_custom_target(llamadart_video_tests
            DEPENDS llamadart_video_process_test llamadart_video_api_test)
    else()
        add_executable(llamadart_video_unsupported_test tests/video_unsupported_test.cpp)
        target_link_libraries(llamadart_video_unsupported_test PRIVATE llamadart_lib)
        target_include_directories(llamadart_video_unsupported_test PRIVATE src)
        add_dependencies(llamadart_video_unsupported_test llamadart_fake_ffmpeg llamadart_fake_ffprobe)
        add_test(NAME llamadart_video_process_unsupported
            COMMAND llamadart_video_unsupported_test
                "${CMAKE_CURRENT_BINARY_DIR}/video-tests/unsupported"
                $<TARGET_FILE_DIR:llamadart_fake_ffmpeg>)
        add_custom_target(llamadart_video_tests DEPENDS llamadart_video_unsupported_test)
    endif()
    set(exit_teardown_diffusion_model
        "${CMAKE_CURRENT_BINARY_DIR}/exit_teardown_test_diffusion_model.gguf")
    add_test(NAME llamadart_diffusion_make-model
        COMMAND llamadart_exit_teardown_test make-diffusion-model
            "${exit_teardown_diffusion_model}")
    set_tests_properties(llamadart_diffusion_make-model
        PROPERTIES FIXTURES_SETUP llamadart_exit_teardown_diffusion_model)
    foreach(scenario session session-untracked step-wait)
        llamadart_add_backend_test(llamadart_diffusion_exit_${scenario}
            llamadart_exit_teardown_test model-diffusion-${scenario}
                "${exit_teardown_diffusion_model}")
        set_tests_properties(llamadart_diffusion_exit_${scenario} PROPERTIES
            FIXTURES_REQUIRED llamadart_exit_teardown_diffusion_model TIMEOUT 30)
    endforeach()
    llamadart_add_backend_test(llamadart_asr_stream_mrope_refusal
        llamadart_exit_teardown_test model-asr-mrope-refusal
            "${exit_teardown_vocabulary_model}")
    set_tests_properties(llamadart_asr_stream_mrope_refusal PROPERTIES
        FIXTURES_REQUIRED llamadart_exit_teardown_vocabulary_model TIMEOUT 30)
    llamadart_add_backend_test(llamadart_asr_stream_context_size
        llamadart_exit_teardown_test model-asr-context-size
            "${exit_teardown_vocabulary_model}")
    set_tests_properties(llamadart_asr_stream_context_size PROPERTIES
        FIXTURES_REQUIRED llamadart_exit_teardown_vocabulary_model TIMEOUT 30)
    llamadart_add_backend_test(llamadart_asr_stream_step_sync
        llamadart_exit_teardown_test model-asr-step-sync
            "${exit_teardown_vocabulary_model}")
    set_tests_properties(llamadart_asr_stream_step_sync PROPERTIES
        FIXTURES_REQUIRED llamadart_exit_teardown_vocabulary_model TIMEOUT 30)
    llamadart_add_backend_test(llamadart_asr_stream_step_exception_teardown
        llamadart_exit_teardown_test model-asr-step-exception-teardown
            "${exit_teardown_vocabulary_model}")
    set_tests_properties(llamadart_asr_stream_step_exception_teardown PROPERTIES
        FIXTURES_REQUIRED llamadart_exit_teardown_vocabulary_model TIMEOUT 30)

    add_executable(llamadart_grammar_top_k_test tests/grammar_top_k_test.cpp)
    target_compile_features(llamadart_grammar_top_k_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_grammar_top_k_test PRIVATE LLAMADART_TESTING=1)
    target_include_directories(llamadart_grammar_top_k_test PRIVATE src)
    target_link_libraries(llamadart_grammar_top_k_test PRIVATE llamadart_lib)
    add_executable(llamadart_grammar_top_k_p_test tests/grammar_top_k_p_test.cpp)
    target_compile_features(llamadart_grammar_top_k_p_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_grammar_top_k_p_test PRIVATE LLAMADART_TESTING=1)
    target_include_directories(llamadart_grammar_top_k_p_test PRIVATE src)
    target_link_libraries(llamadart_grammar_top_k_p_test PRIVATE llamadart_lib)
    set(grammar_top_k_model "${CMAKE_CURRENT_BINARY_DIR}/grammar_top_k_model.gguf")
    add_test(NAME llamadart_grammar_top_k_make-model
        COMMAND llamadart_exit_teardown_test make-grammar-top-k-model "${grammar_top_k_model}")
    set_tests_properties(llamadart_grammar_top_k_make-model
        PROPERTIES FIXTURES_SETUP llamadart_grammar_top_k_model TIMEOUT 30)
    llamadart_add_backend_test(llamadart_grammar_top_k_test
        llamadart_grammar_top_k_test "${grammar_top_k_model}")
    set_tests_properties(llamadart_grammar_top_k_test
        PROPERTIES FIXTURES_REQUIRED llamadart_grammar_top_k_model TIMEOUT 30)
    llamadart_add_backend_test(llamadart_grammar_top_k_p_test
        llamadart_grammar_top_k_p_test "${grammar_top_k_model}")
    set_tests_properties(llamadart_grammar_top_k_p_test
        PROPERTIES FIXTURES_REQUIRED llamadart_grammar_top_k_model TIMEOUT 60)

    if (APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
        llamadart_add_backend_test(llamadart_owner_model_test
            llamadart_owner_api_test "${exit_teardown_vocabulary_model}")
        set_tests_properties(llamadart_owner_model_test PROPERTIES
            FIXTURES_REQUIRED llamadart_exit_teardown_vocabulary_model TIMEOUT 30)
        foreach(scenario creator-ancestor creator-pending)
            llamadart_add_backend_test(llamadart_owner_reentrant_${scenario}
                llamadart_owner_reentrancy_test ${scenario} "${exit_teardown_vocabulary_model}")
            set_tests_properties(llamadart_owner_reentrant_${scenario} PROPERTIES
                FIXTURES_REQUIRED llamadart_exit_teardown_vocabulary_model TIMEOUT 30)
        endforeach()
    endif()
    if (APPLE)
        set(reasoning_budget_exit_scenarios reasoning-budget-exit-wait)
        if (LLAMADART_HAS_REASONING_BUDGET_MULTI)
            list(APPEND reasoning_budget_exit_scenarios reasoning-budget-multi-exit-wait)
        endif()
        foreach(scenario IN LISTS reasoning_budget_exit_scenarios)
            llamadart_add_backend_test(llamadart_exit_teardown_${scenario}
                llamadart_exit_teardown_test ${scenario} "${exit_teardown_vocabulary_model}")
            set_tests_properties(llamadart_exit_teardown_${scenario} PROPERTIES
                FIXTURES_REQUIRED llamadart_exit_teardown_vocabulary_model TIMEOUT 30)
        endforeach()
    endif()
    llamadart_add_backend_test(llamadart_exit_teardown_barrier-grammar
        llamadart_exit_teardown_test barrier-grammar
            "${exit_teardown_vocabulary_model}")
    set_tests_properties(llamadart_exit_teardown_barrier-grammar PROPERTIES
        FIXTURES_REQUIRED llamadart_exit_teardown_vocabulary_model)
    foreach(scenario barrier-dry-wait barrier-dry-wait-late)
        llamadart_add_backend_test(llamadart_exit_teardown_${scenario}
            llamadart_exit_teardown_test ${scenario}
                "${exit_teardown_vocabulary_model}")
        set_tests_properties(llamadart_exit_teardown_${scenario} PROPERTIES
            FIXTURES_REQUIRED llamadart_exit_teardown_vocabulary_model TIMEOUT 30)
    endforeach()
    set(exit_teardown_eog_model
        "${CMAKE_CURRENT_BINARY_DIR}/exit_teardown_test_eog_model.gguf")
    add_test(NAME llamadart_exit_teardown_make-eog-model
        COMMAND llamadart_exit_teardown_test make-eog-model
            "${exit_teardown_eog_model}")
    set_tests_properties(llamadart_exit_teardown_make-eog-model
        PROPERTIES FIXTURES_SETUP llamadart_exit_teardown_eog_model)
    foreach(scenario model-eog-tokens model-eog-teardown-wait model-eog-barrier)
        llamadart_add_backend_test(llamadart_exit_teardown_${scenario}
            llamadart_exit_teardown_test ${scenario}
                "${exit_teardown_eog_model}")
        set_tests_properties(llamadart_exit_teardown_${scenario} PROPERTIES
            FIXTURES_REQUIRED llamadart_exit_teardown_eog_model TIMEOUT 30)
    endforeach()
    if (LLAMADART_HAS_REASONING_BUDGET_MULTI)
        llamadart_add_backend_test(llamadart_exit_teardown_reasoning-budget
            llamadart_exit_teardown_test reasoning-budget
                "${exit_teardown_vocabulary_model}")
        set_tests_properties(llamadart_exit_teardown_reasoning-budget PROPERTIES
            FIXTURES_REQUIRED llamadart_exit_teardown_vocabulary_model TIMEOUT 30)
    endif()
    # Apple automatic teardown and Linux retained statics are exercised
    # with CPU models. They use a model the test writes itself unless one is
    # given. On Linux the backends are modules, of which the test loads the
    # CPU one.
    set(LLAMADART_EXIT_TEARDOWN_TEST_MODEL "" CACHE FILEPATH
        "GGUF model for the exit teardown tests instead of the generated one")
    set(LLAMADART_EXIT_TEARDOWN_TEST_MMPROJ "" CACHE FILEPATH
        "GGUF multimodal projector of that model for the mtmd exit teardown tests")
    set(LLAMADART_EXIT_TEARDOWN_GPU_MODULE "" CACHE FILEPATH
        "Linux Vulkan or CUDA module for the hardware exit teardown tests")
    if (GGML_BACKEND_DL)
        target_compile_definitions(llamadart_exit_teardown_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        add_dependencies(llamadart_exit_teardown_test ggml-cpu)
    endif()
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(llamadart_owner_api_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        target_compile_definitions(llamadart_owner_reentrancy_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        target_compile_definitions(llamadart_speculative_api_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        target_compile_definitions(llamadart_model_fd_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
        target_compile_definitions(llamadart_threadpool_test PRIVATE
            LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
    endif()
    if (APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(llamadart_gpu_device_query_test tests/gpu_device_query_test.cpp)
        target_compile_features(llamadart_gpu_device_query_test PRIVATE cxx_std_17)
        target_compile_options(llamadart_gpu_device_query_test PRIVATE -UNDEBUG)
        target_compile_definitions(llamadart_gpu_device_query_test PRIVATE LLAMADART_TESTING=1)
        target_include_directories(llamadart_gpu_device_query_test PRIVATE
            src third_party/llama.cpp/ggml/src)
        target_link_libraries(llamadart_gpu_device_query_test PRIVATE
            llamadart_lib Threads::Threads)
        llamadart_add_backend_test(llamadart_gpu_device_query_registry
            llamadart_gpu_device_query_test registry)
        set_tests_properties(llamadart_gpu_device_query_registry PROPERTIES TIMEOUT 30)
        if (APPLE AND TARGET ggml-metal)
            foreach(scenario metal exit-metal)
                llamadart_add_backend_test(llamadart_gpu_device_query_${scenario}
                    llamadart_gpu_device_query_test ${scenario})
                set_tests_properties(llamadart_gpu_device_query_${scenario} PROPERTIES TIMEOUT 60)
            endforeach()
        endif()
        llamadart_add_backend_test(llamadart_exit_teardown_graph
            llamadart_exit_teardown_test graph)
        set(exit_teardown_synthetic_model
            "${CMAKE_CURRENT_BINARY_DIR}/exit_teardown_test_model.gguf")
        set(exit_teardown_model "${LLAMADART_EXIT_TEARDOWN_TEST_MODEL}")
        if (NOT exit_teardown_model)
            set(exit_teardown_model "${exit_teardown_synthetic_model}")
        endif()
        add_test(NAME llamadart_exit_teardown_make-model
            COMMAND llamadart_exit_teardown_test make-model
                "${exit_teardown_synthetic_model}")
        set_tests_properties(llamadart_exit_teardown_make-model PROPERTIES
            FIXTURES_SETUP llamadart_exit_teardown_model)
        add_executable(llamadart_kv_isolation_test tests/kv_isolation_test.cpp)
        target_compile_features(llamadart_kv_isolation_test PRIVATE cxx_std_17)
        target_link_libraries(llamadart_kv_isolation_test PRIVATE llamadart_lib)
        add_dependencies(llamadart_kv_isolation_test llamadart_exit_teardown_test)
        if (GGML_BACKEND_DL)
            target_compile_definitions(llamadart_kv_isolation_test PRIVATE
                LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
            add_dependencies(llamadart_kv_isolation_test ggml-cpu)
        endif()
        llamadart_add_backend_test(llamadart_kv_isolation_default
            "${CMAKE_COMMAND}" -E env --unset=LLAMA_KV_ROWS_DISABLE
                "$<TARGET_FILE:llamadart_kv_isolation_test>" "${exit_teardown_synthetic_model}")
        llamadart_add_backend_test(llamadart_kv_isolation_dense
            llamadart_kv_isolation_test "${exit_teardown_synthetic_model}")
        set_tests_properties(llamadart_kv_isolation_default llamadart_kv_isolation_dense
            PROPERTIES FIXTURES_REQUIRED llamadart_exit_teardown_model TIMEOUT 60)
        set_tests_properties(llamadart_kv_isolation_dense PROPERTIES
            ENVIRONMENT "LLAMA_KV_ROWS_DISABLE=1")
        foreach(scenario attach-equal attach-unequal disposable contract owner
                teardown untrack device-list)
            llamadart_add_backend_test(llamadart_threadpool_${scenario}
                llamadart_threadpool_test ${scenario}
                    "${exit_teardown_model}")
            set_tests_properties(llamadart_threadpool_${scenario} PROPERTIES
                FIXTURES_REQUIRED llamadart_exit_teardown_model TIMEOUT 120)
        endforeach()
        if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND GGML_OPENMP_ENABLED
                AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            execute_process(
                COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=liblsan.so
                OUTPUT_VARIABLE llamadart_lsan
                OUTPUT_STRIP_TRAILING_WHITESPACE)
            if (EXISTS "${llamadart_lsan}")
                # Standalone LSan intercepts allocations in the same OpenMP build.
                add_test(NAME llamadart_threadpool_lsan
                    COMMAND "${CMAKE_COMMAND}" -E env
                        "LD_PRELOAD=${llamadart_lsan}"
                        "LSAN_OPTIONS=exitcode=23:print_suppressions=0"
                        "$<TARGET_FILE:llamadart_threadpool_test>" attach-unequal
                        "${exit_teardown_model}")
                set_tests_properties(llamadart_threadpool_lsan PROPERTIES
                    FIXTURES_REQUIRED llamadart_exit_teardown_model TIMEOUT 120)
            endif()
        endif()
        llamadart_add_backend_test(llamadart_model_fd_model
            llamadart_model_fd_test "${exit_teardown_model}")
        set_tests_properties(llamadart_model_fd_model PROPERTIES
            FIXTURES_REQUIRED llamadart_exit_teardown_model TIMEOUT 60)
        llamadart_add_backend_test(llamadart_model_fd_teardown
            llamadart_model_fd_test teardown "${exit_teardown_model}")
        set_tests_properties(llamadart_model_fd_teardown PROPERTIES
            FIXTURES_REQUIRED llamadart_exit_teardown_model TIMEOUT 60)
        foreach(scenario model-idle model-dispose model-sync model-wrappers
                model-session-load-log model-session-save-log
                model-order model-session model-session-untracked model-embedding-toggle
                model-freed model-decode-wait model-mtmd-wait model-decode
                model-late-load model-load model-load-wait model-fit-wait
                model-free-in-flight
                model-tts-get-output-info-wait model-tts-read-pcm-wait)
            llamadart_add_backend_test(llamadart_exit_teardown_${scenario}
                llamadart_exit_teardown_test ${scenario}
                    "${exit_teardown_model}")
            set_tests_properties(llamadart_exit_teardown_${scenario} PROPERTIES
                FIXTURES_REQUIRED llamadart_exit_teardown_model)
        endforeach()
        foreach(scenario model-process model-process-wait model-process-barrier)
            llamadart_add_backend_test(llamadart_exit_teardown_${scenario}
                llamadart_exit_teardown_test ${scenario} "${exit_teardown_model}")
            set_tests_properties(llamadart_exit_teardown_${scenario} PROPERTIES
                FIXTURES_REQUIRED llamadart_exit_teardown_model TIMEOUT 30)
        endforeach()
        foreach(scenario model-asr-embedding-parity model-decode-null-token-embeddings)
            llamadart_add_backend_test(llamadart_exit_teardown_${scenario}
                llamadart_exit_teardown_test ${scenario}
                    "${exit_teardown_synthetic_model}")
            set_tests_properties(llamadart_exit_teardown_${scenario} PROPERTIES
                FIXTURES_REQUIRED llamadart_exit_teardown_model TIMEOUT 30)
        endforeach()
        # Linux preserves host callbacks and libc flushing. Live-worker raw
        # exit cases are diagnostic CPU controls, not the host contract.
        if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
            foreach(scenario exit-late-calls exit-status)
                add_test(NAME llamadart_exit_teardown_${scenario}
                    COMMAND llamadart_exit_teardown_test ${scenario})
            endforeach()
            set_tests_properties(llamadart_exit_teardown_exit-status PROPERTIES TIMEOUT 10)
            include(CheckCXXSymbolExists)
            check_cxx_symbol_exists(__GLIBC__ "features.h" LLAMADART_TEST_GLIBC)
            if (LLAMADART_TEST_GLIBC)
                add_test(NAME llamadart_gpu_device_query_exit-linux
                    COMMAND llamadart_gpu_device_query_test exit-linux)
                set_tests_properties(llamadart_gpu_device_query_exit-linux PROPERTIES TIMEOUT 10)
                add_library(llamadart_exit_test_module MODULE tests/exit_test_module.c)
                target_link_libraries(llamadart_exit_teardown_test PRIVATE ${CMAKE_DL_LIBS})
                foreach(scenario exit-gpu-registers-after-create exit-gpu-wait-is-bounded
                        exit-gpu-own-call exit-gpu-settle exit-gpu-free-during-settle
                        exit-gpu-fork-child
                        exit-no-gpu-not-armed)
                    add_test(NAME llamadart_exit_teardown_${scenario}
                        COMMAND llamadart_exit_teardown_test ${scenario})
                    set_tests_properties(llamadart_exit_teardown_${scenario} PROPERTIES TIMEOUT 10)
                endforeach()
                foreach(scenario exit-gpu-waits-for-call exit-gpu-first-use-after-cpu-evaluations
                        exit-gpu-first-use-gpu-first exit-gpu-first-use-second-context
                        exit-gpu-later-first-use exit-gpu-registers-after-library-load
                        exit-gpu-registers-after-interval exit-gpu-registration-bound
                        exit-gpu-default-devices-waits exit-gpu-cpu-only-not-delayed
                        exit-gpu-cpu-only-under-plain exit-gpu-nested-under-cpu-only-waits
                        exit-gpu-nested-under-cpu-only-refused
                        exit-gpu-host-join)
                    add_test(NAME llamadart_exit_teardown_${scenario}
                        COMMAND llamadart_exit_teardown_test ${scenario}
                            "${exit_teardown_synthetic_model}"
                            "$<TARGET_FILE:llamadart_exit_test_module>")
                    set_tests_properties(llamadart_exit_teardown_${scenario}
                        PROPERTIES FIXTURES_REQUIRED llamadart_exit_teardown_model TIMEOUT 60)
                endforeach()
                foreach(scenario exit-gpu-refuses-new-work exit-gpu-device-uses
                        exit-gpu-sessions-refused exit-gpu-tts-reference)
                    add_test(NAME llamadart_exit_teardown_${scenario}
                        COMMAND llamadart_exit_teardown_test ${scenario}
                            "${exit_teardown_vocabulary_model}")
                    set_tests_properties(llamadart_exit_teardown_${scenario} PROPERTIES
                        FIXTURES_REQUIRED llamadart_exit_teardown_vocabulary_model TIMEOUT 30)
                endforeach()
                add_dependencies(llamadart_exit_teardown_test llamadart_exit_test_module)
                if (LLAMADART_EXIT_TEARDOWN_GPU_MODULE AND LLAMADART_EXIT_TEARDOWN_TEST_MODEL)
                    foreach(scenario gpu-exit-decoding gpu-exit-decoding-cpu-layers
                            gpu-exit-decoding-cpu-devices gpu-exit-first-decode gpu-exit-idle)
                        add_test(NAME llamadart_exit_teardown_${scenario}
                            COMMAND llamadart_exit_teardown_test ${scenario}
                                "${LLAMADART_EXIT_TEARDOWN_TEST_MODEL}"
                                "${LLAMADART_EXIT_TEARDOWN_GPU_MODULE}")
                        set_tests_properties(llamadart_exit_teardown_${scenario} PROPERTIES TIMEOUT 20)
                    endforeach()
                    foreach(delay 300 900)
                        add_test(NAME llamadart_exit_teardown_gpu-exit-loading-${delay}
                            COMMAND llamadart_exit_teardown_test gpu-exit-loading
                                "${LLAMADART_EXIT_TEARDOWN_TEST_MODEL}"
                                "${LLAMADART_EXIT_TEARDOWN_GPU_MODULE}" ${delay})
                        set_tests_properties(llamadart_exit_teardown_gpu-exit-loading-${delay}
                            PROPERTIES TIMEOUT 20)
                    endforeach()
                endif()
            endif()
            foreach(scenario model-unguarded-decode model-exit-idle
                    model-exit-join-idle model-exit-join-generating)
                llamadart_add_backend_test(llamadart_exit_teardown_${scenario}
                    llamadart_exit_teardown_test ${scenario}
                        "${exit_teardown_model}")
                set_tests_properties(llamadart_exit_teardown_${scenario}
                    PROPERTIES
                    FIXTURES_REQUIRED llamadart_exit_teardown_model)
            endforeach()
        endif()
        if (LLAMADART_EXIT_TEARDOWN_TEST_MODEL)
            llamadart_add_backend_test(llamadart_exit_teardown_model-speculative-process
                llamadart_exit_teardown_test model-speculative-process
                    "${LLAMADART_EXIT_TEARDOWN_TEST_MODEL}")
        endif()
        foreach(scenario model-barrier model-sample-accept
                model-nonfinite-selection)
            llamadart_add_backend_test(llamadart_exit_teardown_${scenario}
                llamadart_exit_teardown_test ${scenario}
                    "${exit_teardown_vocabulary_model}")
            set_tests_properties(llamadart_exit_teardown_${scenario}
                PROPERTIES
                FIXTURES_REQUIRED llamadart_exit_teardown_vocabulary_model)
        endforeach()
        set(short_vocabulary_model
            "${CMAKE_CURRENT_BINARY_DIR}/speculative_short_vocabulary_model.gguf")
        add_test(NAME llamadart_exit_teardown_make-short-vocabulary-model
            COMMAND llamadart_exit_teardown_test make-short-vocabulary-model
                "${short_vocabulary_model}")
        set_tests_properties(llamadart_exit_teardown_make-short-vocabulary-model
            PROPERTIES FIXTURES_SETUP llamadart_speculative_short_vocabulary_model)
        llamadart_add_backend_test(llamadart_speculative_draft_bias_short_vocab
            llamadart_speculative_api_test --draft-bias-short-vocab
                "${exit_teardown_vocabulary_model}" "${short_vocabulary_model}")
        set_tests_properties(llamadart_speculative_draft_bias_short_vocab PROPERTIES
            FIXTURES_REQUIRED "llamadart_exit_teardown_vocabulary_model;llamadart_speculative_short_vocabulary_model"
            TIMEOUT 30)
        if (LLAMADART_MTMD_HAS_LFM3A_GEN AND LLAMADART_MTMD_HAS_CHATTERBOX
                AND LLAMADART_MTMD_HAS_GEN_VOICES)
            set(tts_template_model "${CMAKE_CURRENT_BINARY_DIR}/tts_template_model.gguf")
            add_test(NAME llamadart_exit_teardown_make-tts-template-model
                COMMAND llamadart_exit_teardown_test make-tts-template-model "${tts_template_model}")
            set_tests_properties(llamadart_exit_teardown_make-tts-template-model
                PROPERTIES FIXTURES_SETUP llamadart_tts_template_model)
            llamadart_add_backend_test(llamadart_exit_teardown_model-tts-context-info
                llamadart_exit_teardown_test model-tts-context-info
                    "${exit_teardown_vocabulary_model}" "${tts_template_model}")
            set_tests_properties(llamadart_exit_teardown_model-tts-context-info PROPERTIES
                FIXTURES_REQUIRED "llamadart_exit_teardown_vocabulary_model;llamadart_tts_template_model"
                TIMEOUT 30)
        endif()
        llamadart_add_backend_test(llamadart_speculative_draft_bias
            llamadart_speculative_api_test --draft-bias
                "${exit_teardown_eog_model}")
        set_tests_properties(llamadart_speculative_draft_bias PROPERTIES
            FIXTURES_REQUIRED llamadart_exit_teardown_eog_model TIMEOUT 60)
        set(draft_bias_architectures eagle3 dflash dspark)
        if (LLAMADART_SPECULATIVE_HAS_DFLASH2)
            list(APPEND draft_bias_architectures dflash2 lilicorr)
        endif()
        foreach(arch IN LISTS draft_bias_architectures)
            set(draft_fixture "llamadart_speculative_${arch}_model")
            set(draft_model "${CMAKE_CURRENT_BINARY_DIR}/speculative_${arch}.gguf")
            add_test(NAME llamadart_exit_teardown_make-${arch}-draft
                COMMAND llamadart_exit_teardown_test make-speculative-draft
                    "${draft_model}" draft-${arch})
            set_tests_properties(llamadart_exit_teardown_make-${arch}-draft
                PROPERTIES FIXTURES_SETUP "${draft_fixture}")
            llamadart_add_backend_test(llamadart_speculative_${arch}_draft_bias
                llamadart_speculative_api_test --draft-bias-arch draft-${arch}
                    "${exit_teardown_vocabulary_model}" "${draft_model}")
            set_tests_properties(llamadart_speculative_${arch}_draft_bias PROPERTIES
                FIXTURES_REQUIRED "llamadart_exit_teardown_vocabulary_model;${draft_fixture}"
                TIMEOUT 60)
        endforeach()
        llamadart_add_backend_test(llamadart_exit_teardown_model-speculative-draft-bias
            llamadart_exit_teardown_test model-speculative-draft-bias
                "${exit_teardown_eog_model}")
        set_tests_properties(llamadart_exit_teardown_model-speculative-draft-bias
            PROPERTIES FIXTURES_REQUIRED llamadart_exit_teardown_eog_model
            TIMEOUT 60)
        llamadart_add_backend_test(llamadart_speculative_target_preservation
            llamadart_speculative_api_test "${exit_teardown_vocabulary_model}")
        set_tests_properties(llamadart_speculative_target_preservation PROPERTIES
            FIXTURES_REQUIRED llamadart_exit_teardown_vocabulary_model TIMEOUT 30)
        if (LLAMADART_CONTEXT_HAS_MOE_CACHE)
            set(exit_teardown_mtp_model
                "${CMAKE_CURRENT_BINARY_DIR}/exit_teardown_test_mtp_model.gguf")
            add_test(NAME llamadart_exit_teardown_make-mtp-model
                COMMAND llamadart_exit_teardown_test make-mtp-model "${exit_teardown_mtp_model}")
            set_tests_properties(llamadart_exit_teardown_make-mtp-model PROPERTIES
                FIXTURES_SETUP llamadart_exit_teardown_mtp_model)
            foreach(scenario speculative-shared speculative-own)
                llamadart_add_backend_test(llamadart_threadpool_${scenario}
                    llamadart_threadpool_test ${scenario}
                        "${exit_teardown_vocabulary_model}"
                        "${exit_teardown_mtp_model}")
                set_tests_properties(llamadart_threadpool_${scenario} PROPERTIES
                    FIXTURES_REQUIRED
                    "llamadart_exit_teardown_vocabulary_model;llamadart_exit_teardown_mtp_model"
                    TIMEOUT 120)
            endforeach()
            llamadart_add_backend_test(llamadart_owner_mtp_model_test
                llamadart_owner_api_test mtp-model
                    "${exit_teardown_vocabulary_model}" "${exit_teardown_mtp_model}")
            set_tests_properties(llamadart_owner_mtp_model_test PROPERTIES
                FIXTURES_REQUIRED "llamadart_exit_teardown_vocabulary_model;llamadart_exit_teardown_mtp_model"
                TIMEOUT 30)
            llamadart_add_backend_test(llamadart_speculative_mtp_draft_bias
                llamadart_speculative_api_test --draft-bias
                    "${exit_teardown_vocabulary_model}" "${exit_teardown_mtp_model}")
            set_tests_properties(llamadart_speculative_mtp_draft_bias PROPERTIES
                FIXTURES_REQUIRED "llamadart_exit_teardown_vocabulary_model;llamadart_exit_teardown_mtp_model"
                TIMEOUT 60)
            llamadart_add_backend_test(llamadart_speculative_mtp_rollback
                llamadart_speculative_api_test
                    "${exit_teardown_vocabulary_model}" "${exit_teardown_mtp_model}")
            set_tests_properties(llamadart_speculative_mtp_rollback PROPERTIES
                FIXTURES_REQUIRED "llamadart_exit_teardown_vocabulary_model;llamadart_exit_teardown_mtp_model"
                TIMEOUT 30)
            foreach(component target head)
                set(shared_mtp_${component}
                    "${CMAKE_CURRENT_BINARY_DIR}/shared_mtp_${component}.gguf")
                add_test(NAME llamadart_make-shared-mtp-${component}
                    COMMAND llamadart_exit_teardown_test
                        make-shared-mtp-${component} "${shared_mtp_${component}}")
                set_tests_properties(llamadart_make-shared-mtp-${component}
                    PROPERTIES FIXTURES_SETUP llamadart_shared_mtp_${component})
            endforeach()
            llamadart_add_backend_test(llamadart_speculative_shared_mtp_generation
                llamadart_speculative_api_test
                    "${shared_mtp_target}" "${shared_mtp_head}")
            set_tests_properties(llamadart_speculative_shared_mtp_generation PROPERTIES
                FIXTURES_REQUIRED "llamadart_shared_mtp_target;llamadart_shared_mtp_head"
                TIMEOUT 30)
            llamadart_add_backend_test(llamadart_speculative_shared_mtp_draft_bias
                llamadart_speculative_api_test --draft-bias-shared-mtp
                    "${shared_mtp_target}" "${shared_mtp_head}")
            set_tests_properties(llamadart_speculative_shared_mtp_draft_bias PROPERTIES
                FIXTURES_REQUIRED "llamadart_shared_mtp_target;llamadart_shared_mtp_head"
                TIMEOUT 60)
            if (APPLE AND GGML_METAL)
                llamadart_add_backend_test(llamadart_speculative_shared_mtp_metal_draft_bias
                    llamadart_speculative_api_test --draft-bias-shared-mtp
                        "${shared_mtp_target}" "${shared_mtp_head}" --gpu)
                set_tests_properties(llamadart_speculative_shared_mtp_metal_draft_bias
                    PROPERTIES
                    FIXTURES_REQUIRED "llamadart_shared_mtp_target;llamadart_shared_mtp_head"
                    TIMEOUT 300)
            endif()
            foreach(scenario model-speculative-moe-cache model-mtp-moe-cache)
                llamadart_add_backend_test(llamadart_exit_teardown_${scenario}
                    llamadart_exit_teardown_test ${scenario}
                        "${exit_teardown_vocabulary_model}" "${exit_teardown_mtp_model}")
                set_tests_properties(llamadart_exit_teardown_${scenario} PROPERTIES
                    FIXTURES_REQUIRED "llamadart_exit_teardown_vocabulary_model;llamadart_exit_teardown_mtp_model")
            endforeach()
        endif()
        # llama_encode needs an encoder, which the test also writes.
        set(exit_teardown_encoder
            "${CMAKE_CURRENT_BINARY_DIR}/exit_teardown_test_encoder.gguf")
        add_test(NAME llamadart_exit_teardown_make-encoder-model
            COMMAND llamadart_exit_teardown_test make-encoder-model
                "${exit_teardown_encoder}")
        set_tests_properties(llamadart_exit_teardown_make-encoder-model
            PROPERTIES FIXTURES_SETUP llamadart_exit_teardown_encoder)
        llamadart_add_backend_test(llamadart_exit_teardown_model-encode-wait
            llamadart_exit_teardown_test model-encode-wait
                "${exit_teardown_encoder}")
        set_tests_properties(llamadart_exit_teardown_model-encode-wait
            PROPERTIES FIXTURES_REQUIRED llamadart_exit_teardown_encoder)
        add_executable(llamadart_token_batch_parity_test tests/token_batch_parity_test.cpp)
        target_compile_features(llamadart_token_batch_parity_test PRIVATE cxx_std_17)
        target_link_libraries(llamadart_token_batch_parity_test PRIVATE llamadart_lib)
        target_include_directories(llamadart_token_batch_parity_test PRIVATE src)
        add_dependencies(llamadart_token_batch_parity_test llamadart_exit_teardown_test)
        if (GGML_BACKEND_DL)
            target_compile_definitions(llamadart_token_batch_parity_test PRIVATE
                LLAMADART_TEST_CPU_BACKEND="$<TARGET_FILE:ggml-cpu>")
            add_dependencies(llamadart_token_batch_parity_test ggml-cpu)
        endif()
        llamadart_add_backend_test(llamadart_token_batch_parity
            llamadart_token_batch_parity_test
                "${exit_teardown_synthetic_model}" "${exit_teardown_encoder}")
        set_tests_properties(llamadart_token_batch_parity PROPERTIES
            FIXTURES_REQUIRED "llamadart_exit_teardown_model;llamadart_exit_teardown_encoder"
            TIMEOUT 120)
        if (LLAMADART_EXIT_TEARDOWN_TEST_MODEL AND
                LLAMADART_EXIT_TEARDOWN_TEST_MMPROJ)
            foreach(scenario model-mtmd model-order model-freed)
                llamadart_add_backend_test(llamadart_exit_teardown_mmproj_${scenario}
                    llamadart_exit_teardown_test ${scenario}
                        "${exit_teardown_model}"
                        "${LLAMADART_EXIT_TEARDOWN_TEST_MMPROJ}")
            endforeach()
        endif()

        # Live ASR sessions need a model with a text stream and one without.
        set(LLAMADART_ASR_STREAM_TEST_MODEL "" CACHE FILEPATH
            "LFM3-Audio or Voxtral Realtime GGUF for the live ASR exit teardown tests")
        set(LLAMADART_ASR_STREAM_TEST_MMPROJ "" CACHE FILEPATH
            "Matching projector for the live ASR exit teardown tests")
        set(LLAMADART_ASR_STREAM_REFUSED_MODEL "" CACHE FILEPATH
            "Qwen3-ASR GGUF, whose projector has no stream")
        set(LLAMADART_ASR_STREAM_REFUSED_MMPROJ "" CACHE FILEPATH
            "Matching Qwen3-ASR projector")
        if (LLAMADART_ASR_STREAM_TEST_MODEL AND LLAMADART_ASR_STREAM_TEST_MMPROJ)
            foreach(scenario model-asr-stream model-asr-stream-untracked
                    model-asr-stream-owner-close model-asr-stream-capacity-and-reset)
                llamadart_add_backend_test(llamadart_exit_teardown_${scenario}
                    llamadart_exit_teardown_test ${scenario}
                        "${LLAMADART_ASR_STREAM_TEST_MODEL}"
                        "${LLAMADART_ASR_STREAM_TEST_MMPROJ}")
            endforeach()
        endif()
        if (LLAMADART_ASR_STREAM_REFUSED_MODEL AND LLAMADART_ASR_STREAM_REFUSED_MMPROJ)
            llamadart_add_backend_test(llamadart_exit_teardown_model-asr-stream-refused
                llamadart_exit_teardown_test model-asr-stream-refused
                    "${LLAMADART_ASR_STREAM_REFUSED_MODEL}"
                    "${LLAMADART_ASR_STREAM_REFUSED_MMPROJ}")
        endif()

        llamadart_add_backend_test(llamadart_cancel_flag_decode
            llamadart_cancel_flag_test decode "${exit_teardown_model}")
        set_tests_properties(llamadart_cancel_flag_decode PROPERTIES
            FIXTURES_REQUIRED llamadart_exit_teardown_model)
        if (LLAMADART_EXIT_TEARDOWN_TEST_MODEL AND
                LLAMADART_EXIT_TEARDOWN_TEST_MMPROJ)
            foreach(device cpu gpu)
                llamadart_add_backend_test(llamadart_cancel_flag_mtmd-encode-${device}
                    llamadart_cancel_flag_test mtmd-encode
                        "${exit_teardown_model}"
                        "${LLAMADART_EXIT_TEARDOWN_TEST_MMPROJ}" ${device})
            endforeach()
        endif()
    endif()

    # The Linux presets give every binary the run path $ORIGIN, which the
    # bundle needs, while the build tree keeps the llama.cpp libraries in a
    # directory of their own.
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        get_property(llamadart_tests DIRECTORY PROPERTY TESTS)
        set_tests_properties(${llamadart_tests} PROPERTIES
            ENVIRONMENT_MODIFICATION
            "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:llama>;LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:llamadart_lib>")
    endif()

    # Contract assertions must execute against optimized Release libraries too.
    foreach(test_target llamadart_owner_api_test llamadart_owner_reentrancy_test llamadart_speculative_api_test llamadart_tts_api_test
            llamadart_tts_types_test llamadart_tts_stream_test llamadart_asr_stream_api_test llamadart_asr_stream_meter_test
            llamadart_build_identity_test llamadart_upstream_abi_test llamadart_cancel_flag_test
            llamadart_tts_eval_test llamadart_tts_seed_test llamadart_tts_batch_test llamadart_tts_sampler_test
            llamadart_exit_teardown_test llamadart_model_fd_test llamadart_threadpool_test
            llamadart_load_path_log_test
            llamadart_grammar_top_k_test llamadart_grammar_top_k_p_test llamadart_file_sha256_test
            llamadart_mtmd_compat_test
            llamadart_vulkan_device_info_test llamadart_barrier_test llamadart_image_token_limit_test
            llamadart_vocab_eog_test
            llamadart_diffusion_c_api_test llamadart_diffusion_api_test
            llamadart_decision_api_test llamadart_decision_c_api_test
            llamadart_fit_api_test llamadart_auto_fa_kv_layout_test llamadart_device_memory_test llamadart_control_vector_test)
        if (MSVC)
            target_compile_options(${test_target} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${test_target} PRIVATE -UNDEBUG)
        endif()
    endforeach()
endif()

if (LLAMADART_BUILD_KLEIDIAI_TESTS)
    if (NOT TARGET kleidiai OR NOT TARGET ggml-cpu)
        message(FATAL_ERROR "KleidiAI qualification requires upstream standalone kleidiai and ggml-cpu targets")
    endif()
    enable_testing()
    add_executable(llamadart_kleidiai_dispatch_test tests/kleidiai_dispatch_test.cpp)
    target_compile_features(llamadart_kleidiai_dispatch_test PRIVATE cxx_std_17)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_INCLUDES
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/src/ggml-cpu/kleidiai")
    unset(LLAMADART_KLEIDIAI_HAS_KQUANTS CACHE)
    llamadart_probe_declaration(LLAMADART_KLEIDIAI_HAS_KQUANTS
        "#include <kernels.h>
int main() { return sizeof(decltype(ggml_kleidiai_select_kernels_q4_k(CPU_FEATURE_NONE))) == 0; }")
    cmake_pop_check_state()
    target_compile_definitions(llamadart_kleidiai_dispatch_test PRIVATE
        LLAMADART_KLEIDIAI_HAS_KQUANTS=$<BOOL:${LLAMADART_KLEIDIAI_HAS_KQUANTS}>)
    target_include_directories(llamadart_kleidiai_dispatch_test PRIVATE
        third_party/llama.cpp/ggml/include
        third_party/llama.cpp/ggml/src
        third_party/llama.cpp/ggml/src/ggml-cpu/kleidiai)
    set_target_properties(llamadart_kleidiai_dispatch_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    # ggml-cpu is a loadable MODULE on Android. Link its actual file to test
    # the shipped selectors, not a second test-only copy of their source.
    target_link_libraries(llamadart_kleidiai_dispatch_test PRIVATE
        "$<TARGET_FILE:ggml-cpu>" ggml ggml-base)
    add_dependencies(llamadart_kleidiai_dispatch_test ggml-cpu)
    add_test(NAME llamadart_kleidiai_dispatch_test COMMAND llamadart_kleidiai_dispatch_test)

    if (CMAKE_SYSTEM_NAME MATCHES "^(Darwin|Linux)$")
        set(kleidiai_dir ggml/src/ggml-cpu/kleidiai)
        set(kleidiai_host_source ${kleidiai_dir}/kleidiai.cpp)
        set(kleidiai_upstream "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/${kleidiai_dir}")
        if (kleidiai_host_source IN_LIST LLAMADART_LLAMA_CPP_PATCHED_SOURCES)
            set(kleidiai_host_source "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp-patched/${kleidiai_host_source}")
        else()
            set(kleidiai_host_source "${kleidiai_upstream}/kleidiai.cpp")
        endif()
        add_executable(llamadart_kleidiai_tensor_g6_default_test tests/kleidiai_tensor_g6_default_test.cpp)
        target_compile_features(llamadart_kleidiai_tensor_g6_default_test PRIVATE cxx_std_17)
        target_compile_definitions(llamadart_kleidiai_tensor_g6_default_test PRIVATE
            LLAMADART_TEST_ANDROID_SYSPROP=1
            "LLAMADART_KLEIDIAI_HOST_SOURCE=\"${kleidiai_host_source}\"")
        target_include_directories(llamadart_kleidiai_tensor_g6_default_test PRIVATE
            tests/fixtures/android_sysprop
            third_party/llama.cpp/ggml/src
            third_party/llama.cpp/ggml/src/ggml-cpu
            "${kleidiai_upstream}")
        target_compile_options(llamadart_kleidiai_tensor_g6_default_test PRIVATE -UNDEBUG)
        set_target_properties(llamadart_kleidiai_tensor_g6_default_test PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
        target_link_libraries(llamadart_kleidiai_tensor_g6_default_test PRIVATE
            "$<TARGET_FILE:ggml-cpu>" kleidiai ggml ggml-base)
        add_dependencies(llamadart_kleidiai_tensor_g6_default_test ggml-cpu)
        add_test(NAME llamadart_kleidiai_tensor_g6_default_test COMMAND llamadart_kleidiai_tensor_g6_default_test)
    endif()
endif()

function(llamadart_configure_smoke_backend target)
    if (GGML_BACKEND_DL AND TARGET ggml-cpu)
        target_compile_definitions(${target} PRIVATE
            LLAMADART_SMOKE_BACKEND_DIR="$<TARGET_FILE_DIR:ggml-cpu>")
        add_dependencies(${target} ggml-cpu)
    endif()
endfunction()

if (LLAMADART_BUILD_TTS_SMOKE)
    add_executable(llamadart_tts_smoke tools/tts_smoke.cpp)
    llamadart_configure_smoke_backend(llamadart_tts_smoke)
    target_compile_features(llamadart_tts_smoke PRIVATE cxx_std_17)
    target_link_libraries(llamadart_tts_smoke PRIVATE llamadart_lib)
    target_include_directories(llamadart_tts_smoke PRIVATE
        third_party/llama.cpp/include
        third_party/llama.cpp/tools/mtmd
        src
    )

    add_executable(llamadart_tts_lfm3_smoke tools/tts_lfm3_smoke.cpp)
    llamadart_configure_smoke_backend(llamadart_tts_lfm3_smoke)
    target_compile_features(llamadart_tts_lfm3_smoke PRIVATE cxx_std_17)
    target_link_libraries(llamadart_tts_lfm3_smoke PRIVATE llamadart_lib)
    target_include_directories(llamadart_tts_lfm3_smoke PRIVATE
        third_party/llama.cpp/include
        third_party/llama.cpp/tools/mtmd
        src
    )

    add_executable(llamadart_soprano_tts_smoke tools/soprano_tts_smoke.cpp)
    llamadart_configure_smoke_backend(llamadart_soprano_tts_smoke)
    target_compile_features(llamadart_soprano_tts_smoke PRIVATE cxx_std_17)
    target_link_libraries(llamadart_soprano_tts_smoke PRIVATE llamadart_lib)
    target_include_directories(llamadart_soprano_tts_smoke PRIVATE
        third_party/llama.cpp/include
        third_party/llama.cpp/tools/mtmd
        src
    )

    add_executable(llamadart_tts_voice_smoke tools/tts_voice_smoke.cpp)
    llamadart_configure_smoke_backend(llamadart_tts_voice_smoke)
    target_compile_features(llamadart_tts_voice_smoke PRIVATE cxx_std_17)
    target_link_libraries(llamadart_tts_voice_smoke PRIVATE llamadart_lib)
    target_compile_definitions(llamadart_tts_voice_smoke PRIVATE
        LLAMADART_MTMD_HAS_GEN_VOICES=$<BOOL:${LLAMADART_MTMD_HAS_GEN_VOICES}>)
    target_include_directories(llamadart_tts_voice_smoke PRIVATE
        third_party/llama.cpp/include
        third_party/llama.cpp/tools/mtmd
        src
    )

    foreach(family kokoro voxcpm2)
        add_executable(llamadart_tts_${family}_smoke tools/tts_${family}_smoke.cpp)
        llamadart_configure_smoke_backend(llamadart_tts_${family}_smoke)
        target_compile_features(llamadart_tts_${family}_smoke PRIVATE cxx_std_17)
        target_link_libraries(llamadart_tts_${family}_smoke PRIVATE llamadart_lib)
        target_compile_definitions(llamadart_tts_${family}_smoke PRIVATE
            LLAMADART_MTMD_HAS_KOKORO=$<BOOL:${LLAMADART_MTMD_HAS_KOKORO}>
            LLAMADART_MTMD_HAS_VOXCPM2=$<BOOL:${LLAMADART_MTMD_HAS_VOXCPM2}>)
        target_include_directories(llamadart_tts_${family}_smoke PRIVATE
            third_party/llama.cpp/tools/mtmd
            src
        )
    endforeach()

    if (LLAMADART_BUILD_TESTS AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND GGML_BACKEND_DL AND TARGET ggml-cpu)
        add_test(NAME llamadart_tts_lfm3_smoke_backend COMMAND llamadart_tts_lfm3_smoke --check-backend)
        set_tests_properties(llamadart_tts_lfm3_smoke_backend PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            ENVIRONMENT_MODIFICATION
            "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:llama>;LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:llamadart_lib>")
    endif()
endif()

if (LLAMADART_BUILD_ASR_STREAM_SMOKE)
    add_executable(llamadart_asr_stream_smoke tools/asr_stream_smoke.cpp)
    llamadart_configure_smoke_backend(llamadart_asr_stream_smoke)
    target_compile_features(llamadart_asr_stream_smoke PRIVATE cxx_std_17)
    if (LLAMADART_BUILD_TESTS)
        target_compile_definitions(llamadart_asr_stream_smoke PRIVATE LLAMADART_TESTING=1)
    endif()
    target_link_libraries(llamadart_asr_stream_smoke PRIVATE llamadart_lib)
    target_include_directories(llamadart_asr_stream_smoke PRIVATE
        third_party/llama.cpp/include
        third_party/llama.cpp/tools/mtmd
        src
    )
endif()

if (LLAMADART_BUILD_EMBEDDING_SMOKE)
    add_executable(llamadart_embedding_smoke tools/embedding_smoke.cpp)
    target_compile_features(llamadart_embedding_smoke PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_embedding_smoke PRIVATE
        LLAMADART_CONTEXT_HAS_MOE_CACHE=$<BOOL:${LLAMADART_CONTEXT_HAS_MOE_CACHE}>)
    target_link_libraries(llamadart_embedding_smoke PRIVATE llamadart_lib)
    target_include_directories(llamadart_embedding_smoke PRIVATE
        src third_party/llama.cpp/tools/mtmd)
    set(LLAMADART_EMBEDDING_TEST_MODEL "" CACHE FILEPATH "EmbeddingGemma-2 model for opt-in CTest")
    set(LLAMADART_EMBEDDING_TEST_MMPROJ "" CACHE FILEPATH "Matching EmbeddingGemma-2 projector for opt-in CTest")
    if (LLAMADART_EMBEDDING_TEST_MODEL AND LLAMADART_EMBEDDING_TEST_MMPROJ)
        enable_testing()
        llamadart_add_backend_test(llamadart_embedding_smoke
            llamadart_embedding_smoke "${LLAMADART_EMBEDDING_TEST_MODEL}"
                "${LLAMADART_EMBEDDING_TEST_MMPROJ}")
        set_tests_properties(llamadart_embedding_smoke PROPERTIES LABELS "local-only" TIMEOUT 300)
        if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
            set_tests_properties(llamadart_embedding_smoke PROPERTIES
                ENVIRONMENT_MODIFICATION
                "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:llama>;LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:llamadart_lib>")
        endif()
    elseif (LLAMADART_EMBEDDING_TEST_MODEL OR LLAMADART_EMBEDDING_TEST_MMPROJ)
        message(FATAL_ERROR "EmbeddingGemma-2 CTest requires both model and matching projector")
    endif()
endif()
