add_executable(llamadart_openvino_identity_test tests/openvino_identity_test.cpp)
target_compile_features(llamadart_openvino_identity_test PRIVATE cxx_std_17)
target_include_directories(llamadart_openvino_identity_test PRIVATE src)
add_test(NAME llamadart_openvino_identity_test COMMAND llamadart_openvino_identity_test)

if (WIN32)
    add_library(llamadart_openvino_windows_canary MODULE tests/openvino_windows_canary.c)
    set_target_properties(llamadart_openvino_windows_canary PROPERTIES
        PREFIX "" OUTPUT_NAME llamadart-openvino
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/openvino-canary")
    add_executable(llamadart_openvino_api_test tests/openvino_pair_smoke.cpp)
    target_compile_features(llamadart_openvino_api_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_openvino_api_test PRIVATE src)
    target_link_libraries(llamadart_openvino_api_test PRIVATE llamadart_lib)
    add_dependencies(llamadart_openvino_api_test llamadart_openvino_windows_canary)
    add_test(NAME llamadart_openvino_api_unsupported
        COMMAND llamadart_openvino_api_test unsupported "$<TARGET_FILE_DIR:llamadart_openvino_windows_canary>")
endif()

if (TARGET ggml-openvino)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_library(llamadart_openvino_canary MODULE tests/openvino_canary.c)
    target_link_libraries(llamadart_openvino_canary PRIVATE ${CMAKE_DL_LIBS})
    add_library(llamadart_openvino_fake_runtime_symbol MODULE tests/openvino_fake_runtime_symbol.c)

    add_executable(llamadart_openvino_api_test tests/openvino_pair_smoke.cpp)
    target_compile_features(llamadart_openvino_api_test PRIVATE cxx_std_17)
    target_compile_definitions(llamadart_openvino_api_test PRIVATE LLAMADART_TESTING=1)
    target_include_directories(llamadart_openvino_api_test PRIVATE src)
    target_link_libraries(llamadart_openvino_api_test PRIVATE llamadart_lib ggml ggml-base Threads::Threads ${CMAKE_DL_LIBS})
    target_link_options(llamadart_openvino_api_test PRIVATE "LINKER:-rpath-link,$<TARGET_FILE_DIR:ggml>")
    add_dependencies(llamadart_openvino_api_test
        ggml-cpu ggml-openvino llamadart_openvino_canary llamadart_openvino_fake_runtime_symbol)

    add_executable(llamadart_openvino_ggml_origin_test tests/openvino_ggml_origin_test.cpp)
    target_compile_features(llamadart_openvino_ggml_origin_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_openvino_ggml_origin_test PRIVATE src
        third_party/llama.cpp/include third_party/llama.cpp/ggml/include)
    target_link_libraries(llamadart_openvino_ggml_origin_test PRIVATE ${CMAKE_DL_LIBS})
    add_dependencies(llamadart_openvino_api_test llamadart_openvino_ggml_origin_test)

    add_executable(llamadart_openvino_diagnosis_test tests/openvino_diagnosis_test.cpp)
    target_compile_features(llamadart_openvino_diagnosis_test PRIVATE cxx_std_17)
    target_include_directories(llamadart_openvino_diagnosis_test PRIVATE src)
    target_link_libraries(llamadart_openvino_diagnosis_test PRIVATE llamadart_lib)
    target_link_options(llamadart_openvino_diagnosis_test PRIVATE "LINKER:-rpath-link,$<TARGET_FILE_DIR:ggml>")

    set(openvino_runner "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_openvino_contract.py")
    get_filename_component(openvino_sdk "${OpenVINO_DIR}/../.." ABSOLUTE)
    set(stage "${CMAKE_CURRENT_BINARY_DIR}/openvino-contract")
    set(openvino_args --scratch "${stage}" --sdk "${openvino_sdk}"
        --sidecar-dir "${CMAKE_CURRENT_BINARY_DIR}/openvino-payload"
        --canary "$<TARGET_FILE:llamadart_openvino_canary>"
        --fake-symbol "$<TARGET_FILE:llamadart_openvino_fake_runtime_symbol>"
        --ggml-origin-test "$<TARGET_FILE:llamadart_openvino_ggml_origin_test>")

    add_test(NAME llamadart_openvino_prepare
        COMMAND "${Python3_EXECUTABLE}" "${openvino_runner}" ${openvino_args}
            --prepare --binary "$<TARGET_FILE:llamadart_openvino_api_test>"
            --core-library "$<TARGET_FILE:llamadart_lib>" --core-bin "$<TARGET_FILE_DIR:ggml>")
    set_tests_properties(llamadart_openvino_prepare PROPERTIES FIXTURES_SETUP openvino_payload TIMEOUT 60)
    execute_process(COMMAND "${Python3_EXECUTABLE}" "${openvino_runner}" --list
        OUTPUT_VARIABLE openvino_cases OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    foreach(case IN LISTS openvino_cases)
        add_test(NAME llamadart_openvino_${case}
            COMMAND "${Python3_EXECUTABLE}" "${openvino_runner}" ${openvino_args} --case "${case}")
        set_tests_properties(llamadart_openvino_${case} PROPERTIES FIXTURES_REQUIRED openvino_payload TIMEOUT 180)
    endforeach()
    add_test(NAME llamadart_openvino_diagnosis_test
        COMMAND "${CMAKE_COMMAND}" -E env "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ggml>"
        "$<TARGET_FILE:llamadart_openvino_diagnosis_test>")
endif()
