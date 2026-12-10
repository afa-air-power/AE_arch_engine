# ADR: docs/adr/0014-build-portability-and-hip.md
cmake_minimum_required(VERSION 3.20)
project(AEArchEngine
    VERSION 1.1.0
    DESCRIPTION "AE Arch Engine (AE::mind1_v1.1_Stable) — C++23 Cognitive Graph & AST Engine"
    LANGUAGES CXX C
)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(AE_BUILD_SHARED "Build shared library libae_mind1.so with C ABI" ON)
option(AE_BUILD_BENCHMARK "Build CLI stress benchmark executable ae_bench" ON)
option(AE_BUILD_TESTS "Build C++23 and Python unit tests" ON)
option(AE_BUILD_PYBIND11 "Build optional native pybind11 Python extension" OFF)
option(AE_ENABLE_NATIVE_OPT "Enable -O3 -march=native CPU optimizations" ON)
option(AE_ENABLE_HIP_TESTS "Register the Vega 7 HIP smoke test with CTest" OFF)
option(AE_BUILD_EXAMPLES "Build the C ABI end-to-end example" ON)

find_package(Threads REQUIRED)

set(AE_LANG_SOURCES
    src/lang/en/parser.cpp
    src/lang/ru/parser.cpp
    src/lang/programing/parser.cpp
)

set(AE_CORE_SOURCES
    src/lang_parser.cpp
    ${AE_LANG_SOURCES}
    src/engine_pipeline.cpp
    src/ae_c_api.cpp
)

add_library(ae_mind1_core STATIC ${AE_CORE_SOURCES})
target_include_directories(ae_mind1_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(ae_mind1_core PUBLIC Threads::Threads)

if(AE_ENABLE_NATIVE_OPT AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(ae_mind1_core PUBLIC -O3 -march=native -Wall -Wextra)
endif()

if(AE_BUILD_SHARED)
    add_library(ae_mind1 SHARED ${AE_CORE_SOURCES})
    target_include_directories(ae_mind1 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(ae_mind1 PUBLIC Threads::Threads)
    if(AE_ENABLE_NATIVE_OPT AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(ae_mind1 PRIVATE -O3 -march=native -Wall -Wextra)
    endif()
    set_target_properties(ae_mind1 PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION 1
        OUTPUT_NAME "ae_mind1"
    )
endif()

if(AE_BUILD_BENCHMARK)
    add_executable(ae_bench src/main_bench.cpp)
    target_link_libraries(ae_bench PRIVATE ae_mind1_core Threads::Threads)
endif()

if(AE_BUILD_EXAMPLES AND AE_BUILD_SHARED)
    add_executable(ae_c_api_e2e examples/c_api_e2e.c)
    target_link_libraries(ae_c_api_e2e PRIVATE ae_mind1)
    if(AE_BUILD_TESTS)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(
                NAME AE_CApiEndToEnd
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_c_api_e2e.py
                    --binary $<TARGET_FILE:ae_c_api_e2e>
            )
        endif()
    endif()
endif()

if(AE_BUILD_PYBIND11)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(ae_mind_pybind bindings/pybind_module.cpp)
    target_link_libraries(ae_mind_pybind PRIVATE ae_mind1_core)
endif()

if(AE_BUILD_TESTS)
    enable_testing()
    add_executable(ae_tests tests/test_ae_core.cpp)
    target_link_libraries(ae_tests PRIVATE ae_mind1_core Threads::Threads)
    add_test(NAME AE_CppCoreTests COMMAND ae_tests)

    add_executable(ae_hierarchical_wave_tests tests/test_hierarchical_wave_graph.cpp)
    target_link_libraries(ae_hierarchical_wave_tests PRIVATE ae_mind1_core Threads::Threads)
    add_test(NAME AE_HierarchicalWaveTests COMMAND ae_hierarchical_wave_tests)

    add_executable(ae_wave_activation_tests tests/test_wave_activation.cpp)
    target_link_libraries(ae_wave_activation_tests PRIVATE ae_mind1_core Threads::Threads)
    add_test(NAME AE_WaveActivationTests COMMAND ae_wave_activation_tests)

    add_executable(ae_wave_architecture_tests tests/test_wave_architecture.cpp)
    target_link_libraries(ae_wave_architecture_tests PRIVATE ae_mind1_core Threads::Threads)
    add_test(NAME AE_WaveArchitectureTests COMMAND ae_wave_architecture_tests)

    add_executable(ae_wave_correction_tests tests/test_wave_correction.cpp)
    target_link_libraries(ae_wave_correction_tests PRIVATE ae_mind1_core Threads::Threads)
    add_test(NAME AE_WaveCorrectionTests COMMAND ae_wave_correction_tests)

    add_executable(ae_wave_trainer_tests tests/test_wave_trainer.cpp)
    target_link_libraries(ae_wave_trainer_tests PRIVATE ae_mind1_core Threads::Threads)
    add_test(NAME AE_WaveTrainerTests COMMAND ae_wave_trainer_tests)

    add_executable(ae_wave_parameter_transfer_tests tests/test_wave_parameter_transfer.cpp)
    target_link_libraries(ae_wave_parameter_transfer_tests PRIVATE ae_mind1_core Threads::Threads)
    add_test(NAME AE_WaveParameterTransferTests COMMAND ae_wave_parameter_transfer_tests)

    add_executable(ae_wave_training_plasticity_tests tests/test_wave_training_plasticity.cpp)
    target_link_libraries(ae_wave_training_plasticity_tests PRIVATE ae_mind1_core Threads::Threads)
    add_test(NAME AE_WaveTrainingPlasticityTests COMMAND ae_wave_training_plasticity_tests)

    add_executable(ae_wave_oscillation_tests tests/test_wave_oscillation.cpp)
    target_link_libraries(ae_wave_oscillation_tests PRIVATE ae_mind1_core Threads::Threads)
    add_test(NAME AE_WaveOscillationTests COMMAND ae_wave_oscillation_tests)

    add_executable(ae_wave_shortcut_tests tests/test_wave_shortcuts.cpp)
    target_link_libraries(ae_wave_shortcut_tests PRIVATE ae_mind1_core Threads::Threads)
    add_test(NAME AE_WaveShortcutTests COMMAND ae_wave_shortcut_tests)

    add_executable(ae_wave_semantic_tokenizer_tests tests/test_wave_semantic_tokenizer.cpp)
    target_link_libraries(ae_wave_semantic_tokenizer_tests PRIVATE ae_mind1_core Threads::Threads)
    add_test(NAME AE_WaveSemanticTokenizerTests COMMAND ae_wave_semantic_tokenizer_tests)

    add_executable(ae_wave_control_bus_tests tests/test_wave_control_bus.cpp)
    target_link_libraries(ae_wave_control_bus_tests PRIVATE ae_mind1_core Threads::Threads)
    add_test(NAME AE_WaveControlBusTests COMMAND ae_wave_control_bus_tests)

    add_executable(ae_semantic_frame_tests tests/test_semantic_frame.cpp)
    target_link_libraries(ae_semantic_frame_tests PRIVATE ae_mind1_core Threads::Threads)
    add_test(NAME AE_SemanticFrameTests COMMAND ae_semantic_frame_tests)

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND AND AE_BUILD_SHARED)
        add_test(
            NAME AE_PythonBindingsTests
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/bindings:$<TARGET_FILE_DIR:ae_mind1>"
                "AE_ENGINE_LIB=$<TARGET_FILE:ae_mind1>"
                ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_bindings.py
        )
    endif()
    if(Python3_Interpreter_FOUND)
        add_test(
            NAME AE_WaveTrainingTests
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_wave_training.py
        )
        add_test(
            NAME AE_CorpusContractTests
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_corpus.py
        )
        add_test(
            NAME AE_GraphTrainingContractTests
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_graph_training.py
        )
        add_test(
            NAME AE_AgentCompositionTests
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_agent_composition.py
        )
        add_test(
            NAME AE_EvaluationHarnessTests
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}"
                ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_evaluation_harness.py
        )
        add_test(
            NAME AE_WaveWrapperContractTests
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}"
                ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_wave_wrapper.py
        )
        add_test(
            NAME AE_NeuronDiagramTests
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_generate_neuron_diagram.py
        )
        add_test(
            NAME AE_TrainingLedgerTests
            COMMAND ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_training_ledger.py
        )
        add_test(
            NAME AE_CrossLaneInitializationTests
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}:${CMAKE_CURRENT_SOURCE_DIR}"
                ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cross_lane_initialization.py
        )
        add_test(
            NAME AE_WaveVisualizationTests
            COMMAND ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_visualize_wave_experiment.py
        )
        add_test(
            NAME AE_TrizDatasetTests
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}"
                ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_triz_dataset.py
        )
        add_test(
            NAME AE_TrizWaveTeacherTests
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}"
                ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_triz_wave_teacher.py
        )
        add_test(
            NAME AE_SemanticQualityHarnessTests
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}"
                ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_semantic_quality.py
        )
        if(AE_BUILD_PYBIND11)
            add_test(
                NAME AE_SemanticPipelineTests
                COMMAND ${CMAKE_COMMAND} -E env
                    "PYTHONPATH=$<TARGET_FILE_DIR:ae_mind_pybind>:${CMAKE_CURRENT_SOURCE_DIR}"
                    ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_semantic_pipeline.py
            )
            add_test(
                NAME AE_NLRoundtripBaselineTests
                COMMAND ${CMAKE_COMMAND} -E env
                    "PYTHONPATH=$<TARGET_FILE_DIR:ae_mind_pybind>:${CMAKE_CURRENT_SOURCE_DIR}"
                    ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nl_roundtrip_baseline.py
            )
        endif()
        add_test(
            NAME AE_ResponseContractTests
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/bindings:${CMAKE_CURRENT_SOURCE_DIR}"
                ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_response_contract.py
        )
        add_test(
            NAME AE_OfflineBenchmarkTests
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/build:${CMAKE_CURRENT_SOURCE_DIR}"
                ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ae_offline_benchmark.py
        )
        if(AE_BUILD_PYBIND11)
            add_test(
                NAME AE_WaveRuntimeIntegrationTests
                COMMAND ${CMAKE_COMMAND} -E env
                    "PYTHONPATH=$<TARGET_FILE_DIR:ae_mind_pybind>:${CMAKE_CURRENT_SOURCE_DIR}"
                    ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_wave_runtime_integration.py
            )
            add_test(
                NAME AE_E2ETextControlTests
                COMMAND ${CMAKE_COMMAND} -E env
                    "PYTHONPATH=$<TARGET_FILE_DIR:ae_mind_pybind>:${CMAKE_CURRENT_SOURCE_DIR}"
                    ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_e2e_text_control.py
            )
            add_test(
                NAME AE_WaveTrainerBindingsTests
                COMMAND ${CMAKE_COMMAND} -E env
                    "PYTHONPATH=$<TARGET_FILE_DIR:ae_mind_pybind>"
                    ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_wave_trainer_bindings.py
            )
            add_test(
                NAME AE_AlgorithmFeatureTests
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_features.py
            )
            add_test(
                NAME AE_SubjectBenchmarks
                COMMAND ${CMAKE_COMMAND} -E env
                    "PYTHONPATH=$<TARGET_FILE_DIR:ae_mind_pybind>:${CMAKE_CURRENT_SOURCE_DIR}"
                    ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_benchmarks.py
            )
        endif()
        if(AE_ENABLE_HIP_TESTS)
            add_test(
                NAME AE_HipSmokeTest
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/training/ae_graph_hip.py
            )
        endif()
    endif()
endif()

include(GNUInstallDirs)
install(TARGETS ae_mind1_core
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
if(AE_BUILD_SHARED)
    install(TARGETS ae_mind1 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()
if(AE_BUILD_BENCHMARK)
    install(TARGETS ae_bench RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
