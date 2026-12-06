# ============================================================================
# AE Arch Engine (AE::mind1_v1.1_Stable) — Direct Makefile (Fallback for CMake)
# ADR: docs/adr/0014-build-portability-and-hip.md
# ============================================================================

CXX      ?= g++
CXXFLAGS ?= -std=c++23 -O3 -march=native -Wall -Wextra -fPIC -pthread -Iinclude
BUILD_DIR = build

SHARED_LIB = $(BUILD_DIR)/libae_mind1.so
BENCH_BIN  = $(BUILD_DIR)/ae_bench
TEST_BIN   = $(BUILD_DIR)/ae_tests

SRCS_LIB   = src/lang_parser.cpp src/lang/en/parser.cpp src/lang/ru/parser.cpp src/lang/programing/parser.cpp src/engine_pipeline.cpp src/ae_c_api.cpp

.PHONY: all clean test bench adr-check

all: $(SHARED_LIB) $(BENCH_BIN) $(TEST_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(SHARED_LIB): $(SRCS_LIB) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared $(SRCS_LIB) -o $(SHARED_LIB)

$(BENCH_BIN): src/main_bench.cpp $(SRCS_LIB) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/main_bench.cpp $(SRCS_LIB) -o $(BENCH_BIN)

$(TEST_BIN): tests/test_ae_core.cpp $(SRCS_LIB) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_ae_core.cpp $(SRCS_LIB) -o $(TEST_BIN)

test: all
	./$(TEST_BIN)
	python3 tests/test_bindings.py
	python3 tests/test_graph_training.py
	python3 tests/test_generate_neuron_diagram.py

bench: $(BENCH_BIN)
	./$(BENCH_BIN)

adr-check:
	docs/adr/find.sh --check

clean:
	rm -rf $(BUILD_DIR)
