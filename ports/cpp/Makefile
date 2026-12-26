CXX ?= clang++
BASE_CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wpedantic -Wconversion -Wdouble-promotion -Wshadow -Werror -fno-exceptions -fno-rtti -Iinclude
CXXFLAGS ?= $(BASE_CXXFLAGS)
SAN_FLAGS := -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer
GOLDEN_DIR := $(abspath ../../golden_traces)
BUILD_DIR := build

.PHONY: all test test-san clean

all: test

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_unit: tests/test_unit.cpp include/quadpoc/*.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_unit.cpp -o $@

$(BUILD_DIR)/test_golden_replay: tests/test_golden_replay.cpp include/quadpoc/*.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -DQUADPOC_GOLDEN_DIR=\"$(GOLDEN_DIR)\" tests/test_golden_replay.cpp -o $@

$(BUILD_DIR)/test_unit_san: tests/test_unit.cpp include/quadpoc/*.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(SAN_FLAGS) tests/test_unit.cpp -o $@

$(BUILD_DIR)/test_golden_replay_san: tests/test_golden_replay.cpp include/quadpoc/*.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(SAN_FLAGS) -DQUADPOC_GOLDEN_DIR=\"$(GOLDEN_DIR)\" tests/test_golden_replay.cpp -o $@

test: $(BUILD_DIR)/test_unit $(BUILD_DIR)/test_golden_replay
	./$(BUILD_DIR)/test_unit
	./$(BUILD_DIR)/test_golden_replay

test-san: $(BUILD_DIR)/test_unit_san $(BUILD_DIR)/test_golden_replay_san
	./$(BUILD_DIR)/test_unit_san
	./$(BUILD_DIR)/test_golden_replay_san

clean:
	rm -rf $(BUILD_DIR)
