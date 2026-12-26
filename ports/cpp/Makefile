CXX ?= clang++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -fno-exceptions -fno-rtti -Iinclude
BUILD_DIR := build

.PHONY: all test clean

all: test

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_unit: tests/test_unit.cpp include/quadpoc/*.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_unit.cpp -o $@

$(BUILD_DIR)/test_golden_replay: tests/test_golden_replay.cpp include/quadpoc/*.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_golden_replay.cpp -o $@

test: $(BUILD_DIR)/test_unit $(BUILD_DIR)/test_golden_replay
	./$(BUILD_DIR)/test_unit
	./$(BUILD_DIR)/test_golden_replay

clean:
	rm -rf $(BUILD_DIR)
