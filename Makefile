NVCC ?= nvcc
CXX  ?= g++

CUDA_ROOT ?= $(abspath $(dir $(shell command -v $(NVCC)))/..)
CUDA_INC  := $(CUDA_ROOT)/include

# Target GPU architecture:
#   - On Nano5 2x H100:  make ARCH=sm_90
#   - Local auto-detect: make  (uses -arch=native)
ARCH ?= native

ifeq ($(ARCH),native)
    GENCODE_FLAGS := -arch=native
else
    GENCODE_FLAGS := -arch=$(ARCH)
endif

BUILD_DIR := build
TARGET    := $(BUILD_DIR)/beaver_bench

NVCC_FLAGS := -O3 -std=c++17 $(GENCODE_FLAGS) -Iinclude --expt-relaxed-constexpr -lineinfo
CXX_FLAGS  := -O3 -std=c++17 -Iinclude -I$(CUDA_INC)

CU_SRCS  := src/kernels_comp.cu src/pipeline_comm.cu src/bench_main.cu
CPP_SRCS := src/cpu_ref.cpp

OBJS := $(BUILD_DIR)/kernels_comp.o \
        $(BUILD_DIR)/pipeline_comm.o \
        $(BUILD_DIR)/bench_main.o \
        $(BUILD_DIR)/cpu_ref.o

.PHONY: all clean test h100

all: $(TARGET)

# Convenience target for Nano5 H100 (sm_90)
h100:
	$(MAKE) ARCH=sm_90 all

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/cpu_ref.o: src/cpu_ref.cpp include/beaver_api.h | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.cu include/beaver_api.h | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

test: $(TARGET)
	./$(TARGET) --self-test

clean:
	rm -rf $(BUILD_DIR)
