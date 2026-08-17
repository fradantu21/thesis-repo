# =========================
# Compilers
# =========================

NVCC      ?= nvcc
OMP_CXX   ?= clang++-14

# =========================
# Flags
# =========================

COMMON_FLAGS := -O3 -Icommon

CUDA_FLAGS   := $(COMMON_FLAGS)
OMP_FLAGS    := $(COMMON_FLAGS) \
								-fopenmp \
                -fopenmp-targets=nvptx64-nvidia-cuda \
                -Xopenmp-target=nvptx64-nvidia-cuda \
                -march=sm_80

# =========================
# Directories
# =========================

BIN_DIR      := bin
COMMON_DIR   := common
RUNNER_DIR   := runner
KERNEL_DIR   := kernels/test_kernel

# =========================
# Common sources / headers
# =========================

COMMON_SRC := $(COMMON_DIR)/cli.cpp

COMMON_HEADERS := \
	$(COMMON_DIR)/benchmark.hpp \
	$(COMMON_DIR)/cli.hpp \
	$(COMMON_DIR)/exit_codes.hpp \
	$(COMMON_DIR)/kernel_interface.hpp

# =========================
# CUDA
# =========================

CUDA_SRC := \
	$(RUNNER_DIR)/main_cuda.cu \
	$(KERNEL_DIR)/kernel.cu \
	$(COMMON_SRC)

CUDA_BIN := $(BIN_DIR)/test_kernel_cuda

# =========================
# OpenMP
# =========================

OMP_SRC := \
	$(RUNNER_DIR)/main_omp.cpp \
	$(KERNEL_DIR)/kernel.cpp \
	$(COMMON_SRC)

OMP_BIN := $(BIN_DIR)/test_kernel_omp

# =========================
# Targets
# =========================

.PHONY: all cuda omp clean

all: cuda omp

cuda: $(CUDA_BIN)

omp: $(OMP_BIN)

$(CUDA_BIN): $(CUDA_SRC) $(COMMON_HEADERS)
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(CUDA_FLAGS) $(CUDA_SRC) -o $@

$(OMP_BIN): $(OMP_SRC) $(COMMON_HEADERS)
	@mkdir -p $(BIN_DIR)
	$(OMP_CXX) $(OMP_FLAGS) $(OMP_SRC) -o $@

clean:
	rm -f $(CUDA_BIN) $(OMP_BIN)
