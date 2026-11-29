CXX = g++
CPPFLAGS = -Iinclude
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -Wpedantic
OPENMP_FLAGS = -fopenmp
PYTHON = python3

CPU_OBJECTS = build/md5_cpu.o build/password_generator.o build/sequential.o build/openmp.o

.PHONY: all test test_dataset
all: build/md5_search

build:
	mkdir -p build

build/%.o: src/%.cpp include/common.h include/cpu_search.h src/search_internal.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

build/openmp.o: src/openmp.cpp include/common.h include/cpu_search.h src/search_internal.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OPENMP_FLAGS) -c $< -o $@

build/md5_search: build/main.o $(CPU_OBJECTS)
	$(CXX) $(CXXFLAGS) $^ $(OPENMP_FLAGS) -o $@

build/test_cpu: tests/test_cpu.cpp $(CPU_OBJECTS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OPENMP_FLAGS) $< $(CPU_OBJECTS) -o $@

build/test_multi_cpu: tests/test_multi_cpu.cpp $(CPU_OBJECTS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OPENMP_FLAGS) $< $(CPU_OBJECTS) -o $@

test: build/test_cpu build/test_multi_cpu build/md5_search
	./build/test_cpu
	./build/test_multi_cpu
	bash tests/test_cli.sh

test_dataset: build/md5_search
	$(PYTHON) tests/test_dataset.py

# --- CUDA (P2: GPU MD5 core) ---
# Only used for CUDA targets below; the CPU-only `all`/`test` targets above
# are untouched and still build without nvcc (e.g. on a laptop with no GPU).
NVCC = nvcc
# -arch must match Euler's GPU compute capability. Confirmed via
# `nvidia-smi --query-gpu=name,compute_cap --format=csv` on Euler (instruction
# partition): NVIDIA RTX 4000 SFF Ada Generation, compute_cap 8.9.
NVCCFLAGS = -Iinclude -Isrc -O3 -std=c++17 -arch=sm_89

.PHONY: test_cuda_md5
test_cuda_md5: build/test_cuda_md5
	./build/test_cuda_md5

build/test_cuda_md5: tests/test_cuda_md5.cu src/cuda_md5.cuh include/common.h \
                    include/cpu_search.h build/md5_cpu.o build/password_generator.o | build
	$(NVCC) $(NVCCFLAGS) $< build/md5_cpu.o build/password_generator.o -o $@

# --- Standalone CUDA Bloom correctness test ---
build/bloom_filter.o: src/bloom_filter.cpp include/bloom_filter.h include/common.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

build/test_cuda_bloom: tests/test_cuda_bloom.cu include/bloom_filter.h \
                       include/exact_match.h include/common.h \
                       build/bloom_filter.o build/md5_cpu.o | build
	$(NVCC) $(NVCCFLAGS) $< build/bloom_filter.o build/md5_cpu.o -o $@

# --- CUDA Bloom + exact match + concurrent SearchResult writeback ---
build/test_cuda_bloom_results: tests/test_cuda_bloom_results.cu \
                               include/cuda_bloom_results.cuh \
                               include/bloom_filter.h include/exact_match.h \
                               include/common.h \
                               build/bloom_filter.o build/md5_cpu.o | build
	$(NVCC) $(NVCCFLAGS) $< build/bloom_filter.o build/md5_cpu.o -o $@

.PHONY: test_cuda_bloom
test_cuda_bloom: build/test_cuda_bloom build/test_cuda_bloom_results
	./build/test_cuda_bloom
	./build/test_cuda_bloom_results
