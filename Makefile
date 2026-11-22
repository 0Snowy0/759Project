CXX = g++
CPPFLAGS = -Iinclude
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -Wpedantic
OPENMP_FLAGS = -fopenmp

CPU_OBJECTS = build/md5_cpu.o build/password_generator.o build/sequential.o build/openmp.o

.PHONY: all test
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

test: build/test_cpu build/md5_search
	./build/test_cpu
	bash tests/test_cli.sh
