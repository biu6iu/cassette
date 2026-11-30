CXX = c++
CXXFLAGS = -std=c++17 -Wall -Wextra

# NDEBUG switches off the asserts, which slowed the tape more than the graph and so biased H3
BENCHFLAGS = $(CXXFLAGS) -O2 -DNDEBUG
PYTHON = .venv/bin/python

GIT_DIRTY := $(shell git status --porcelain --untracked-files=no | grep -q . && echo yes || echo no)
METAFLAGS = -DGIT_COMMIT='"$(shell git rev-parse HEAD)"' -DGIT_DIRTY='"$(GIT_DIRTY)"' \
	-DMACHINE='"$(shell sysctl -n machdep.cpu.brand_string), $(shell sysctl -n hw.memsize) bytes"' \
	-DOS_VERSION='"$(shell sw_vers -productName) $(shell sw_vers -productVersion)"' \
	-DBUILD_FLAGS='"$(BENCHFLAGS)"'

.PHONY: test benchmark memory analysis results

test: build/test_linalg build/test_tape build/test_data_gen build/test_model build/test_model_tape build/verify_replay build/test_graph build/test_model_graph build/verify_graph_replay build/test_check build/test_allocator build/test_memory_use build/test_bootstrap
	./build/test_linalg
	./build/test_tape
	./build/test_data_gen
	./build/test_model
	./build/test_model_tape
	./build/verify_replay
	./build/test_graph
	./build/test_model_graph
	./build/verify_graph_replay
	./build/test_check
	./build/test_allocator
	./build/test_memory_use
	./build/test_bootstrap

build/test_linalg: tests/test_linalg.cpp tests/check.cpp tests/check.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_linalg.cpp tests/check.cpp src/linalg.cpp

build/test_tape: tests/test_tape.cpp tests/check.cpp tests/check.h tests/finite_difference.cpp tests/finite_difference.h src/tape.cpp src/tape.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_tape.cpp tests/check.cpp tests/finite_difference.cpp src/tape.cpp src/linalg.cpp

build/test_data_gen: tests/test_data_gen.cpp tests/check.cpp tests/check.h src/model/data_gen.cpp src/model/data_gen.h src/model/model.cpp src/model/model.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_data_gen.cpp tests/check.cpp src/model/data_gen.cpp src/model/model.cpp src/linalg.cpp

build/test_model: tests/test_model.cpp tests/check.cpp tests/check.h src/model/model.cpp src/model/model.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_model.cpp tests/check.cpp src/model/model.cpp src/linalg.cpp


build/test_model_tape: tests/test_model_tape.cpp tests/check.cpp tests/check.h src/model/model_tape.cpp src/model/model_tape.h src/tape.cpp src/tape.h src/model/model.cpp src/model/model.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_model_tape.cpp tests/check.cpp src/model/model_tape.cpp src/tape.cpp src/model/model.cpp src/linalg.cpp


build/verify_replay: tests/verify_replay.cpp src/config.h tests/check.cpp tests/check.h src/model/data_gen.cpp src/model/data_gen.h src/model/model.cpp src/model/model.h src/model/model_tape.cpp src/model/model_tape.h src/tape.cpp src/tape.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/verify_replay.cpp tests/check.cpp src/model/data_gen.cpp src/model/model.cpp src/model/model_tape.cpp src/tape.cpp src/linalg.cpp

build/test_graph: tests/test_graph.cpp tests/check.cpp tests/check.h src/graph.cpp src/graph.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_graph.cpp tests/check.cpp src/graph.cpp src/linalg.cpp

build/test_model_graph: tests/test_model_graph.cpp tests/check.cpp tests/check.h src/model/model_graph.cpp src/model/model_graph.h src/graph.cpp src/graph.h src/model/model.cpp src/model/model.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_model_graph.cpp tests/check.cpp src/model/model_graph.cpp src/graph.cpp src/model/model.cpp src/linalg.cpp

build/verify_graph_replay: tests/verify_graph_replay.cpp src/config.h tests/check.cpp tests/check.h src/model/data_gen.cpp src/model/data_gen.h src/model/model.cpp src/model/model.h src/model/model_graph.cpp src/model/model_graph.h src/graph.cpp src/graph.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/verify_graph_replay.cpp tests/check.cpp src/model/data_gen.cpp src/model/model.cpp src/model/model_graph.cpp src/graph.cpp src/linalg.cpp




build/test_check: tests/test_check.cpp tests/check.cpp tests/check.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_check.cpp tests/check.cpp src/linalg.cpp

build/test_allocator: tests/test_allocator.cpp benchmark/memory/allocator.cpp benchmark/memory/allocator.h tests/check.cpp tests/check.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -Ibenchmark -Ibenchmark/timing -Ibenchmark/memory -o $@ tests/test_allocator.cpp benchmark/memory/allocator.cpp tests/check.cpp src/linalg.cpp

build/test_memory_use: tests/test_memory_use.cpp benchmark/memory/memory_use.cpp benchmark/memory/memory_use.h benchmark/memory/allocator.cpp benchmark/memory/allocator.h benchmark/timing/timing.cpp benchmark/timing/timing.h benchmark/conditions.cpp benchmark/conditions.h src/config.h tests/check.cpp tests/check.h src/model/data_gen.cpp src/model/data_gen.h src/model/model.cpp src/model/model.h src/model/model_tape.cpp src/model/model_tape.h src/tape.cpp src/tape.h src/model/model_graph.cpp src/model/model_graph.h src/graph.cpp src/graph.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -Itests -Ibenchmark -Ibenchmark/timing -Ibenchmark/memory -o $@ tests/test_memory_use.cpp benchmark/memory/memory_use.cpp benchmark/memory/allocator.cpp benchmark/timing/timing.cpp benchmark/conditions.cpp tests/check.cpp src/model/data_gen.cpp src/model/model.cpp src/model/model_tape.cpp src/tape.cpp src/model/model_graph.cpp src/graph.cpp src/linalg.cpp
build/test_bootstrap: tests/test_bootstrap.cpp analysis/bootstrap.cpp analysis/bootstrap.h analysis/statistics.cpp analysis/statistics.h tests/check.cpp tests/check.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -Itests -Ianalysis -o $@ tests/test_bootstrap.cpp analysis/bootstrap.cpp analysis/statistics.cpp tests/check.cpp src/linalg.cpp

benchmark: build/benchmark
	mkdir -p data/raw
	./build/benchmark data/raw/timing.csv data/raw/verification.csv

build/benchmark: Makefile benchmark/timing/benchmark.cpp benchmark/metadata.cpp benchmark/metadata.h benchmark/timing/timing.cpp benchmark/timing/timing.h benchmark/verification.cpp benchmark/verification.h benchmark/conditions.cpp benchmark/conditions.h src/config.h tests/check.cpp tests/check.h tests/finite_difference.cpp tests/finite_difference.h src/model/data_gen.cpp src/model/data_gen.h src/model/model.cpp src/model/model.h src/model/model_tape.cpp src/model/model_tape.h src/tape.cpp src/tape.h src/model/model_graph.cpp src/model/model_graph.h src/graph.cpp src/graph.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(BENCHFLAGS) $(METAFLAGS) -Isrc -Itests -Ibenchmark -Ibenchmark/timing -Ibenchmark/memory -o $@ benchmark/timing/benchmark.cpp benchmark/metadata.cpp benchmark/timing/timing.cpp benchmark/verification.cpp benchmark/conditions.cpp tests/check.cpp tests/finite_difference.cpp src/model/data_gen.cpp src/model/model.cpp src/model/model_tape.cpp src/tape.cpp src/model/model_graph.cpp src/graph.cpp src/linalg.cpp

memory: build/memory
	mkdir -p data/raw
	./build/memory data/raw/memory.csv

# built with the same flags as the timed benchmark so it measures the same code; the Makefile is a prerequisite so a flag change rebuilds it
build/memory: Makefile benchmark/memory/memory.cpp benchmark/metadata.cpp benchmark/metadata.h benchmark/memory/memory_use.cpp benchmark/memory/memory_use.h benchmark/memory/allocator.cpp benchmark/memory/allocator.h benchmark/timing/timing.cpp benchmark/timing/timing.h benchmark/verification.cpp benchmark/verification.h benchmark/conditions.cpp benchmark/conditions.h src/config.h tests/check.cpp tests/check.h tests/finite_difference.cpp tests/finite_difference.h src/model/data_gen.cpp src/model/data_gen.h src/model/model.cpp src/model/model.h src/model/model_tape.cpp src/model/model_tape.h src/tape.cpp src/tape.h src/model/model_graph.cpp src/model/model_graph.h src/graph.cpp src/graph.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(BENCHFLAGS) $(METAFLAGS) -Isrc -Itests -Ibenchmark -Ibenchmark/timing -Ibenchmark/memory -o $@ benchmark/memory/memory.cpp benchmark/metadata.cpp benchmark/memory/memory_use.cpp benchmark/memory/allocator.cpp benchmark/timing/timing.cpp benchmark/verification.cpp benchmark/conditions.cpp tests/check.cpp tests/finite_difference.cpp src/model/data_gen.cpp src/model/model.cpp src/model/model_tape.cpp src/tape.cpp src/model/model_graph.cpp src/graph.cpp src/linalg.cpp

analysis: build/analysis
	mkdir -p results
	./build/analysis data/raw/timing.csv results/bootstrap.csv

build/analysis: analysis/analysis.cpp analysis/bootstrap.cpp analysis/bootstrap.h analysis/statistics.cpp analysis/statistics.h analysis/timing_csv.cpp analysis/timing_csv.h src/config.h
	mkdir -p build
	$(CXX) $(BENCHFLAGS) -Isrc -Ianalysis -o $@ analysis/analysis.cpp analysis/bootstrap.cpp analysis/statistics.cpp analysis/timing_csv.cpp

# -B rebuilds even when no source changed, so the commit in every header is the one checked out now
results:
	$(MAKE) -B build/benchmark build/memory build/analysis
	$(MAKE) benchmark memory analysis
	$(PYTHON) analysis/tables.py data/raw results
	$(PYTHON) analysis/plots.py results
