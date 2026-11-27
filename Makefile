CXX = c++
CXXFLAGS = -std=c++17 -Wall -Wextra
# the timed program is optimised; the tests are not, so they stay quick to build and easy to debug
BENCHFLAGS = $(CXXFLAGS) -O2

.PHONY: test benchmark

test: build/test_linalg build/test_tape build/test_data_gen build/test_model build/test_model_tape build/verify_replay build/test_graph build/test_model_graph build/verify_graph_replay build/test_check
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

benchmark: build/benchmark
	./build/benchmark

build/benchmark: benchmark/benchmark.cpp benchmark/timing.cpp benchmark/timing.h benchmark/verification.cpp benchmark/verification.h benchmark/conditions.cpp benchmark/conditions.h src/config.h tests/check.cpp tests/check.h tests/finite_difference.cpp tests/finite_difference.h src/model/data_gen.cpp src/model/data_gen.h src/model/model.cpp src/model/model.h src/model/model_tape.cpp src/model/model_tape.h src/tape.cpp src/tape.h src/model/model_graph.cpp src/model/model_graph.h src/graph.cpp src/graph.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(BENCHFLAGS) -Isrc -Itests -Ibenchmark -o $@ benchmark/benchmark.cpp benchmark/timing.cpp benchmark/verification.cpp benchmark/conditions.cpp tests/check.cpp tests/finite_difference.cpp src/model/data_gen.cpp src/model/model.cpp src/model/model_tape.cpp src/tape.cpp src/model/model_graph.cpp src/graph.cpp src/linalg.cpp
