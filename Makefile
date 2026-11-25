CXX = c++
CXXFLAGS = -std=c++17 -Wall -Wextra

.PHONY: test

test: build/test_linalg build/test_tape build/test_data_gen build/test_logistic_regression build/verify_finite_differences build/test_model_tape
	./build/test_linalg
	./build/test_tape
	./build/test_data_gen
	./build/test_logistic_regression
	./build/verify_finite_differences
	./build/test_model_tape

build/test_linalg: tests/test_linalg.cpp tests/check.cpp tests/check.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_linalg.cpp tests/check.cpp src/linalg.cpp

build/test_tape: tests/test_tape.cpp tests/check.cpp tests/check.h tests/finite_difference.cpp tests/finite_difference.h src/tape.cpp src/tape.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_tape.cpp tests/check.cpp tests/finite_difference.cpp src/tape.cpp src/linalg.cpp

build/test_data_gen: tests/test_data_gen.cpp tests/check.cpp tests/check.h src/data_gen.cpp src/data_gen.h src/logistic_regression.cpp src/logistic_regression.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_data_gen.cpp tests/check.cpp src/data_gen.cpp src/logistic_regression.cpp src/linalg.cpp

build/test_logistic_regression: tests/test_logistic_regression.cpp tests/check.cpp tests/check.h src/logistic_regression.cpp src/logistic_regression.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_logistic_regression.cpp tests/check.cpp src/logistic_regression.cpp src/linalg.cpp

build/verify_finite_differences: tests/verify_finite_differences.cpp tests/check.cpp tests/check.h tests/finite_difference.cpp tests/finite_difference.h src/data_gen.cpp src/data_gen.h src/logistic_regression.cpp src/logistic_regression.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/verify_finite_differences.cpp tests/check.cpp tests/finite_difference.cpp src/data_gen.cpp src/logistic_regression.cpp src/linalg.cpp

build/test_model_tape: tests/test_model_tape.cpp tests/check.cpp tests/check.h src/model_tape.cpp src/model_tape.h src/tape.cpp src/tape.h src/logistic_regression.cpp src/logistic_regression.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_model_tape.cpp tests/check.cpp src/model_tape.cpp src/tape.cpp src/logistic_regression.cpp src/linalg.cpp
