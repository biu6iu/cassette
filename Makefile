CXX = c++
CXXFLAGS = -std=c++17 -Wall -Wextra

.PHONY: test

test: build/test_linalg build/test_tape
	./build/test_linalg
	./build/test_tape

build/test_linalg: tests/test_linalg.cpp tests/check.cpp tests/check.h src/linalg.cpp src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_linalg.cpp tests/check.cpp src/linalg.cpp

build/test_tape: tests/test_tape.cpp tests/check.cpp tests/check.h tests/finite_difference.cpp tests/finite_difference.h src/tape.cpp src/tape.h src/linalg.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -o $@ tests/test_tape.cpp tests/check.cpp tests/finite_difference.cpp src/tape.cpp
