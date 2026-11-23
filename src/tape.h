#pragma once

#include <vector>

enum Op {
    INPUT,
};

struct Record {
    Op op;
    int offset;  // start of this record's slice of values and grads
    int size;
};

struct Tape {
    std::vector<Record> records;
    std::vector<double> values;
    std::vector<double> grads;
};

struct Var {
    Tape* tape;
    int index;  // position in tape->records
};

Var input(Tape& tape, double x);
double value(const Var& v);
