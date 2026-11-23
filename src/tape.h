#pragma once

#include <vector>

enum Op {
    INPUT,
    ADD,
    SUB,
    MUL,
    NEG,
};

struct Record {
    Op op;
    int a;       // input records, -1 if unused
    int b;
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

Var operator+(const Var& a, const Var& b);
Var operator-(const Var& a, const Var& b);
Var operator*(const Var& a, const Var& b);
Var operator-(const Var& a);

void backward(const Var& output);
double grad(const Var& v);
