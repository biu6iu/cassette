#pragma once

#include <vector>

#include "linalg.h"

enum Op {
    INPUT,
    ADD,
    SUB,
    MUL,
    MATVEC,
    SOFTPLUS,
    SUM,
    DOT,
};

struct Record {
    Op op;
    int a;       // input records, -1 if unused
    int b;
    int offset;  // start of this record's slice of values and grads
    int size;
    const Matrix* X;  // MATVEC's constant data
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
Var input(Tape& tape, const Vector& x);
void set_input(const Var& v, const Vector& x);
double value(const Var& v);

Var operator+(const Var& a, const Var& b);
Var operator-(const Var& a, const Var& b);
Var operator*(const Var& a, const Var& b);
Var matvec(const Matrix& X, const Var& beta);
Var softplus(const Var& v);
Var sum(const Var& v);
Var dot(const Var& a, const Var& b);

void forward(Tape& tape);
void backward(const Var& output);
double grad(const Var& v);

void replay(const Var& input_var, const Vector& x, const Var& output);
