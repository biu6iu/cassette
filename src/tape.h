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

struct TapeVar {
    Tape* tape;
    int index;  // position in tape->records
};

TapeVar input(Tape& tape, double x);
TapeVar input(Tape& tape, const Vector& x);
void set_input(const TapeVar& v, const Vector& x);
double value(const TapeVar& v);
void clear(Tape& tape);

TapeVar operator+(const TapeVar& a, const TapeVar& b);
TapeVar operator-(const TapeVar& a, const TapeVar& b);
TapeVar operator*(const TapeVar& a, const TapeVar& b);
TapeVar matvec(const Matrix& X, const TapeVar& beta);
TapeVar softplus(const TapeVar& v);
TapeVar sum(const TapeVar& v);
TapeVar dot(const TapeVar& a, const TapeVar& b);

void forward(Tape& tape);
void backward(const TapeVar& output);
double grad(const TapeVar& v);

void replay(const TapeVar& input_var, const Vector& x, const TapeVar& output);
