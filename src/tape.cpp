#include "tape.h"

#include <cassert>

// appends one scalar record, so every scalar operation grows the tape the same way
static Var record_scalar(Tape& tape, Op op, int a, int b, double x) {
    int offset = static_cast<int>(tape.values.size());
    tape.records.push_back(Record{op, a, b, offset, 1});
    tape.values.push_back(x);
    tape.grads.push_back(0.0);
    return Var{
        &tape,
        static_cast<int>(tape.records.size()) - 1
    };
}

Var input(Tape& tape, double x) {
    return record_scalar(tape, INPUT, -1, -1, x);
}

double value(const Var& v) {
    const Record& r = v.tape->records[v.index];
    assert(r.size == 1);
    return v.tape->values[r.offset];
}

Var operator+(const Var& a, const Var& b) {
    assert(a.tape == b.tape);
    return record_scalar(*a.tape, ADD, a.index, b.index, value(a) + value(b));
}
