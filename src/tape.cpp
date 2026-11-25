#include "tape.h"

#include <algorithm>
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

// one record for the whole vector, so a vector operation can refer to all of it by a single input index
Var input(Tape& tape, const Vector& x) {
    int offset = static_cast<int>(tape.values.size());
    int size = static_cast<int>(x.data.size());
    tape.records.push_back(Record{INPUT, -1, -1, offset, size});
    tape.values.insert(tape.values.end(), x.data.begin(), x.data.end());
    tape.grads.insert(tape.grads.end(), size, 0.0);
    return Var{
        &tape,
        static_cast<int>(tape.records.size()) - 1
    };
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

Var operator-(const Var& a, const Var& b) {
    assert(a.tape == b.tape);
    return record_scalar(*a.tape, SUB, a.index, b.index, value(a) - value(b));
}

Var operator*(const Var& a, const Var& b) {
    assert(a.tape == b.tape);
    return record_scalar(*a.tape, MUL, a.index, b.index, value(a) * value(b));
}

void backward(const Var& output) {
    Tape& tape = *output.tape;
    // clear gradients from any earlier backward pass, since the rules below add to them
    std::fill(tape.grads.begin(), tape.grads.end(), 0.0);
    tape.grads[tape.records[output.index].offset] = 1.0;

    // records after the output cannot affect it, so start at the output
    for (int i = output.index; i >= 0; i--) {
        const Record& r = tape.records[i];
        double g = tape.grads[r.offset];
        switch (r.op) {
            case INPUT:
                break;
            case ADD:
                tape.grads[tape.records[r.a].offset] += g;
                tape.grads[tape.records[r.b].offset] += g;
                break;
            case SUB:
                tape.grads[tape.records[r.a].offset] += g;
                tape.grads[tape.records[r.b].offset] -= g;
                break;
            case MUL: {
                int a_offset = tape.records[r.a].offset;
                int b_offset = tape.records[r.b].offset;
                // each input's local derivative is the other input's value
                tape.grads[a_offset] += tape.values[b_offset] * g;
                tape.grads[b_offset] += tape.values[a_offset] * g;
                break;
            }
        }
    }
}

double grad(const Var& v) {
    const Record& r = v.tape->records[v.index];
    assert(r.size == 1);
    return v.tape->grads[r.offset];
}
