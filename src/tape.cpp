#include "tape.h"

#include <algorithm>
#include <cassert>
#include <cmath>

// every operation grows the tape the same way: one record, plus its zeroed slice of values and grads
static TapeVar append_record(Tape& tape, Op op, int a, int b, const Matrix* X, int size) {
    int offset = static_cast<int>(tape.values.size());
    tape.records.push_back(Record{op, a, b, offset, size, X});
    tape.values.insert(tape.values.end(), size, 0.0);
    tape.grads.insert(tape.grads.end(), size, 0.0);
    return TapeVar{
        &tape,
        static_cast<int>(tape.records.size()) - 1
    };
}

// the only forward arithmetic, shared by recording and replay so both give bit-for-bit the same values
static void forward_record(Tape& tape, int i) {
    const Record& r = tape.records[i];
    std::vector<double>& v = tape.values;
    switch (r.op) {
        case INPUT:
            break;
        case ADD:
            v[r.offset] = v[tape.records[r.a].offset] + v[tape.records[r.b].offset];
            break;
        case SUB:
            v[r.offset] = v[tape.records[r.a].offset] - v[tape.records[r.b].offset];
            break;
        case MUL:
            v[r.offset] = v[tape.records[r.a].offset] * v[tape.records[r.b].offset];
            break;
        case MATVEC: {
            int beta_offset = tape.records[r.a].offset;
            for (int row = 0; row < r.X->rows; row++) {
                double total = 0.0;
                for (int col = 0; col < r.X->cols; col++) {
                    total += at(*r.X, row, col) * v[beta_offset + col];
                }
                v[r.offset + row] = total;
            }
            break;
        }
        case SOFTPLUS: {
            int in_offset = tape.records[r.a].offset;
            for (int k = 0; k < r.size; k++) {
                double t = v[in_offset + k];
                // log(1 + e^t), rearranged so e^t never overflows and log1p keeps precision when e^-|t| is tiny
                v[r.offset + k] = std::max(t, 0.0) + std::log1p(std::exp(-std::fabs(t)));
            }
            break;
        }
        case SUM: {
            const Record& in = tape.records[r.a];
            double total = 0.0;
            for (int k = 0; k < in.size; k++) {
                total += v[in.offset + k];
            }
            v[r.offset] = total;
            break;
        }
        case DOT: {
            const Record& ra = tape.records[r.a];
            const Record& rb = tape.records[r.b];
            double total = 0.0;
            for (int k = 0; k < ra.size; k++) {
                total += v[ra.offset + k] * v[rb.offset + k];
            }
            v[r.offset] = total;
            break;
        }
    }
}

static TapeVar record_op(Tape& tape, Op op, int a, int b, const Matrix* X, int size) {
    TapeVar out = append_record(tape, op, a, b, X, size);
    forward_record(tape, out.index);
    return out;
}

TapeVar input(Tape& tape, double x) {
    TapeVar v = append_record(tape, INPUT, -1, -1, nullptr, 1);
    tape.values[tape.records[v.index].offset] = x;
    return v;
}

// one record for the whole vector, so a vector operation can refer to all of it by a single input index
TapeVar input(Tape& tape, const Vector& x) {
    TapeVar v = append_record(tape, INPUT, -1, -1, nullptr, static_cast<int>(x.data.size()));
    std::copy(x.data.begin(), x.data.end(), tape.values.begin() + tape.records[v.index].offset);
    return v;
}

void set_input(const TapeVar& v, const Vector& x) {
    const Record& r = v.tape->records[v.index];
    // only inputs may be overwritten
    assert(r.op == INPUT);
    assert(r.size == static_cast<int>(x.data.size()));
    std::copy(x.data.begin(), x.data.end(), v.tape->values.begin() + r.offset);
}

void clear(Tape& tape) {
    tape.records.clear();
    tape.values.clear();
    tape.grads.clear();
}

double value(const TapeVar& v) {
    const Record& r = v.tape->records[v.index];
    assert(r.size == 1);
    return v.tape->values[r.offset];
}

TapeVar operator+(const TapeVar& a, const TapeVar& b) {
    assert(a.tape == b.tape);
    return record_op(*a.tape, ADD, a.index, b.index, nullptr, 1);
}

TapeVar operator-(const TapeVar& a, const TapeVar& b) {
    assert(a.tape == b.tape);
    return record_op(*a.tape, SUB, a.index, b.index, nullptr, 1);
}

TapeVar operator*(const TapeVar& a, const TapeVar& b) {
    assert(a.tape == b.tape);
    return record_op(*a.tape, MUL, a.index, b.index, nullptr, 1);
}

TapeVar matvec(const Matrix& X, const TapeVar& beta) {
    assert(beta.tape->records[beta.index].size == X.cols);
    return record_op(*beta.tape, MATVEC, beta.index, -1, &X, X.rows);
}

TapeVar softplus(const TapeVar& v) {
    return record_op(*v.tape, SOFTPLUS, v.index, -1, nullptr, v.tape->records[v.index].size);
}

TapeVar sum(const TapeVar& v) {
    return record_op(*v.tape, SUM, v.index, -1, nullptr, 1);
}

TapeVar dot(const TapeVar& a, const TapeVar& b) {
    assert(a.tape == b.tape);
    assert(a.tape->records[a.index].size == a.tape->records[b.index].size);
    return record_op(*a.tape, DOT, a.index, b.index, nullptr, 1);
}

void forward(Tape& tape) {
    for (int i = 0; i < static_cast<int>(tape.records.size()); i++) {
        forward_record(tape, i);
    }
}

void backward(const TapeVar& output) {
    Tape& tape = *output.tape;
    
    // a gradient is only defined for a scalar output
    assert(tape.records[output.index].size == 1);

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
            case MATVEC: {
                const Matrix& X = *r.X;
                int beta_offset = tape.records[r.a].offset;
                // beta_bar += X^T z_bar, row by row so X is read in memory order
                for (int row = 0; row < X.rows; row++) {
                    double z_bar = tape.grads[r.offset + row];
                    for (int col = 0; col < X.cols; col++) {
                        tape.grads[beta_offset + col] += at(X, row, col) * z_bar;
                    }
                }
                break;
            }
            case SOFTPLUS: {
                int in_offset = tape.records[r.a].offset;
                // softplus'(t) is the sigmoid
                for (int k = 0; k < r.size; k++) {
                    double t = tape.values[in_offset + k];
                    tape.grads[in_offset + k] += tape.grads[r.offset + k] / (1.0 + std::exp(-t));
                }
                break;
            }
            case SUM: {
                const Record& in = tape.records[r.a];
                for (int k = 0; k < in.size; k++) {
                    tape.grads[in.offset + k] += g;
                }
                break;
            }
            case DOT: {
                const Record& ra = tape.records[r.a];
                const Record& rb = tape.records[r.b];
                // elementwise MUL rule; when a and b are the same record both lines add to it, giving 2a
                for (int k = 0; k < ra.size; k++) {
                    tape.grads[ra.offset + k] += tape.values[rb.offset + k] * g;
                    tape.grads[rb.offset + k] += tape.values[ra.offset + k] * g;
                }
                break;
            }
        }
    }
}

double grad(const TapeVar& v) {
    const Record& r = v.tape->records[v.index];
    assert(r.size == 1);
    return v.tape->grads[r.offset];
}

// every value recomputed in stored order, then backward (which zeros every gradient first)
void replay(const TapeVar& input_var, const Vector& x, const TapeVar& output) {
    assert(input_var.tape == output.tape);
    set_input(input_var, x);
    forward(*output.tape);
    backward(output);
}
