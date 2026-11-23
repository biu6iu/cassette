#include "tape.h"

#include <cassert>

Var input(Tape& tape, double x) {
    int offset = static_cast<int>(tape.values.size());
    tape.records.push_back(Record{INPUT, offset, 1});
    tape.values.push_back(x);
    tape.grads.push_back(0.0);
    return Var{&tape, static_cast<int>(tape.records.size()) - 1};
}

double value(const Var& v) {
    const Record& r = v.tape->records[v.index];
    assert(r.size == 1);
    return v.tape->values[r.offset];
}
