#pragma once

#include "conditions.h"
#include "linalg.h"

struct MemoryUse {
    long long allocs;
    long long peak_bytes;
};

// allocations and peak extra bytes during one run_once
MemoryUse measure_call(Conditions& c, Condition condition, const Vector& beta, Vector& grad_out);

// bytes the condition's recording keeps alive between calls
long long retained_bytes(const Data& data, double tau, Condition condition, const Vector& record_point, const Vector& beta, Vector& grad_out);

// length of the recording one evaluation runs over: tape records or graph nodes, inputs included
int count_ops(const Data& data, double tau, Condition condition, const Vector& record_point);
