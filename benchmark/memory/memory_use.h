#pragma once

#include "conditions.h"
#include "linalg.h"

struct MemoryUse {
    long long allocs;
    long long peak_bytes;
};

// allocations and peak extra bytes during one run_once; warm the condition up first so this is a steady-state call
MemoryUse measure_call(Conditions& c, Condition condition, const Vector& beta, Vector& grad_out);
