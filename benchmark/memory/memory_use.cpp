#include "memory_use.h"

#include "allocator.h"

MemoryUse measure_call(Conditions& c, Condition condition, const Vector& beta, Vector& grad_out) {
    long long live_before = live_bytes;
    long long allocs_before = alloc_count;
    // restart the peak from the current level so it only sees this call
    peak_bytes = live_bytes;
    run_once(c, condition, beta, grad_out);
    return MemoryUse{alloc_count - allocs_before, peak_bytes - live_before};
}
