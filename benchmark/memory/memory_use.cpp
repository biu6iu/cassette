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

long long retained_bytes(const Data& data, double tau, Condition condition, const Vector& record_point, const Vector& beta, Vector& grad_out) {
    // a fresh, empty set of engines, so no other condition's recording is counted
    Conditions fresh;
    fresh.data = &data;
    fresh.tau = tau;
    long long live_before = live_bytes;
    switch (condition) {
        // a rebuilt condition records during the call, so it keeps whatever is still live afterwards
        case GRAPH:
        case TAPE:
            run_once(fresh, condition, beta, grad_out);
            break;
        case GRAPH_REUSED:
            record_reused_graph(fresh, record_point);
            break;
        case TAPE_REUSED:
            record_reused_tape(fresh, record_point);
            break;
    }
    return live_bytes - live_before;
}
