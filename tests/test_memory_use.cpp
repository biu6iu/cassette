#include <string>

#include "allocator.h"
#include "check.h"
#include "conditions.h"
#include "config.h"
#include "memory_use.h"
#include "model/data_gen.h"
#include "timing.h"

int main() {
    Data data = generate_data(n, d, tau, data_seed);
    Vector beta0 = sample_prior(d, tau, beta0_seed);
    Vector record_point = sample_prior(d, tau, replay_seed);
    Conditions c;
    setup_conditions(c, data, tau, record_point);
    Vector grad_out{std::vector<double>(d, 0.0)};

    Condition conditions[] = {GRAPH, GRAPH_REUSED, TAPE, TAPE_REUSED};
    MemoryUse use[4];
    long long leftover[4];
    for (int i = 0; i < 4; i++) {
        warm_up(c, conditions[i], beta0, grad_out);
        long long live_before = live_bytes;
        use[i] = measure_call(c, conditions[i], beta0, grad_out);
        leftover[i] = live_bytes - live_before;
    }

    // a warm call must free everything it allocated, or the counts for the next call would drift
    check_close("graph leaves no memory behind after a call", 0.0, leftover[0], 0.0);
    check_close("graph reused leaves no memory behind after a call", 0.0, leftover[1], 0.0);
    check_close("tape leaves no memory behind after a call", 0.0, leftover[2], 0.0);
    check_close("tape reused leaves no memory behind after a call", 0.0, leftover[3], 0.0);

    // the reuse contract: a replay only writes into memory the recording already holds
    check_close("graph reused makes no allocations in a warm call", 0.0, use[1].allocs, 0.0);
    check_close("tape reused makes no allocations in a warm call", 0.0, use[3].allocs, 0.0);
    // the rebuilt graph creates new nodes every call, so a 0 here would mean the counter is not seeing them
    check_close("graph allocates in a warm call", 1.0, use[0].allocs > 0 ? 1.0 : 0.0, 0.0);
    check_close("graph has a peak above 0 in a warm call", 1.0, use[0].peak_bytes > 0 ? 1.0 : 0.0, 0.0);

    long long retained[4];
    for (int i = 0; i < 4; i++) {
        retained[i] = retained_bytes(data, tau, conditions[i], record_point, beta0, grad_out);
    }
    check_close("graph retains nothing between calls", 0.0, retained[0], 0.0);
    check_close("graph reused retains its recording", 1.0, retained[1] > 0 ? 1.0 : 0.0, 0.0);
    check_close("tape reused retains its recording", 1.0, retained[3] > 0 ? 1.0 : 0.0, 0.0);
    // both tapes record the same operations into empty vectors, so they must end up holding the same storage
    check_close("tape retains as much as tape reused", static_cast<double>(retained[3]), retained[2], 0.0);

    // hand count from the models: inputs beta, y and c, then matvec, dot, softplus, sum, dot, mul, sub, sub
    const char* names[] = {"graph", "graph reused", "tape", "tape reused"};
    for (int i = 0; i < 4; i++) {
        std::string label = std::string(names[i]) + " records 11 operations";
        check_close(label.c_str(), 11.0, count_ops(data, tau, conditions[i], record_point), 0.0);
    }

    return failure_count() == 0 ? 0 : 1;
}
