#include <cstdio>

#include "conditions.h"
#include "config.h"
#include "memory_use.h"
#include "model/data_gen.h"
#include "timing.h"
#include "verification.h"

int main() {
    Data data = generate_data(n, d, tau, data_seed);
    Vector beta0 = sample_prior(d, tau, beta0_seed);
    Vector record_point = sample_prior(d, tau, replay_seed);
    Conditions c;
    setup_conditions(c, data, tau, record_point);

    if (!run_verification(c, data, tau, beta0)) {
        std::printf("verification failed: no memory measurements produced\n");
        return 1;
    }
    std::printf("verification passed\n");

    Vector grad_out{std::vector<double>(d, 0.0)};
    const char* names[] = {"graph", "graph reused", "tape", "tape reused"};
    Condition conditions[] = {GRAPH, GRAPH_REUSED, TAPE, TAPE_REUSED};
    std::printf("condition, allocs, peak_bytes, retained_bytes\n");
    for (Condition condition : conditions) {
        warm_up(c, condition, beta0, grad_out);
        MemoryUse use = measure_call(c, condition, beta0, grad_out);
        // reuse must record nothing per call, so an allocation here means the reuse contract is broken
        if ((condition == GRAPH_REUSED || condition == TAPE_REUSED) && use.allocs != 0) {
            std::printf("%s: %lld allocations in a warm call, but reuse must make none: no memory measurements produced\n", names[condition], use.allocs);
            return 1;
        }
        long long retained = retained_bytes(data, tau, condition, record_point, beta0, grad_out);
        std::printf("%s, %lld, %lld, %lld\n", names[condition], use.allocs, use.peak_bytes, retained);
    }
    return 0;
}
