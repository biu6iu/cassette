#include <cstdio>
#include <cstring>

#include "conditions.h"
#include "config.h"
#include "model/data_gen.h"
#include "timing.h"
#include "verification.h"

int main(int argc, char** argv) {
    Data data = generate_data(n, d, tau, data_seed);
    Vector beta0 = sample_prior(d, tau, beta0_seed);
    Conditions c;
    setup_conditions(c, data, tau, sample_prior(d, tau, replay_seed));

    // all three run even if one fails, so the output shows every problem at once
    bool check_1 = check_closed_form(c, beta0);
    bool check_2 = check_finite_differences(data, tau, beta0);
    bool check_3 = check_conditions(c, beta0);
    if (!(check_1 && check_2 && check_3)) {
        std::printf("verification failed: no timings produced\n");
        return 1;
    }
    std::printf("verification passed\n");

    Vector grad_out{std::vector<double>(d, 0.0)};
    // run once to calibrate K
    if (argc > 1 && std::strcmp(argv[1], "--calibrate") == 0) {
        std::printf("calibrated K = %d (copy into batch_k in src/config.h)\n", calibrate_k(c, beta0, grad_out));
        return 0;
    }

    const char* names[] = {"graph", "graph reused", "tape", "tape reused"};
    Condition conditions[] = {GRAPH, GRAPH_REUSED, TAPE, TAPE_REUSED};
    for (int i = 0; i < 4; i++) {
        warm_up(c, conditions[i], beta0, grad_out);
        long long batch_ns = time_batch(c, conditions[i], beta0, grad_out, batch_k);
        // a short batch means timer noise could matter, so the run is invalid rather than reported
        if (batch_ns < min_batch_ns) {
            std::printf("%s: batch took %lld ns, under the %lld ns minimum: no timings produced\n", names[i], batch_ns, min_batch_ns);
            return 1;
        }
        std::printf("%s: K = %d, batch %lld ns, %.2f us per call\n", names[i], batch_k, batch_ns, batch_ns / 1000.0 / batch_k);
    }

    return 0;
}
