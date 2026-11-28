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
    // tape rebuilt at beta0 is the reference, as in check 3
    Vector reference{std::vector<double>(d, 0.0)};
    run_once(c, TAPE, beta0, reference);
    std::vector<Measurement> measurements = run_repetitions(c, beta0, reference, grad_out, repetitions);
    for (const Measurement& m : measurements) {
        // a wrong gradient means the timed batch did not do the real computation, so its time means nothing
        if (m.max_error > 1e-12) {
            std::printf("rep %d, position %d, %s: gradient differs from the reference by %g: no timings produced\n", m.rep, m.position, names[m.condition], m.max_error);
            return 1;
        }
        // a short batch means timer noise could matter, so the run is invalid rather than reported
        if (m.batch_ns < min_batch_ns) {
            std::printf("rep %d, position %d, %s: batch took %lld ns, under the %lld ns minimum: no timings produced\n", m.rep, m.position, names[m.condition], m.batch_ns, min_batch_ns);
            return 1;
        }
    }

    for (int condition = 0; condition < 4; condition++) {
        long long fastest = -1;
        long long slowest = -1;
        for (const Measurement& m : measurements) {
            if (m.condition != condition) {
                continue;
            }
            if (fastest < 0 || m.batch_ns < fastest) {
                fastest = m.batch_ns;
            }
            if (m.batch_ns > slowest) {
                slowest = m.batch_ns;
            }
        }
        std::printf("%s: %d batches of K = %d, %.2f to %.2f us per call\n", names[condition], repetitions, batch_k, fastest / 1000.0 / batch_k, slowest / 1000.0 / batch_k);
    }

    return 0;
}
