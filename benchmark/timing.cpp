#include "timing.h"

#include <chrono>

#include "config.h"

static const Condition all_conditions[] = {GRAPH, GRAPH_REUSED, TAPE, TAPE_REUSED};

// the first calls include cache and allocator start-up effects, so get them out the way first
void warm_up(Conditions& c, Condition condition, const Vector& beta, Vector& grad_out) {
    for (int i = 0; i < warm_up_calls; i++) {
        run_once(c, condition, beta, grad_out);
    }
}

// one call is too short to time reliably so we time k calls together
long long time_batch(Conditions& c, Condition condition, const Vector& beta, Vector& grad_out, int k) {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    for (int i = 0; i < k; i++) {
        run_once(c, condition, beta, grad_out);
    }
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

// select K based on the smallest power of two whose batch lasts at least 2 * min_batch_ns for every condition
int calibrate_k(Conditions& c, const Vector& beta, Vector& grad_out) {
    for (Condition condition : all_conditions) {
        warm_up(c, condition, beta, grad_out);
    }
    int k = 1;
    while (true) {
        bool long_enough = true;
        for (Condition condition : all_conditions) {
            // double the floor so one fast batch among the R * 4 timed ones cannot fall under it and abort the run
            if (time_batch(c, condition, beta, grad_out, k) < 2 * min_batch_ns) {
                long_enough = false;
            }
        }
        if (long_enough) {
            return k;
        }
        k *= 2;
    }
}
