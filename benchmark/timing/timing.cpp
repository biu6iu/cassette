#include "timing.h"

#include <algorithm>
#include <chrono>
#include <random>

#include "check.h"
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

// a new random order each repetition spreads slow drift, such as the processor heating up, over all four conditions
std::vector<Measurement> run_repetitions(Conditions& c, const Vector& beta, const Vector& reference, Vector& grad_out, int r) {
    for (Condition condition : all_conditions) {
        warm_up(c, condition, beta, grad_out);
    }
    std::mt19937_64 rng(shuffle_seed);
    std::vector<Condition> order = {GRAPH, GRAPH_REUSED, TAPE, TAPE_REUSED};
    std::vector<Measurement> measurements;
    for (int rep = 0; rep < r; rep++) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int position = 0; position < 4; position++) {
            long long batch_ns = time_batch(c, order[position], beta, grad_out, batch_k);
            // checked outside the timed region, so it costs nothing in batch_ns
            double max_error = max_relative_error(reference, grad_out);
            measurements.push_back({rep, position, order[position], batch_ns, max_error});
        }
    }
    return measurements;
}
