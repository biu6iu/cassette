#include "bootstrap.h"

#include <random>

#include "statistics.h"

Estimates estimate(const std::vector<double> times[4]) {
    Estimates e;
    for (int i = 0; i < 4; i++) {
        e.median[i] = median(times[i]);
    }
    e.s_graph_reuse = e.median[0] / e.median[1];
    e.s_tape_reuse = e.median[2] / e.median[3];
    e.s_tape_over_graph = e.median[1] / e.median[3];
    e.interaction = e.s_graph_reuse / e.s_tape_reuse;
    return e;
}

std::vector<Estimates> bootstrap(const std::vector<double> times[4], int replicates, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<Estimates> results;
    std::vector<double> resampled[4];
    for (int b = 0; b < replicates; b++) {
        for (int i = 0; i < 4; i++) {
            std::uint64_t r = times[i].size();
            resampled[i].clear();
            for (std::uint64_t j = 0; j < r; j++) {
                // not uniform_int_distribution, whose draws differ between standard libraries
                resampled[i].push_back(times[i][rng() % r]);
            }
        }
        results.push_back(estimate(resampled));
    }
    return results;
}
