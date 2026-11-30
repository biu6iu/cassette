#pragma once

#include <cstdint>
#include <vector>

struct Estimates {
    double median[4];  // indexed graph, graph_reused, tape, tape_reused
    double s_graph_reuse;
    double s_tape_reuse;
    double s_tape_over_graph;
    double interaction;
};

Estimates estimate(const std::vector<double> times[4]);
// each replicate resamples every condition independently with replacement
std::vector<Estimates> bootstrap(const std::vector<double> times[4], int replicates, std::uint64_t seed);
