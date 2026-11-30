#pragma once

#include <istream>
#include <string>
#include <vector>

struct TimingData {
    std::vector<std::string> header_lines;
    int batch_k = 0;
    int repetitions = 0;
    long long min_batch_ns = 0;
    bool git_dirty = false;
    // microseconds per call, indexed graph, graph_reused, tape, tape_reused
    std::vector<double> us_per_call[4];
};

// prints the reason and returns false if the file must not be analysed
bool read_timing_csv(std::istream& in, TimingData& data);
