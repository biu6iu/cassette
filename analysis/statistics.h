#pragma once

#include <vector>

struct Interval {
    double lower;
    double upper;
};

double median(std::vector<double> values);
// 95% percentile interval: drops floor(0.025 * B) sorted values from each end, no interpolation
Interval percentile_interval(std::vector<double> values);
bool supported(Interval interval);
