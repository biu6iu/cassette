#include "statistics.h"

#include <algorithm>
#include <cassert>

double median(std::vector<double> values) {
    assert(!values.empty());
    std::sort(values.begin(), values.end());
    std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) {
        return values[middle];
    }
    return (values[middle - 1] + values[middle]) / 2.0;
}

Interval percentile_interval(std::vector<double> values) {
    assert(!values.empty());
    std::sort(values.begin(), values.end());
    std::size_t dropped = static_cast<std::size_t>(0.025 * values.size());
    return Interval{values[dropped], values[values.size() - 1 - dropped]};
}

bool supported(Interval interval) {
    return interval.lower > 1.0;
}
