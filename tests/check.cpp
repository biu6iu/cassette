#include "check.h"

#include <cassert>
#include <cmath>
#include <cstdio>

static int failures = 0;

bool check_close(const char* name, double expected, double actual, double rel_tol) {
    double err = std::fabs(actual - expected);
    // relative error is undefined when expected is 0, so fall back to absolute error
    if (expected != 0.0) {
        err /= std::fabs(expected);
    }

    // written so that a NaN error fails, since every comparison with NaN is false
    if (err <= rel_tol) {
        std::printf("PASS %s\n", name);
        return true;
    }
    std::printf("FAIL %s: expected %.17g, got %.17g, error %.3g > %.3g\n",
                name, expected, actual, err, rel_tol);
    failures++;
    return false;
}

int failure_count() { 
    return failures; 
}

// relative to the largest component, so a component that happens to be near 0 cannot inflate the error
double max_relative_error(const Vector& expected, const Vector& actual) {
    assert(expected.data.size() == actual.data.size());

    double max_difference = 0.0;
    double max_expected = 0.0;
    for (size_t i = 0; i < expected.data.size(); i++) {
        double difference = std::fabs(actual.data[i] - expected.data[i]);
        // fmax skips NaN, so without this a NaN gradient would score an error of 0
        if (std::isnan(difference)) {
            return difference;
        }
        max_difference = std::fmax(max_difference, difference);
        max_expected = std::fmax(max_expected, std::fabs(expected.data[i]));
    }
    return max_difference / max_expected;
}
