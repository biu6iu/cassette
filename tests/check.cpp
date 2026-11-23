#include "check.h"

#include <cmath>
#include <cstdio>

static int failures = 0;

void check_close(const char* name, double expected, double actual, double rel_tol) {
    double err = std::fabs(actual - expected);
    // relative error is undefined when expected is 0, so fall back to absolute error
    if (expected != 0.0) {
        err /= std::fabs(expected);
    }

    // written so that a NaN error fails, since every comparison with NaN is false
    if (err <= rel_tol) {
        std::printf("PASS %s\n", name);
    } else {
        std::printf("FAIL %s: expected %.17g, got %.17g, error %.3g > %.3g\n",
                    name, expected, actual, err, rel_tol);
        failures++;
    }
}

int failure_count() { 
    return failures; 
}
