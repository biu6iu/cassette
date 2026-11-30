#include <cmath>

#include "check.h"

int main() {
    // max_relative_error on hand-computed cases, since every verification check relies on it
    check_close("max_relative_error of equal vectors is 0", 0.0, max_relative_error(Vector{{3.0, -4.0}}, Vector{{3.0, -4.0}}), 0.0);
    // largest difference 0.5 (second component) over largest |expected| 4
    check_close("max_relative_error divides by the largest component", 0.125,
                max_relative_error(Vector{{3.0, -4.0}}, Vector{{3.1, -3.5}}), 1e-15);
    // a 0.01 miss on a 0.001 component is 10x on its own, but small next to the 4
    check_close("max_relative_error ignores a near-zero component's own scale", 0.0025,
                max_relative_error(Vector{{0.001, 4.0}}, Vector{{0.011, 4.0}}), 1e-12);
    check_close("max_relative_error of a NaN gradient is NaN", 1.0,
                std::isnan(max_relative_error(Vector{{3.0, -4.0}}, Vector{{3.0, NAN}})) ? 1.0 : 0.0, 0.0);

    return failure_count() == 0 ? 0 : 1;
}
