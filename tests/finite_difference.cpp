#include "finite_difference.h"

#include <cassert>

double central_difference(double (*f)(const Vector&), const Vector& x, int j, double h) {
    assert(j >= 0 && j < static_cast<int>(x.data.size()));
    Vector plus = x;
    Vector minus = x;
    plus.data[j] += h;
    minus.data[j] -= h;
    // the stored step differs slightly from 2h after rounding, so divide by the real one
    double step = plus.data[j] - minus.data[j];
    return (f(plus) - f(minus)) / step;
}
