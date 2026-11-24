#pragma once

#include <cstdint>

#include "linalg.h"

struct Data {
    Matrix X;
    Vector beta_true;
    Vector y;
};

double sigmoid(double t);

Data generate_data(int n, int d, double tau, std::uint64_t seed);
