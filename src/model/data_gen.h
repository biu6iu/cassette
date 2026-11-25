#pragma once

#include <cstdint>

#include "linalg.h"

struct Data {
    Matrix X;
    Vector beta_true;
    Vector y;
};

Data generate_data(int n, int d, double tau, std::uint64_t seed);
Vector sample_prior(int d, double tau, std::uint64_t seed);
