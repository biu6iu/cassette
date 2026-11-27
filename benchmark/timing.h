#pragma once

#include <vector>

#include "conditions.h"
#include "linalg.h"

struct Measurement {
    int rep;
    int position;
    Condition condition;
    long long batch_ns;
    double max_error;
};

void warm_up(Conditions& c, Condition condition, const Vector& beta, Vector& grad_out);
long long time_batch(Conditions& c, Condition condition, const Vector& beta, Vector& grad_out, int k);
int calibrate_k(Conditions& c, const Vector& beta, Vector& grad_out);
std::vector<Measurement> run_repetitions(Conditions& c, const Vector& beta, const Vector& reference, Vector& grad_out, int r);
