#pragma once

#include "conditions.h"
#include "linalg.h"

void warm_up(Conditions& c, Condition condition, const Vector& beta, Vector& grad_out);
long long time_batch(Conditions& c, Condition condition, const Vector& beta, Vector& grad_out, int k);
int calibrate_k(Conditions& c, const Vector& beta, Vector& grad_out);
