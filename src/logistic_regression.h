#pragma once

#include "linalg.h"

double softplus(double t);

double log_posterior(const Matrix& X, const Vector& y, const Vector& beta, double tau);
