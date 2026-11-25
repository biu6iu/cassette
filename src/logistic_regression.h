#pragma once

#include "linalg.h"

double sigmoid(double t);
double softplus(double t);

double log_posterior(const Matrix& X, const Vector& y, const Vector& beta, double tau);
Vector log_posterior_gradient(const Matrix& X, const Vector& y, const Vector& beta, double tau);
