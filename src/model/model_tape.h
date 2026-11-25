#pragma once

#include "linalg.h"
#include "tape.h"

Var tape_log_posterior(const Matrix& X, const Vector& y, const Var& beta, double tau);
