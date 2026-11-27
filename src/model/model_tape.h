#pragma once

#include "linalg.h"
#include "tape.h"

TapeVar tape_log_posterior(const Matrix& X, const Vector& y, const TapeVar& beta, double tau);
