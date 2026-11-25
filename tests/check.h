#pragma once

#include "linalg.h"

void check_close(const char* name, double expected, double actual, double rel_tol);
int failure_count();

double max_relative_error(const Vector& expected, const Vector& actual);
