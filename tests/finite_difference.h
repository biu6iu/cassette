#pragma once

#include "linalg.h"

double central_difference(double (*f)(const Vector&), const Vector& x, int j, double h);
