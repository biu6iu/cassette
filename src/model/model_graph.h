#pragma once

#include "graph.h"
#include "linalg.h"

GraphVar graph_log_posterior(const Matrix& X, const Vector& y, const GraphVar& beta, double tau);
