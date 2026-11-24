#include "logistic_regression.h"

#include <algorithm>
#include <cassert>
#include <cmath>

double sigmoid(double t) {
    return 1.0 / (1.0 + std::exp(-t));
}

// log(1 + e^t), rearranged so e^t never overflows and log1p keeps precision when e^-|t| is tiny
double softplus(double t) {
    return std::max(t, 0.0) + std::log1p(std::exp(-std::fabs(t)));
}

double log_posterior(const Matrix& X, const Vector& y, const Vector& beta, double tau) {
    assert(static_cast<int>(y.data.size()) == X.rows);

    Vector eta = matvec(X, beta);

    double log_likelihood = 0.0;
    for (int i = 0; i < X.rows; i++) {
        log_likelihood += y.data[i] * eta.data[i] - softplus(eta.data[i]);
    }

    double sum_squares = 0.0;
    for (int j = 0; j < X.cols; j++) {
        sum_squares += beta.data[j] * beta.data[j];
    }

    return log_likelihood - sum_squares / (2.0 * tau * tau);
}

Vector log_posterior_gradient(const Matrix& X, const Vector& y, const Vector& beta, double tau) {
    assert(static_cast<int>(y.data.size()) == X.rows);

    Vector eta = matvec(X, beta);

    Vector residual{std::vector<double>(X.rows)};
    for (int i = 0; i < X.rows; i++) {
        residual.data[i] = y.data[i] - sigmoid(eta.data[i]);
    }

    return subtract(matvec_transpose(X, residual), scale(1.0 / (tau * tau), beta));
}
