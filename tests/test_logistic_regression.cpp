#include <cmath>

#include "check.h"
#include "logistic_regression.h"

// only safe for moderate t, which is why softplus exists
double naive_softplus(double t) {
    return std::log(1.0 + std::exp(t));
}

int main() {
    // softplus: agrees with the naive formula where that formula is safe
    check_close("softplus(0) = log 2", std::log(2.0), softplus(0.0), 1e-15);
    check_close("softplus(2.5) matches naive", naive_softplus(2.5), softplus(2.5), 1e-14);
    check_close("softplus(-2.5) matches naive", naive_softplus(-2.5), softplus(-2.5), 1e-14);

    // softplus: stable where the naive formula fails
    // naive overflows to inf: e^1000 is beyond the largest double
    check_close("softplus(1000) = 1000", 1000.0, softplus(1000.0), 1e-15);
    // naive gives 0: 1 + e^-50 rounds to exactly 1
    check_close("softplus(-50) = e^-50", std::exp(-50.0), softplus(-50.0), 1e-12);

    // log_posterior: at beta = 0, every eta is 0 and the prior term vanishes, so the answer is -n log 2
    Matrix X = make_matrix(3, 2);
    X.data = { 1.0,  2.0,
              -1.0,  0.5,
               0.0, -3.0};
    Vector y{{1.0, 0.0, 1.0}};
    check_close("log_posterior at beta = 0 is -n log 2", -3.0 * std::log(2.0),
                log_posterior(X, y, Vector{{0.0, 0.0}}, 1.0), 1e-15);

    // log_posterior: beta = (0.5, -1), tau = 2, so eta = X beta = (-1.5, -1, 3) and ||beta||^2 = 1.25
    double expected = (1.0 * -1.5 - naive_softplus(-1.5))
                    + (0.0 * -1.0 - naive_softplus(-1.0))
                    + (1.0 *  3.0 - naive_softplus(3.0))
                    - 1.25 / (2.0 * 2.0 * 2.0);
    check_close("log_posterior hand-computed", expected, log_posterior(X, y, Vector{{0.5, -1.0}}, 2.0), 1e-14);

    // gradient: at beta = 0, every sigmoid is 1/2 and the prior term vanishes, so the answer is X^T (y - 1/2)
    // X^T (0.5, -0.5, 0.5) = (1*0.5 - 1*-0.5 + 0*0.5, 2*0.5 + 0.5*-0.5 - 3*0.5)
    Vector grad_at_zero = log_posterior_gradient(X, y, Vector{{0.0, 0.0}}, 1.0);
    check_close("gradient at beta = 0, component 0", 1.0, grad_at_zero.data[0], 1e-15);
    check_close("gradient at beta = 0, component 1", -0.75, grad_at_zero.data[1], 1e-15);

    // gradient: same beta and tau as above, so eta = (-1.5, -1, 3) and beta / tau^2 = (0.125, -0.25)
    double r0 = 1.0 - sigmoid(-1.5);
    double r1 = 0.0 - sigmoid(-1.0);
    double r2 = 1.0 - sigmoid(3.0);
    Vector grad = log_posterior_gradient(X, y, Vector{{0.5, -1.0}}, 2.0);
    check_close("gradient hand-computed, component 0", 1.0 * r0 - 1.0 * r1 + 0.0 * r2 - 0.125, grad.data[0], 1e-14);
    check_close("gradient hand-computed, component 1", 2.0 * r0 + 0.5 * r1 - 3.0 * r2 + 0.25, grad.data[1], 1e-14);

    return failure_count() == 0 ? 0 : 1;
}
