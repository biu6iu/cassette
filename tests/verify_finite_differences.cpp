#include <cstdint>

#include "check.h"
#include "data_gen.h"
#include "finite_difference.h"
#include "logistic_regression.h"

const int n = 1000;
const int d = 32;
const double tau = 1.0;
const std::uint64_t data_seed = 20261124;
const std::uint64_t beta0_seed = 20261125;

// file scope because central_difference takes a plain function of beta only
static Data data = generate_data(n, d, tau, data_seed);

double log_posterior_at(const Vector& beta) {
    return log_posterior(data.X, data.y, beta, tau);
}

int main() {
    // max_relative_error on hand-computed cases, before trusting it
    check_close("max_relative_error of equal vectors is 0", 0.0, max_relative_error(Vector{{3.0, -4.0}}, Vector{{3.0, -4.0}}), 0.0);
    // largest difference 0.5 (second component) over largest |expected| 4
    check_close("max_relative_error divides by the largest component", 0.125,
                max_relative_error(Vector{{3.0, -4.0}}, Vector{{3.1, -3.5}}), 1e-15);
    // a 0.01 miss on a 0.001 component is 10x on its own, but small next to the 4
    check_close("max_relative_error ignores a near-zero component's own scale", 0.0025,
                max_relative_error(Vector{{0.001, 4.0}}, Vector{{0.011, 4.0}}), 1e-12);

    Vector beta0 = sample_prior(d, tau, beta0_seed);
    Vector gradient = log_posterior_gradient(data.X, data.y, beta0, tau);

    Vector estimate{std::vector<double>(d)};
    for (int j = 0; j < d; j++) {
        estimate.data[j] = central_difference(log_posterior_at, beta0, j, 1e-6);
    }
    check_close("check 2: closed-form gradient matches finite differences", 0.0, max_relative_error(estimate, gradient), 1e-6);

    return failure_count() == 0 ? 0 : 1;
}
