#include "check.h"
#include "model/data_gen.h"

bool same_data(const Data& a, const Data& b) {
    return a.X.data == b.X.data && a.beta_true.data == b.beta_true.data && a.y.data == b.y.data;
}

int main() {
    const int n = 1000;
    const int d = 32;
    const double tau = 1.0;
    const std::uint64_t seed = 20261124;

    Data data = generate_data(n, d, tau, seed);

    // shapes
    check_close("X has n rows", n, data.X.rows, 0.0);
    check_close("X has d cols", d, data.X.cols, 0.0);
    check_close("X has n * d elements", n * d, data.X.data.size(), 0.0);
    check_close("beta_true has d elements", d, data.beta_true.data.size(), 0.0);
    check_close("y has n elements", n, data.y.data.size(), 0.0);

    int bad_y = 0;
    int ones = 0;
    for (double yi : data.y.data) {
        if (yi != 0.0 && yi != 1.0) {
            bad_y++;
        }
        if (yi == 1.0) {
            ones++;
        }
    }
    check_close("every y is 0 or 1", 0.0, bad_y, 0.0);
    // all 0s or all 1s would mean sigmoid or the Bernoulli draw is broken
    check_close("y has both outcomes", 1.0, ones > 0 && ones < n, 0.0);

    // reproducibility
    check_close("same seed gives identical data", 1.0, same_data(data, generate_data(n, d, tau, seed)), 0.0);
    check_close("different seed gives different data", 0.0, same_data(data, generate_data(n, d, tau, seed + 1)), 0.0);

    // sample_prior: shape and reproducibility
    Vector beta = sample_prior(d, tau, seed);
    check_close("sample_prior has d elements", d, beta.data.size(), 0.0);
    check_close("sample_prior: same seed gives identical draws", 1.0, beta.data == sample_prior(d, tau, seed).data, 0.0);
    check_close("sample_prior: different seed gives different draws", 0.0, beta.data == sample_prior(d, tau, seed + 1).data, 0.0);
    // tau scales every draw, so tau = 2 must give exactly twice the tau = 1 draws
    check_close("sample_prior scales by tau", 1.0, scale(2.0, beta).data == sample_prior(d, 2.0, seed).data, 0.0);

    return failure_count() == 0 ? 0 : 1;
}
