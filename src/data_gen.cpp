#include "data_gen.h"

#include <random>

#include "logistic_regression.h"

// refer to data-generating process section in readme
Data generate_data(int n, int d, double tau, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> standard_normal(0.0, 1.0);

    Data data{
        make_matrix(n, d), 
        Vector{std::vector<double>(d)}, 
        Vector{std::vector<double>(n)}
    };

    // generate X and beta_true from standard norm dist 
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < d; j++) {
            at(data.X, i, j) = standard_normal(rng);
        }
    }
    for (int j = 0; j < d; j++) {
        data.beta_true.data[j] = tau * standard_normal(rng);
    }

    Vector eta = matvec(data.X, data.beta_true);

    // generate Y from using generated X and beta_true
    for (int i = 0; i < n; i++) {
        std::bernoulli_distribution outcome(sigmoid(eta.data[i]));
        data.y.data[i] = outcome(rng) ? 1.0 : 0.0;
    }
    return data;
}

// its own seed keeps the evaluation point independent of the data
Vector sample_prior(int d, double tau, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> standard_normal(0.0, 1.0);

    Vector beta{std::vector<double>(d)};
    for (int j = 0; j < d; j++) {
        beta.data[j] = tau * standard_normal(rng);
    }
    return beta;
}
