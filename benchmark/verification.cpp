#include "verification.h"

#include "check.h"
#include "finite_difference.h"
#include "model/model.h"

static const Condition all_conditions[] = {GRAPH, GRAPH_REUSED, TAPE, TAPE_REUSED};
static const char* check_1_names[] = {
    "check 1: graph gradient matches the closed form",
    "check 1: graph reused gradient matches the closed form",
    "check 1: tape gradient matches the closed form",
    "check 1: tape reused gradient matches the closed form",
};

bool check_closed_form(Conditions& c, const Vector& beta0) {
    Vector expected = log_posterior_gradient(c.data->X, c.data->y, beta0, c.tau);
    Vector gradient{std::vector<double>(beta0.data.size())};
    bool passed = true;
    for (int i = 0; i < 4; i++) {
        run_once(c, all_conditions[i], beta0, gradient);
        passed = check_close(check_1_names[i], 0.0, max_relative_error(expected, gradient), 1e-10) && passed;
    }
    return passed;
}

// central_difference takes a plain function of beta only, so the data it needs is reached through these
static const Data* fd_data;
static double fd_tau;

static double log_posterior_at(const Vector& beta) {
    return log_posterior(fd_data->X, fd_data->y, beta, fd_tau);
}

bool check_finite_differences(const Data& data, double tau, const Vector& beta0) {
    fd_data = &data;
    fd_tau = tau;
    Vector gradient = log_posterior_gradient(data.X, data.y, beta0, tau);
    Vector estimate{std::vector<double>(beta0.data.size())};
    for (int j = 0; j < static_cast<int>(beta0.data.size()); j++) {
        estimate.data[j] = central_difference(log_posterior_at, beta0, j, 1e-6);
    }
    return check_close("check 2: closed-form gradient matches finite differences", 0.0, max_relative_error(estimate, gradient), 1e-6);
}

// tape rebuilt is the reference so agreement with it means all four agree with each other
static const Condition others[] = {GRAPH, GRAPH_REUSED, TAPE_REUSED};
static const char* check_3_names[] = {
    "check 3: graph agrees with tape",
    "check 3: graph reused agrees with tape",
    "check 3: tape reused agrees with tape",
};

// the reused conditions were recorded at a different point, so matching at beta0 needs a real replay
bool check_conditions(Conditions& c, const Vector& beta0) {
    Vector reference{std::vector<double>(beta0.data.size())};
    run_once(c, TAPE, beta0, reference);
    Vector gradient{std::vector<double>(beta0.data.size())};
    bool passed = true;
    for (int i = 0; i < 3; i++) {
        run_once(c, others[i], beta0, gradient);
        passed = check_close(check_3_names[i], 0.0, max_relative_error(reference, gradient), 1e-12) && passed;
    }
    return passed;
}

bool run_verification(Conditions& c, const Data& data, double tau, const Vector& beta0) {
    bool check_1 = check_closed_form(c, beta0);
    bool check_2 = check_finite_differences(data, tau, beta0);
    bool check_3 = check_conditions(c, beta0);
    return check_1 && check_2 && check_3;
}
