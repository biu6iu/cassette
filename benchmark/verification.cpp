#include "verification.h"

#include "check.h"
#include "finite_difference.h"
#include "model/model.h"

static const char* names[] = {"graph", "graph_reused", "tape", "tape_reused"};

static void add_row(std::vector<VerificationRow>& rows, const std::string& check, const std::string& conditions, double error, double tolerance) {
    std::string label = check + ": " + conditions;
    bool passed = check_close(label.c_str(), 0.0, error, tolerance);
    rows.push_back(VerificationRow{check, conditions, error, tolerance, passed});
}

// central_difference takes a plain function of beta only, so the data it needs is reached through these
static const Data* fd_data;
static double fd_tau;

static double log_posterior_at(const Vector& beta) {
    return log_posterior(fd_data->X, fd_data->y, beta, fd_tau);
}

bool run_verification(Conditions& c, const Data& data, double tau, const Vector& beta0, std::vector<VerificationRow>& rows) {
    // the reused conditions were recorded at a different point, so these are real replays at beta0
    Vector gradients[4];
    for (int i = 0; i < 4; i++) {
        gradients[i] = Vector{std::vector<double>(beta0.data.size())};
        run_once(c, static_cast<Condition>(i), beta0, gradients[i]);
    }

    Vector closed_form = log_posterior_gradient(data.X, data.y, beta0, tau);
    for (int i = 0; i < 4; i++) {
        add_row(rows, "closed form", names[i], max_relative_error(closed_form, gradients[i]), 1e-10);
    }

    fd_data = &data;
    fd_tau = tau;
    Vector estimate{std::vector<double>(beta0.data.size())};
    for (int j = 0; j < static_cast<int>(beta0.data.size()); j++) {
        estimate.data[j] = central_difference(log_posterior_at, beta0, j, 1e-6);
    }
    add_row(rows, "finite differences", "closed form", max_relative_error(estimate, closed_form), 1e-6);
    for (int i = 0; i < 4; i++) {
        add_row(rows, "finite differences", names[i], max_relative_error(estimate, gradients[i]), 1e-6);
    }

    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            add_row(rows, "across conditions", std::string(names[i]) + " vs " + names[j], max_relative_error(gradients[i], gradients[j]), 1e-12);
        }
    }

    bool all_passed = true;
    for (const VerificationRow& row : rows) {
        all_passed = all_passed && row.passed;
    }
    return all_passed;
}
