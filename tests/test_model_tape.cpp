#include "check.h"
#include "logistic_regression.h"
#include "model_tape.h"

int main() {
    // same small problem as test_logistic_regression, so the plain functions give the expected answers
    Matrix X = make_matrix(3, 2);
    X.data = { 1.0,  2.0,
              -1.0,  0.5,
               0.0, -3.0};
    Vector y{{1.0, 0.0, 1.0}};
    Vector beta_point{{0.5, -1.0}};
    double tau = 2.0;

    Tape tape;
    Var beta = input(tape, beta_point);
    Var lp = tape_log_posterior(X, y, beta, tau);
    // inputs beta, y, c; then MATVEC, DOT, SOFTPLUS, SUM, DOT, MUL, SUB, SUB
    check_close("tape log-posterior records 11 operations", 11.0, tape.records.size(), 0.0);
    check_close("tape log-posterior value matches the plain one", log_posterior(X, y, beta_point, tau), value(lp), 1e-14);

    backward(lp);
    Vector expected = log_posterior_gradient(X, y, beta_point, tau);
    int beta_offset = tape.records[beta.index].offset;
    for (int j = 0; j < 2; j++) {
        check_close("tape gradient matches the closed form", expected.data[j], tape.grads[beta_offset + j], 1e-14);
    }

    return failure_count() == 0 ? 0 : 1;
}
