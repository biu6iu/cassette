#include "check.h"
#include "model/model.h"
#include "model/model_graph.h"

int main() {
    // same small problem as test_model_tape
    Matrix X = make_matrix(3, 2);
    X.data = { 1.0,  2.0,
              -1.0,  0.5,
               0.0, -3.0};
    Vector y{{1.0, 0.0, 1.0}};
    Vector beta_point{{0.5, -1.0}};
    double tau = 2.0;

    GraphVar beta = input(beta_point);
    GraphVar lp = graph_log_posterior(X, y, beta, tau);
    // the same 11 operations as the tape: beta, y, c, MATVEC, DOT, SOFTPLUS, SUM, DOT, MUL, SUB, SUB
    check_close("graph log-posterior has 11 nodes", 11.0, topological_order(lp).size(), 0.0);
    check_close("graph log-posterior value matches the plain one", log_posterior(X, y, beta_point, tau), value(lp), 1e-14);

    backward(lp);
    Vector expected = log_posterior_gradient(X, y, beta_point, tau);
    for (int j = 0; j < 2; j++) {
        check_close("graph gradient matches the closed form", expected.data[j], beta.node->grad[j], 1e-14);
    }

    return failure_count() == 0 ? 0 : 1;
}
