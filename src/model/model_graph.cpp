#include "model/model_graph.h"

GraphVar graph_log_posterior(const Matrix& X, const Vector& y, const GraphVar& beta, double tau) {
    GraphVar y_var = input(y);
    GraphVar c = input(1.0 / (2.0 * tau * tau));

    GraphVar eta = matvec(X, beta);
    GraphVar y_dot_eta = dot(y_var, eta);
    GraphVar softplus_sum = sum(softplus(eta));
    GraphVar prior = c * dot(beta, beta);
    return y_dot_eta - softplus_sum - prior;
}
