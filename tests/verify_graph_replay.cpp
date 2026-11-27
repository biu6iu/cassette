#include "check.h"
#include "config.h"
#include "model/data_gen.h"
#include "model/model_graph.h"

int main() {
    Data data = generate_data(n, d, tau, data_seed);

    // built and sorted once, then only replayed; reused_lp keeps the whole graph alive
    GraphVar reused_beta = input(sample_prior(d, tau, beta0_seed));
    GraphVar reused_lp = graph_log_posterior(data.X, data.y, reused_beta, tau);
    std::vector<Node*> order = topological_order(reused_lp);

    int mismatches = 0;
    for (int k = 0; k < replay_points; k++) {
        Vector beta = sample_prior(d, tau, replay_seed + k);
        replay(reused_beta, beta, order);

        GraphVar fresh_beta = input(beta);
        GraphVar fresh_lp = graph_log_posterior(data.X, data.y, fresh_beta, tau);
        backward(fresh_lp);

        if (value(reused_lp) != value(fresh_lp)) {
            mismatches++;
        }
        for (int j = 0; j < d; j++) {
            if (reused_beta.node->grad[j] != fresh_beta.node->grad[j]) {
                mismatches++;
            }
        }
    }

    // exact equality, so the count of differing numbers must be 0
    check_close("gate: replayed graph gradients equal fresh graphs exactly at 100 points", 0.0, mismatches, 0.0);

    return failure_count() == 0 ? 0 : 1;
}
