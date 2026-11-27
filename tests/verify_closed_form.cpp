#include "check.h"
#include "config.h"
#include "model/data_gen.h"
#include "model/model.h"
#include "model/model_graph.h"
#include "model/model_tape.h"

int main() {
    Data data = generate_data(n, d, tau, data_seed);
    Vector beta0 = sample_prior(d, tau, beta0_seed);
    Vector expected = log_posterior_gradient(data.X, data.y, beta0, tau);

    Tape tape;
    TapeVar beta = input(tape, beta0);
    backward(tape_log_posterior(data.X, data.y, beta, tau));
    int beta_offset = tape.records[beta.index].offset;
    Vector tape_gradient{std::vector<double>(tape.grads.begin() + beta_offset, tape.grads.begin() + beta_offset + d)};

    check_close("check 1: tape gradient matches the closed form", 0.0, max_relative_error(expected, tape_gradient), 1e-10);

    GraphVar graph_beta = input(beta0);
    backward(graph_log_posterior(data.X, data.y, graph_beta, tau));
    Vector graph_gradient{graph_beta.node->grad};
    check_close("check 1: graph gradient matches the closed form", 0.0, max_relative_error(expected, graph_gradient), 1e-10);

    return failure_count() == 0 ? 0 : 1;
}
