#include "check.h"
#include "config.h"
#include "model/data_gen.h"
#include "model/model_graph.h"
#include "model/model_tape.h"

int main() {
    Data data = generate_data(n, d, tau, data_seed);
    Vector beta0 = sample_prior(d, tau, beta0_seed);
    // the reused conditions are recorded at a different point, so reaching beta0 needs a real replay
    Vector record_point = sample_prior(d, tau, replay_seed);

    Tape tape;
    TapeVar tape_beta = input(tape, beta0);
    backward(tape_log_posterior(data.X, data.y, tape_beta, tau));
    int tape_offset = tape.records[tape_beta.index].offset;
    Vector tape_rebuilt{std::vector<double>(tape.grads.begin() + tape_offset, tape.grads.begin() + tape_offset + d)};

    Tape reused;
    TapeVar reused_beta = input(reused, record_point);
    TapeVar reused_lp = tape_log_posterior(data.X, data.y, reused_beta, tau);
    replay(reused_beta, beta0, reused_lp);
    int reused_offset = reused.records[reused_beta.index].offset;
    Vector tape_reused{std::vector<double>(reused.grads.begin() + reused_offset, reused.grads.begin() + reused_offset + d)};

    GraphVar graph_beta = input(beta0);
    backward(graph_log_posterior(data.X, data.y, graph_beta, tau));
    Vector graph_rebuilt{graph_beta.node->grad};

    GraphVar graph_reused_beta = input(record_point);
    GraphVar graph_reused_lp = graph_log_posterior(data.X, data.y, graph_reused_beta, tau);
    replay(graph_reused_beta, beta0, topological_order(graph_reused_lp));
    Vector graph_reused{graph_reused_beta.node->grad};

    // tape rebuilt is the reference; agreement with it means all four agree with each other
    check_close("check 3: tape reused agrees with tape rebuilt", 0.0, max_relative_error(tape_rebuilt, tape_reused), 1e-12);
    check_close("check 3: graph rebuilt agrees with tape rebuilt", 0.0, max_relative_error(tape_rebuilt, graph_rebuilt), 1e-12);
    check_close("check 3: graph reused agrees with tape rebuilt", 0.0, max_relative_error(tape_rebuilt, graph_reused), 1e-12);

    return failure_count() == 0 ? 0 : 1;
}
