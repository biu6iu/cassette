#include "conditions.h"

#include <algorithm>
#include <cassert>

#include "model/model_graph.h"
#include "model/model_tape.h"

void setup_conditions(Conditions& c, const Data& data, double tau, const Vector& record_point) {
    c.data = &data;
    c.tau = tau;

    c.reused_tape_beta = input(c.reused_tape, record_point);
    c.reused_tape_lp = tape_log_posterior(data.X, data.y, c.reused_tape_beta, tau);

    c.reused_graph_beta = input(record_point);
    c.reused_graph_lp = graph_log_posterior(data.X, data.y, c.reused_graph_beta, tau);
    c.reused_graph_order = topological_order(c.reused_graph_lp);
}

static void copy_tape_gradient(const TapeVar& beta, Vector& grad_out) {
    const Tape& tape = *beta.tape;
    int offset = tape.records[beta.index].offset;
    std::copy(tape.grads.begin() + offset, tape.grads.begin() + offset + grad_out.data.size(), grad_out.data.begin());
}

// one gradient evaluation
void run_once(Conditions& c, Condition condition, const Vector& beta, Vector& grad_out) {
    assert(grad_out.data.size() == beta.data.size());
    const Matrix& X = c.data->X;
    const Vector& y = c.data->y;

    switch (condition) {
        case GRAPH: {
            GraphVar graph_beta = input(beta);
            backward(graph_log_posterior(X, y, graph_beta, c.tau));
            std::copy(graph_beta.node->grad.begin(), graph_beta.node->grad.end(), grad_out.data.begin());
            break;
        }
        case GRAPH_REUSED: {
            replay(c.reused_graph_beta, beta, c.reused_graph_order);
            std::copy(c.reused_graph_beta.node->grad.begin(), c.reused_graph_beta.node->grad.end(), grad_out.data.begin());
            break;
        }
        case TAPE: {
            clear(c.tape);
            TapeVar tape_beta = input(c.tape, beta);
            backward(tape_log_posterior(X, y, tape_beta, c.tau));
            copy_tape_gradient(tape_beta, grad_out);
            break;
        }
        case TAPE_REUSED: {
            replay(c.reused_tape_beta, beta, c.reused_tape_lp);
            copy_tape_gradient(c.reused_tape_beta, grad_out);
            break;
        }
    }
}
