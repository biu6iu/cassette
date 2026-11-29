#pragma once

#include <vector>

#include "graph.h"
#include "linalg.h"
#include "model/data_gen.h"
#include "tape.h"

enum Condition {
    GRAPH,
    GRAPH_REUSED,
    TAPE,
    TAPE_REUSED,
};

struct Conditions {
    const Data* data;
    double tau;
    Tape tape;
    Tape reused_tape;
    TapeVar reused_tape_beta;
    TapeVar reused_tape_lp;
    GraphVar reused_graph_beta;
    GraphVar reused_graph_lp;
    std::vector<Node*> reused_graph_order;
};

// separate so the memory program can measure each recording on its own
void record_reused_tape(Conditions& c, const Vector& record_point);
void record_reused_graph(Conditions& c, const Vector& record_point);
void setup_conditions(Conditions& c, const Data& data, double tau, const Vector& record_point);
void run_once(Conditions& c, Condition condition, const Vector& beta, Vector& grad_out);
