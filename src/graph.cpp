#include "graph.h"

#include <cassert>

GraphVar input(double x) {
    std::shared_ptr<Node> node = std::make_shared<Node>();
    node->value = {x};
    node->grad = {0.0};
    return GraphVar{node};
}

double value(const GraphVar& v) {
    assert(v.node->value.size() == 1);
    return v.node->value[0];
}