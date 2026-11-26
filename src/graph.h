#pragma once

#include <memory>
#include <vector>

struct Node {
    std::vector<double> value;
    std::vector<double> grad;
    std::vector<std::shared_ptr<Node>> inputs;
};

struct GraphVar {
    std::shared_ptr<Node> node;
};

GraphVar input(double x);
double value(const GraphVar& v);

GraphVar operator+(const GraphVar& a, const GraphVar& b);
