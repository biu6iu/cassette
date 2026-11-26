#pragma once

#include <memory>
#include <vector>

#include "linalg.h"

struct Node {
    std::vector<double> value;
    std::vector<double> grad;
    std::vector<std::shared_ptr<Node>> inputs;
};

struct GraphVar {
    std::shared_ptr<Node> node;
};

GraphVar input(double x);
GraphVar input(const Vector& x);
double value(const GraphVar& v);

GraphVar operator+(const GraphVar& a, const GraphVar& b);
GraphVar operator-(const GraphVar& a, const GraphVar& b);
GraphVar operator*(const GraphVar& a, const GraphVar& b);
GraphVar matvec(const Matrix& X, const GraphVar& beta);
GraphVar softplus(const GraphVar& v);
GraphVar sum(const GraphVar& v);
GraphVar dot(const GraphVar& a, const GraphVar& b);
