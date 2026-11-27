#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "linalg.h"

struct Node {
    std::vector<double> value;
    std::vector<double> grad;
    std::vector<std::shared_ptr<Node>> inputs;
    // recomputes value from the inputs so a reused graph can be replayed with new input values
    std::function<void(Node&)> forward;
    // takes its node as a parameter so a node never owns a pointer to itself
    std::function<void(Node&)> backward;
};

struct GraphVar {
    std::shared_ptr<Node> node;
};

GraphVar input(double x);
GraphVar input(const Vector& x);
void set_input(const GraphVar& v, const Vector& x);
double value(const GraphVar& v);

GraphVar operator+(const GraphVar& a, const GraphVar& b);
GraphVar operator-(const GraphVar& a, const GraphVar& b);
GraphVar operator*(const GraphVar& a, const GraphVar& b);
GraphVar matvec(const Matrix& X, const GraphVar& beta);
GraphVar softplus(const GraphVar& v);
GraphVar sum(const GraphVar& v);
GraphVar dot(const GraphVar& a, const GraphVar& b);

std::vector<Node*> topological_order(const GraphVar& output);
void forward(const std::vector<Node*>& order);
void backward(const std::vector<Node*>& order);
void backward(const GraphVar& output);
double grad(const GraphVar& v);

void replay(const GraphVar& input_var, const Vector& x, const std::vector<Node*>& order);
