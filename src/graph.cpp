#include "graph.h"

#include <algorithm>
#include <cassert>
#include <cmath>

// every operation allocates its own node, sized up front so the value is computed in place rather than copied in
static std::shared_ptr<Node> new_node(int size, const std::vector<std::shared_ptr<Node>>& inputs) {
    std::shared_ptr<Node> node = std::make_shared<Node>();
    node->value.resize(size);
    node->grad.assign(size, 0.0);
    node->inputs = inputs;
    return node;
}

GraphVar input(double x) {
    std::shared_ptr<Node> node = new_node(1, {});
    node->value[0] = x;
    return GraphVar{node};
}

GraphVar input(const Vector& x) {
    std::shared_ptr<Node> node = new_node(static_cast<int>(x.data.size()), {});
    std::copy(x.data.begin(), x.data.end(), node->value.begin());
    return GraphVar{node};
}

double value(const GraphVar& v) {
    assert(v.node->value.size() == 1);
    return v.node->value[0];
}

GraphVar operator+(const GraphVar& a, const GraphVar& b) {
    std::shared_ptr<Node> node = new_node(1, {a.node, b.node});
    node->value[0] = value(a) + value(b);
    return GraphVar{node};
}

GraphVar operator-(const GraphVar& a, const GraphVar& b) {
    std::shared_ptr<Node> node = new_node(1, {a.node, b.node});
    node->value[0] = value(a) - value(b);
    return GraphVar{node};
}

GraphVar operator*(const GraphVar& a, const GraphVar& b) {
    std::shared_ptr<Node> node = new_node(1, {a.node, b.node});
    node->value[0] = value(a) * value(b);
    return GraphVar{node};
}

GraphVar matvec(const Matrix& X, const GraphVar& beta) {
    const std::vector<double>& b = beta.node->value;
    assert(static_cast<int>(b.size()) == X.cols);

    std::shared_ptr<Node> node = new_node(X.rows, {beta.node});
    for (int row = 0; row < X.rows; row++) {
        double total = 0.0;
        for (int col = 0; col < X.cols; col++) {
            total += at(X, row, col) * b[col];
        }
        node->value[row] = total;
    }
    return GraphVar{node};
}

GraphVar softplus(const GraphVar& v) {
    const std::vector<double>& in = v.node->value;
    int size = static_cast<int>(in.size());

    std::shared_ptr<Node> node = new_node(size, {v.node});
    for (int k = 0; k < size; k++) {
        // log(1 + e^t), rearranged so e^t never overflows and log1p keeps precision when e^-|t| is tiny
        node->value[k] = std::max(in[k], 0.0) + std::log1p(std::exp(-std::fabs(in[k])));
    }
    return GraphVar{node};
}

GraphVar sum(const GraphVar& v) {
    double total = 0.0;
    for (double x : v.node->value) {
        total += x;
    }
    std::shared_ptr<Node> node = new_node(1, {v.node});
    node->value[0] = total;
    return GraphVar{node};
}

GraphVar dot(const GraphVar& a, const GraphVar& b) {
    const std::vector<double>& x = a.node->value;
    const std::vector<double>& y = b.node->value;
    assert(x.size() == y.size());

    double total = 0.0;
    for (size_t k = 0; k < x.size(); k++) {
        total += x[k] * y[k];
    }
    std::shared_ptr<Node> node = new_node(1, {a.node, b.node});
    node->value[0] = total;
    return GraphVar{node};
}
