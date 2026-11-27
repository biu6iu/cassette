#include "graph.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <unordered_set>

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

void set_input(const GraphVar& v, const Vector& x) {
    // only inputs may be overwritten
    assert(v.node->inputs.empty());
    assert(v.node->value.size() == x.data.size());
    std::copy(x.data.begin(), x.data.end(), v.node->value.begin());
}

double value(const GraphVar& v) {
    assert(v.node->value.size() == 1);
    return v.node->value[0];
}

GraphVar operator+(const GraphVar& a, const GraphVar& b) {
    std::shared_ptr<Node> node = new_node(1, {a.node, b.node});
    node->forward = [](Node& n) {
        n.value[0] = n.inputs[0]->value[0] + n.inputs[1]->value[0];
    };
    node->forward(*node);

    node->backward = [](Node& n) {
        n.inputs[0]->grad[0] += n.grad[0];
        n.inputs[1]->grad[0] += n.grad[0];
    };
    return GraphVar{node};
}

GraphVar operator-(const GraphVar& a, const GraphVar& b) {
    std::shared_ptr<Node> node = new_node(1, {a.node, b.node});
    node->forward = [](Node& n) {
        n.value[0] = n.inputs[0]->value[0] - n.inputs[1]->value[0];
    };
    node->forward(*node);

    node->backward = [](Node& n) {
        n.inputs[0]->grad[0] += n.grad[0];
        n.inputs[1]->grad[0] -= n.grad[0];
    };
    return GraphVar{node};
}

GraphVar operator*(const GraphVar& a, const GraphVar& b) {
    std::shared_ptr<Node> node = new_node(1, {a.node, b.node});
    node->forward = [](Node& n) {
        n.value[0] = n.inputs[0]->value[0] * n.inputs[1]->value[0];
    };
    node->forward(*node);

    // each input's local derivative is the other input's value
    node->backward = [](Node& n) {
        n.inputs[0]->grad[0] += n.inputs[1]->value[0] * n.grad[0];
        n.inputs[1]->grad[0] += n.inputs[0]->value[0] * n.grad[0];
    };
    return GraphVar{node};
}

GraphVar matvec(const Matrix& X, const GraphVar& beta) {
    assert(static_cast<int>(beta.node->value.size()) == X.cols);

    std::shared_ptr<Node> node = new_node(X.rows, {beta.node});
    // X is captured by pointer so the node never copies the data
    const Matrix* Xp = &X;
    node->forward = [Xp](Node& n) {
        const std::vector<double>& b = n.inputs[0]->value;
        for (int row = 0; row < Xp->rows; row++) {
            double total = 0.0;
            for (int col = 0; col < Xp->cols; col++) {
                total += at(*Xp, row, col) * b[col];
            }
            n.value[row] = total;
        }
    };
    node->forward(*node);

    node->backward = [Xp](Node& n) {
        std::vector<double>& beta_grad = n.inputs[0]->grad;
        // beta_bar += X^T z_bar, row by row so X is read in memory order
        for (int row = 0; row < Xp->rows; row++) {
            for (int col = 0; col < Xp->cols; col++) {
                beta_grad[col] += at(*Xp, row, col) * n.grad[row];
            }
        }
    };
    return GraphVar{node};
}

GraphVar softplus(const GraphVar& v) {
    std::shared_ptr<Node> node = new_node(static_cast<int>(v.node->value.size()), {v.node});
    node->forward = [](Node& n) {
        const std::vector<double>& in = n.inputs[0]->value;
        for (size_t k = 0; k < in.size(); k++) {
            // log(1 + e^t), rearranged so e^t never overflows and log1p keeps precision when e^-|t| is tiny
            n.value[k] = std::max(in[k], 0.0) + std::log1p(std::exp(-std::fabs(in[k])));
        }
    };
    node->forward(*node);

    // softplus'(t) is the sigmoid
    node->backward = [](Node& n) {
        Node& in = *n.inputs[0];
        for (size_t k = 0; k < n.grad.size(); k++) {
            in.grad[k] += n.grad[k] / (1.0 + std::exp(-in.value[k]));
        }
    };
    return GraphVar{node};
}

GraphVar sum(const GraphVar& v) {
    std::shared_ptr<Node> node = new_node(1, {v.node});
    node->forward = [](Node& n) {
        double total = 0.0;
        for (double x : n.inputs[0]->value) {
            total += x;
        }
        n.value[0] = total;
    };
    node->forward(*node);

    node->backward = [](Node& n) {
        for (double& g : n.inputs[0]->grad) {
            g += n.grad[0];
        }
    };
    return GraphVar{node};
}

GraphVar dot(const GraphVar& a, const GraphVar& b) {
    assert(a.node->value.size() == b.node->value.size());

    std::shared_ptr<Node> node = new_node(1, {a.node, b.node});
    node->forward = [](Node& n) {
        const std::vector<double>& x = n.inputs[0]->value;
        const std::vector<double>& y = n.inputs[1]->value;
        double total = 0.0;
        for (size_t k = 0; k < x.size(); k++) {
            total += x[k] * y[k];
        }
        n.value[0] = total;
    };
    node->forward(*node);

    node->backward = [](Node& n) {
        Node& a = *n.inputs[0];
        Node& b = *n.inputs[1];
        for (size_t k = 0; k < a.grad.size(); k++) {
            a.grad[k] += b.value[k] * n.grad[0];
            b.grad[k] += a.value[k] * n.grad[0];
        }
    };
    return GraphVar{node};
}

// visit in post-order - every node comes after everything it depends on
static void visit(Node* node, std::unordered_set<Node*>& seen, std::vector<Node*>& order) {
    if (seen.count(node) > 0) {
        return;
    }
    seen.insert(node);
    for (const std::shared_ptr<Node>& input : node->inputs) {
        visit(input.get(), seen, order);
    }
    order.push_back(node);
}

std::vector<Node*> topological_order(const GraphVar& output) {
    std::unordered_set<Node*> seen;
    std::vector<Node*> order;
    visit(output.node.get(), seen, order);
    return order;
}

void forward(const std::vector<Node*>& order) {
    for (Node* node : order) {
        if (!node->forward) {
            assert(node->inputs.empty());
            continue;
        }
        node->forward(*node);
    }
}

// the output is the last node of a topological order so the order alone is enough
void backward(const std::vector<Node*>& order) {
    Node* output = order.back();
    // a gradient is only defined for a scalar output
    assert(output->value.size() == 1);

    // clear gradients from any earlier backward pass since the rules add to them
    for (Node* node : order) {
        std::fill(node->grad.begin(), node->grad.end(), 0.0);
    }
    output->grad[0] = 1.0;

    for (int i = static_cast<int>(order.size()) - 1; i >= 0; i--) {
        Node* node = order[i];
        // only inputs can lack a rule 
        if (!node->backward) {
            assert(node->inputs.empty());
            continue;
        }
        node->backward(*node);
    }
}

// rebuild mode sorts on every call and reuse mode keeps the order and calls the overload above directly
void backward(const GraphVar& output) {
    backward(topological_order(output));
}

double grad(const GraphVar& v) {
    assert(v.node->grad.size() == 1);
    return v.node->grad[0];
}

// recompute every value in the stored order, then perform backward pass
void replay(const GraphVar& input_var, const Vector& x, const std::vector<Node*>& order) {
    set_input(input_var, x);
    forward(order);
    backward(order);
}
