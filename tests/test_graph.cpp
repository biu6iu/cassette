#include <cmath>

#include "check.h"
#include "graph.h"

int main() {
    // input: its own node, holding the value and a zero gradient
    GraphVar x = input(3.0);
    GraphVar y = input(-1.5);
    check_close("x reads back its value", 3.0, value(x), 0.0);
    check_close("y reads back its value", -1.5, value(y), 0.0);
    check_close("x's gradient starts at zero", 0.0, x.node->grad[0], 0.0);
    check_close("inputs have no inputs", 0.0, x.node->inputs.size(), 0.0);
    check_close("each input is its own node", 1.0, x.node != y.node, 0.0);

    // operator+: forward value, and a new node that points at both inputs
    GraphVar s = x + y;
    check_close("x + y", 1.5, value(s), 0.0);
    check_close("x + y has two inputs", 2.0, s.node->inputs.size(), 0.0);
    check_close("x + y points at x first", 1.0, s.node->inputs[0] == x.node, 0.0);
    check_close("x + y points at y second", 1.0, s.node->inputs[1] == y.node, 0.0);
    check_close("x + x uses the same input twice", 6.0, value(x + x), 0.0);
    check_close("(x + y) + x feeds a result into another addition", 4.5, value(s + x), 0.0);

    // shared ownership: s keeps x and y's nodes alive, so the count includes s's pointers
    check_close("x's node is held by x and by s", 2.0, x.node.use_count(), 0.0);

    // operator- and operator*
    check_close("x - y", 4.5, value(x - y), 0.0);
    check_close("x * y", -4.5, value(x * y), 0.0);
    check_close("x - y has two inputs", 2.0, (x - y).node->inputs.size(), 0.0);
    check_close("x * y has two inputs", 2.0, (x * y).node->inputs.size(), 0.0);

    // vector input: one node holding every element
    GraphVar v = input(Vector{{4.0, -2.0, 0.5}});
    check_close("vector input has the vector's size", 3.0, v.node->value.size(), 0.0);
    check_close("vector input element 1", -2.0, v.node->value[1], 0.0);
    check_close("vector input gradients start at zero", 0.0, v.node->grad[2], 0.0);

    // matvec: same X and beta as the tape test, so eta = (14, 32)
    Matrix X = make_matrix(2, 3);
    X.data = {1, 2, 3,
              4, 5, 6};
    GraphVar beta = input(Vector{{1.0, 2.0, 3.0}});
    GraphVar eta = matvec(X, beta);
    check_close("matvec output has X.rows elements", 2.0, eta.node->value.size(), 0.0);
    check_close("matvec row 0: 1*1 + 2*2 + 3*3", 14.0, eta.node->value[0], 0.0);
    check_close("matvec row 1: 4*1 + 5*2 + 6*3", 32.0, eta.node->value[1], 0.0);
    check_close("matvec points at beta", 1.0, eta.node->inputs.size() == 1 && eta.node->inputs[0] == beta.node, 0.0);

    // softplus: stable at both extremes
    GraphVar s_of_t = softplus(input(Vector{{0.0, 1000.0, -1000.0}}));
    check_close("softplus keeps its input's size", 3.0, s_of_t.node->value.size(), 0.0);
    check_close("softplus(0) = log 2", std::log(2.0), s_of_t.node->value[0], 1e-15);
    check_close("softplus(1000) = 1000", 1000.0, s_of_t.node->value[1], 1e-15);
    check_close("softplus(-1000) = 0", 0.0, s_of_t.node->value[2], 0.0);

    // sum and dot, including dot with itself
    check_close("sum: 1 + 2 + 3.5", 6.5, value(sum(input(Vector{{1.0, 2.0, 3.5}}))), 0.0);
    GraphVar p = input(Vector{{1.0, 2.0, 3.0}});
    GraphVar q = input(Vector{{4.0, -5.0, 6.0}});
    check_close("dot: 1*4 + 2*-5 + 3*6", 12.0, value(dot(p, q)), 0.0);
    GraphVar pp = dot(p, p);
    check_close("dot(p, p): 1 + 4 + 9", 14.0, value(pp), 0.0);
    check_close("dot(p, p) points at p twice", 1.0, pp.node->inputs[0] == p.node && pp.node->inputs[1] == p.node, 0.0);

    // topological_order of (a + b) + a: a once, then b, then a + b, then the output
    GraphVar a = input(2.0);
    GraphVar b = input(5.0);
    GraphVar a_plus_b = a + b;
    GraphVar out = a_plus_b + a;
    std::vector<Node*> order = topological_order(out);
    check_close("each node appears once, even though a is used twice", 4.0, order.size(), 0.0);
    check_close("order starts at a", 1.0, order[0] == a.node.get(), 0.0);
    check_close("then b", 1.0, order[1] == b.node.get(), 0.0);
    check_close("then a + b, after both its inputs", 1.0, order[2] == a_plus_b.node.get(), 0.0);
    check_close("the output comes last", 1.0, order[3] == out.node.get(), 0.0);

    // backward through ADD: d((a + b) + a)/da = 2 from both paths, d/db = 1
    backward(out);
    check_close("d((a + b) + a)/da = 2, both paths summed", 2.0, grad(a), 0.0);
    check_close("d((a + b) + a)/db = 1", 1.0, grad(b), 0.0);
    check_close("d((a + b) + a)/d(a + b) = 1", 1.0, grad(a_plus_b), 0.0);
    check_close("output's own gradient is the seed 1", 1.0, grad(out), 0.0);
    backward(out);
    check_close("a second backward gives the same gradient, not double", 2.0, grad(a), 0.0);

    GraphVar twice = a + a;
    backward(twice);
    check_close("d(a + a)/da = 2", 2.0, grad(a), 0.0);

    // SUB and MUL, on x = 3 and y = -1.5
    backward(x - y);
    check_close("d(x - y)/dx = 1", 1.0, grad(x), 0.0);
    check_close("d(x - y)/dy = -1", -1.0, grad(y), 0.0);
    backward(x * y);
    check_close("d(x * y)/dx = y", -1.5, grad(x), 0.0);
    check_close("d(x * y)/dy = x", 3.0, grad(y), 0.0);
    backward(x * x);
    check_close("d(x * x)/dx = 2x", 6.0, grad(x), 0.0);

    // SUM: every element gets the output's gradient
    GraphVar u = input(Vector{{1.0, 2.0, 3.5}});
    backward(sum(u));
    check_close("d sum(u)/du_0 = 1", 1.0, u.node->grad[0], 0.0);
    check_close("d sum(u)/du_2 = 1", 1.0, u.node->grad[2], 0.0);

    // MATVEC: w . (X beta) has gradient X^T w, with w = (1, 2) so each row gets a different weight
    GraphVar w = input(Vector{{1.0, 2.0}});
    backward(dot(w, matvec(X, beta)));
    check_close("X^T w element 0: 1*1 + 4*2", 9.0, beta.node->grad[0], 0.0);
    check_close("X^T w element 1: 2*1 + 5*2", 12.0, beta.node->grad[1], 0.0);
    check_close("X^T w element 2: 3*1 + 6*2", 15.0, beta.node->grad[2], 0.0);

    // SOFTPLUS: gradient is the sigmoid, also at both extremes
    GraphVar t = input(Vector{{0.0, 1000.0, -1000.0}});
    backward(sum(softplus(t)));
    check_close("sigmoid(0) = 0.5", 0.5, t.node->grad[0], 0.0);
    check_close("sigmoid(1000) = 1", 1.0, t.node->grad[1], 0.0);
    check_close("sigmoid(-1000) = 0", 0.0, t.node->grad[2], 0.0);

    // DOT: each side's gradient is the other side, and dot(p, p) gives 2p
    backward(dot(p, q));
    check_close("d(p . q)/dp_1 = q_1", -5.0, p.node->grad[1], 0.0);
    check_close("d(p . q)/dq_2 = p_2", 3.0, q.node->grad[2], 0.0);
    backward(pp);
    check_close("d(p . p)/dp_0 = 2", 2.0, p.node->grad[0], 0.0);
    check_close("d(p . p)/dp_1 = 4", 4.0, p.node->grad[1], 0.0);
    check_close("d(p . p)/dp_2 = 6", 6.0, p.node->grad[2], 0.0);

    return failure_count() == 0 ? 0 : 1;
}
