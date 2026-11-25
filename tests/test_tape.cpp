#include "check.h"
#include "finite_difference.h"
#include "tape.h"

double square_first(const Vector& x) {
    return x.data[0] * x.data[0];
}

double product(const Vector& x) {
    return x.data[0] * x.data[1];
}

// Each gate expression records itself on a given tape, so the tape gradient and the
// finite differences run the same code. Inputs are created first, so input j is record j.
Var product_rule(Tape& tape, const Vector& x) {
    Var a = input(tape, x.data[0]);
    Var b = input(tape, x.data[1]);
    return (a + b) * (a - b);
}

Var chain_rule(Tape& tape, const Vector& x) {
    Var a = input(tape, x.data[0]);
    Var u = a * a;
    return u * u;
}

Var branching(Tape& tape, const Vector& x) {
    Var a = input(tape, x.data[0]);
    Var b = input(tape, x.data[1]);
    Var u = a * b;
    return (u + a) * (u - b);
}

Var square_twice(Tape& tape, const Vector& x) {
    Var a = input(tape, x.data[0]);
    return a * a + a * a;
}

// central_difference needs a function of x alone, so each wrapper records on a fresh tape
double product_rule_value(const Vector& x) {
    Tape tape;
    return value(product_rule(tape, x));
}

double chain_rule_value(const Vector& x) {
    Tape tape;
    return value(chain_rule(tape, x));
}

double branching_value(const Vector& x) {
    Tape tape;
    return value(branching(tape, x));
}

double square_twice_value(const Vector& x) {
    Tape tape;
    return value(square_twice(tape, x));
}

// rows of two 1 x 3 matrices, so each matvec output is a scalar that backward can start from
Matrix row_matrix(double a, double b, double c) {
    Matrix m = make_matrix(1, 3);
    m.data = {a, b, c};
    return m;
}

// (A beta)(B beta) with A = (1, 2, 3) and B = (4, 5, 6)
double two_matvecs_value(const Vector& beta) {
    double a_beta = 1.0 * beta.data[0] + 2.0 * beta.data[1] + 3.0 * beta.data[2];
    double b_beta = 4.0 * beta.data[0] + 5.0 * beta.data[1] + 6.0 * beta.data[2];
    return a_beta * b_beta;
}

void check_against_finite_differences(const char* name, Var (*record)(Tape&, const Vector&),
                                      double (*f)(const Vector&), const Vector& x) {
    Tape tape;
    Var output = record(tape, x);
    backward(output);
    for (int j = 0; j < static_cast<int>(x.data.size()); j++) {
        double estimate = central_difference(f, x, j, 1e-6);
        check_close(name, estimate, tape.grads[tape.records[j].offset], 1e-6);
    }
}

int main() {
    // central_difference on plain C++ functions, before trusting it on the tape
    check_close("finite difference of x0^2 at 3 is 6", 6.0, central_difference(square_first, Vector{{3.0}}, 0, 1e-6), 1e-6);
    check_close("finite difference of x0 * x1 along x1 is x0", 2.0, central_difference(product, Vector{{2.0, 5.0}}, 1, 1e-6), 1e-6);
    check_close("finite difference of x0 * x1 along x0 is x1", 5.0, central_difference(product, Vector{{2.0, 5.0}}, 0, 1e-6), 1e-6);

    // input: records the value and gives each input its own slot
    Tape tape;
    Var x = input(tape, 3.0);
    Var y = input(tape, -1.5);
    check_close("tape has one record per input", 2.0, tape.records.size(), 0.0);
    check_close("x reads back its value", 3.0, value(x), 0.0);
    check_close("y reads back its value", -1.5, value(y), 0.0);
    check_close("y is the second record", 1.0, y.index, 0.0);
    check_close("y's slice starts after x's", 1.0, tape.records[y.index].offset, 0.0);
    check_close("x's gradient starts at zero", 0.0, tape.grads[0], 0.0);
    check_close("y's gradient starts at zero", 0.0, tape.grads[1], 0.0);

    // vector input: one record whose slice holds every element, on its own tape so the counts below stay simple
    Tape vector_tape;
    input(vector_tape, 1.0);
    Var v = input(vector_tape, Vector{{4.0, -2.0, 0.5}});
    const Record v_record = vector_tape.records[v.index];
    check_close("vector input adds one record", 2.0, vector_tape.records.size(), 0.0);
    check_close("vector input record has the vector's size", 3.0, v_record.size, 0.0);
    check_close("vector input slice starts after the scalar", 1.0, v_record.offset, 0.0);
    check_close("vector input element 0", 4.0, vector_tape.values[v_record.offset + 0], 0.0);
    check_close("vector input element 1", -2.0, vector_tape.values[v_record.offset + 1], 0.0);
    check_close("vector input element 2", 0.5, vector_tape.values[v_record.offset + 2], 0.0);
    for (int j = 0; j < 3; j++) {
        check_close("vector input gradients start at zero", 0.0, vector_tape.grads[v_record.offset + j], 0.0);
    }
    // a scalar recorded after the vector must start after the whole slice, not one past its start
    Var w = input(vector_tape, 7.0);
    check_close("scalar after vector starts after its slice", 4.0, vector_tape.records[w.index].offset, 0.0);
    check_close("scalar after vector reads back its value", 7.0, value(w), 0.0);

    // two tapes at once: recording on one leaves the other alone
    Tape other;
    Var z = input(other, 8.0);
    check_close("other tape has its own records", 1.0, other.records.size(), 0.0);
    check_close("first tape is unchanged", 2.0, tape.records.size(), 0.0);
    check_close("z reads from its own tape", 8.0, value(z), 0.0);
    check_close("x still reads from the first tape", 3.0, value(x), 0.0);

    // operator+: forward value and the record it appends
    Var s = x + y;
    check_close("x + y", 1.5, value(s), 0.0);
    // a copy, because a reference would dangle once later operations grow tape.records
    Record r = tape.records[s.index];
    check_close("x + y records ADD", ADD, r.op, 0.0);
    check_close("x + y records x as input a", x.index, r.a, 0.0);
    check_close("x + y records y as input b", y.index, r.b, 0.0);
    check_close("inputs record no input a", -1.0, tape.records[x.index].a, 0.0);
    check_close("x + x uses the same input twice", 6.0, value(x + x), 0.0);
    check_close("(x + y) + x feeds a result into another addition", 4.5, value(s + x), 0.0);

    // backward through ADD: gradients worked out by hand
    Tape g_tape;
    Var a = input(g_tape, 2.0);
    Var b = input(g_tape, 5.0);
    Var sum = a + b;
    backward(sum);
    check_close("d(a + b)/da = 1", 1.0, grad(a), 0.0);
    check_close("d(a + b)/db = 1", 1.0, grad(b), 0.0);
    check_close("output's own gradient is the seed 1", 1.0, grad(sum), 0.0);

    Var twice = a + a;
    backward(twice);
    check_close("d(a + a)/da = 2, both paths summed", 2.0, grad(a), 0.0);
    check_close("b is not in a + a, so its gradient is reset to 0", 0.0, grad(b), 0.0);

    Var chained = (a + b) + a;
    backward(chained);
    check_close("d((a + b) + a)/da = 2", 2.0, grad(a), 0.0);
    check_close("d((a + b) + a)/db = 1", 1.0, grad(b), 0.0);
    backward(chained);
    check_close("a second backward gives the same gradient, not double", 2.0, grad(a), 0.0);

    // operator*: forward value and gradients by hand, with a = 2 and b = 5
    Var product = a * b;
    check_close("a * b", 10.0, value(product), 0.0);
    backward(product);
    check_close("d(a * b)/da = b", 5.0, grad(a), 0.0);
    check_close("d(a * b)/db = a", 2.0, grad(b), 0.0);

    Var square = a * a;
    backward(square);
    check_close("d(a * a)/da = 2a, both paths summed", 4.0, grad(a), 0.0);

    // binary operator-: the order of the inputs matters
    Var difference = a - b;
    check_close("a - b", -3.0, value(difference), 0.0);
    backward(difference);
    check_close("d(a - b)/da = 1", 1.0, grad(a), 0.0);
    check_close("d(a - b)/db = -1", -1.0, grad(b), 0.0);

    // both together: a * b - a
    Var mixed = a * b - a;
    check_close("a * b - a", 8.0, value(mixed), 0.0);
    backward(mixed);
    check_close("d(a * b - a)/da = b - 1", 4.0, grad(a), 0.0);
    check_close("d(a * b - a)/db = a", 2.0, grad(b), 0.0);

    // matvec: same X and beta as the linalg test, so eta = (14, 32)
    Matrix X = make_matrix(2, 3);
    X.data = {1, 2, 3,
              4, 5, 6};
    Tape matvec_tape;
    Var beta = input(matvec_tape, Vector{{1.0, 2.0, 3.0}});
    Var eta = matvec(X, beta);
    const Record eta_record = matvec_tape.records[eta.index];
    check_close("matvec records MATVEC", MATVEC, eta_record.op, 0.0);
    check_close("matvec records beta as input a", beta.index, eta_record.a, 0.0);
    check_close("matvec points at X instead of copying it", 1.0, eta_record.X == &X, 0.0);
    check_close("matvec output has X.rows elements", 2.0, eta_record.size, 0.0);
    check_close("matvec slice starts after beta's", 3.0, eta_record.offset, 0.0);
    check_close("matvec row 0: 1*1 + 2*2 + 3*3", 14.0, matvec_tape.values[eta_record.offset + 0], 0.0);
    check_close("matvec row 1: 4*1 + 5*2 + 6*3", 32.0, matvec_tape.values[eta_record.offset + 1], 0.0);
    check_close("matvec gradients start at zero", 0.0, matvec_tape.grads[eta_record.offset + 1], 0.0);
    check_close("scalar inputs carry no matrix", 1.0, matvec_tape.records[beta.index].X == nullptr, 0.0);

    // matvec backward: out = (A beta)(B beta), so beta_bar = (B beta) A + (A beta) B
    // at beta = (1, 2, 3): A beta = 14, B beta = 32, beta_bar = 32 (1, 2, 3) + 14 (4, 5, 6) = (88, 134, 180)
    Matrix A = row_matrix(1, 2, 3);
    Matrix B = row_matrix(4, 5, 6);
    Vector beta_point{{1.0, 2.0, 3.0}};
    Tape two_matvecs_tape;
    Var beta_var = input(two_matvecs_tape, beta_point);
    Var out = matvec(A, beta_var) * matvec(B, beta_var);
    backward(out);
    int beta_offset = two_matvecs_tape.records[beta_var.index].offset;
    check_close("matvec backward, component 0", 88.0, two_matvecs_tape.grads[beta_offset + 0], 0.0);
    check_close("matvec backward, component 1", 134.0, two_matvecs_tape.grads[beta_offset + 1], 0.0);
    check_close("matvec backward, component 2", 180.0, two_matvecs_tape.grads[beta_offset + 2], 0.0);
    for (int j = 0; j < 3; j++) {
        double estimate = central_difference(two_matvecs_value, beta_point, j, 1e-6);
        check_close("matvec backward matches finite differences", estimate, two_matvecs_tape.grads[beta_offset + j], 1e-6);
    }

    // Stage 2 gate: tape gradients against finite differences
    check_against_finite_differences("gate: product rule (a + b)(a - b)", product_rule, product_rule_value, Vector{{1.5, -0.7}});
    check_against_finite_differences("gate: chain rule (a^2)^2", chain_rule, chain_rule_value, Vector{{1.3}});
    check_against_finite_differences("gate: branching (ab + a)(ab - b)", branching, branching_value, Vector{{1.5, -0.7}});
    check_against_finite_differences("gate: a^2 + a^2 sums both paths", square_twice, square_twice_value, Vector{{1.3}});

    return failure_count() == 0 ? 0 : 1;
}
