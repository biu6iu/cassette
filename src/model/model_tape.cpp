#include "model/model_tape.h"

Var tape_log_posterior(const Matrix& X, const Vector& y, const Var& beta, double tau) {
    Tape& tape = *beta.tape;
    // y and c are data, recorded as inputs so the existing DOT and MUL can use them
    Var y_var = input(tape, y);
    Var c = input(tape, 1.0 / (2.0 * tau * tau));

    // named steps fix the recording order, which c++ leaves unspecified within one expression
    Var eta = matvec(X, beta);
    Var y_dot_eta = dot(y_var, eta);
    Var softplus_sum = sum(softplus(eta));
    Var prior = c * dot(beta, beta);
    return y_dot_eta - softplus_sum - prior;
}
