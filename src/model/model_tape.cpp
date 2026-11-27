#include "model/model_tape.h"

TapeVar tape_log_posterior(const Matrix& X, const Vector& y, const TapeVar& beta, double tau) {
    Tape& tape = *beta.tape;
    // y and c are data, recorded as inputs so the existing DOT and MUL can use them
    TapeVar y_var = input(tape, y);
    TapeVar c = input(tape, 1.0 / (2.0 * tau * tau));

    // named steps fix the recording order, which c++ leaves unspecified within one expression
    TapeVar eta = matvec(X, beta);
    TapeVar y_dot_eta = dot(y_var, eta);
    TapeVar softplus_sum = sum(softplus(eta));
    TapeVar prior = c * dot(beta, beta);
    return y_dot_eta - softplus_sum - prior;
}
