#include "check.h"
#include "config.h"
#include "model/data_gen.h"
#include "model/model_tape.h"

int main() {
    Data data = generate_data(n, d, tau, data_seed);

    // recorded once, then only replayed
    Tape reused;
    TapeVar reused_beta = input(reused, sample_prior(d, tau, beta0_seed));
    TapeVar reused_lp = tape_log_posterior(data.X, data.y, reused_beta, tau);
    int reused_offset = reused.records[reused_beta.index].offset;

    int mismatches = 0;
    for (int k = 0; k < replay_points; k++) {
        Vector beta = sample_prior(d, tau, replay_seed + k);
        replay(reused_beta, beta, reused_lp);

        Tape fresh;
        TapeVar fresh_beta = input(fresh, beta);
        TapeVar fresh_lp = tape_log_posterior(data.X, data.y, fresh_beta, tau);
        backward(fresh_lp);
        int fresh_offset = fresh.records[fresh_beta.index].offset;

        if (value(reused_lp) != value(fresh_lp)) {
            mismatches++;
        }
        for (int j = 0; j < d; j++) {
            if (reused.grads[reused_offset + j] != fresh.grads[fresh_offset + j]) {
                mismatches++;
            }
        }
    }

    // exact equality, so the count of differing numbers must be 0
    check_close("gate: replayed gradients equal fresh recordings exactly at 100 points", 0.0, mismatches, 0.0);

    return failure_count() == 0 ? 0 : 1;
}
