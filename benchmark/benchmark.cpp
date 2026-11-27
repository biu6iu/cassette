#include <cstdio>

#include "conditions.h"
#include "config.h"
#include "model/data_gen.h"
#include "verification.h"

int main() {
    Data data = generate_data(n, d, tau, data_seed);
    Vector beta0 = sample_prior(d, tau, beta0_seed);
    Conditions c;
    setup_conditions(c, data, tau, sample_prior(d, tau, replay_seed));

    // all three run even if one fails, so the output shows every problem at once
    bool check_1 = check_closed_form(c, beta0);
    bool check_2 = check_finite_differences(data, tau, beta0);
    bool check_3 = check_conditions(c, beta0);
    if (!(check_1 && check_2 && check_3)) {
        std::printf("verification failed: no timings produced\n");
        return 1;
    }
    std::printf("verification passed\n");

    return 0;
}
