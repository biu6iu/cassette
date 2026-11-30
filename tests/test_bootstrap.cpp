#include <vector>

#include "bootstrap.h"
#include "check.h"

int main() {
    // rebuilt takes twice as long as reused in both engines, with no noise at all
    std::vector<double> constant[4] = {std::vector<double>(30, 4.0), std::vector<double>(30, 2.0),
                                       std::vector<double>(30, 2.0), std::vector<double>(30, 1.0)};
    std::vector<Estimates> replicates = bootstrap(constant, 1000, 1);
    bool all_exact = true;
    for (const Estimates& e : replicates) {
        if (e.s_graph_reuse != 2.0 || e.s_tape_reuse != 2.0 || e.s_tape_over_graph != 2.0 || e.interaction != 1.0) {
            all_exact = false;
        }
    }
    check_close("constant data gives the exact ratios in every replicate", 1.0, all_exact ? 1.0 : 0.0, 0.0);

    std::vector<double> noisy[4];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 30; j++) {
            noisy[i].push_back(1.0 + i + 0.01 * ((j * 7 + i) % 30));
        }
    }
    std::vector<Estimates> first = bootstrap(noisy, 100, 42);
    std::vector<Estimates> second = bootstrap(noisy, 100, 42);
    check_close("the same seed gives the same last replicate", first[99].interaction, second[99].interaction, 0.0);
    std::vector<Estimates> other = bootstrap(noisy, 100, 43);
    check_close("a different seed gives a different last replicate", 1.0, other[99].interaction != first[99].interaction ? 1.0 : 0.0, 0.0);

    return failure_count() == 0 ? 0 : 1;
}
