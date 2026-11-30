#include <cstdio>

#include "conditions.h"
#include "config.h"
#include "memory_use.h"
#include "metadata.h"
#include "model/data_gen.h"
#include "timing.h"
#include "verification.h"

int main(int argc, char** argv) {
    if (argc != 2) {
        std::printf("usage: ./build/memory <output.csv>\n");
        return 1;
    }
    const char* csv_path = argv[1];
    // raw data is never overwritten
    std::FILE* existing = std::fopen(csv_path, "r");
    if (existing != nullptr) {
        std::fclose(existing);
        std::printf("%s already exists: move it before running again\n", csv_path);
        return 1;
    }

    Data data = generate_data(n, d, tau, data_seed);
    Vector beta0 = sample_prior(d, tau, beta0_seed);
    Vector record_point = sample_prior(d, tau, replay_seed);
    Conditions c;
    setup_conditions(c, data, tau, record_point);

    std::vector<VerificationRow> verification;
    if (!run_verification(c, data, tau, beta0, verification)) {
        std::printf("verification failed: no memory measurements produced\n");
        return 1;
    }
    std::printf("verification passed\n");

    Vector grad_out{std::vector<double>(d, 0.0)};
    const char* names[] = {"graph", "graph_reused", "tape", "tape_reused"};
    Condition conditions[] = {GRAPH, GRAPH_REUSED, TAPE, TAPE_REUSED};
    int ops[4];
    for (Condition condition : conditions) {
        ops[condition] = count_ops(data, tau, condition, record_point);
    }
    // both engines must record the same computation, or comparing their times is unfair
    if (ops[GRAPH] != ops[GRAPH_REUSED] || ops[GRAPH] != ops[TAPE] || ops[GRAPH] != ops[TAPE_REUSED]) {
        std::printf("operation counts differ (%d, %d, %d, %d): no memory measurements produced\n", ops[GRAPH], ops[GRAPH_REUSED], ops[TAPE], ops[TAPE_REUSED]);
        return 1;
    }

    MemoryUse use[4];
    long long retained[4];
    for (Condition condition : conditions) {
        warm_up(c, condition, beta0, grad_out);
        use[condition] = measure_call(c, condition, beta0, grad_out);
        // reuse must record nothing per call, so an allocation here means the reuse contract is broken
        if ((condition == GRAPH_REUSED || condition == TAPE_REUSED) && use[condition].allocs != 0) {
            std::printf("%s: %lld allocations in a warm call, but reuse must make none: no memory measurements produced\n", names[condition], use[condition].allocs);
            return 1;
        }
        retained[condition] = retained_bytes(data, tau, condition, record_point, beta0, grad_out);
    }

    // "wx" fails rather than replace a file that appeared during the run
    std::FILE* csv = std::fopen(csv_path, "wx");
    if (csv == nullptr) {
        std::printf("could not create %s: no memory measurements written\n", csv_path);
        return 1;
    }
    write_metadata(csv);
    std::fprintf(csv, "condition,allocs,peak_bytes,retained_bytes,ops\n");
    for (Condition condition : conditions) {
        std::fprintf(csv, "%s,%lld,%lld,%lld,%d\n", names[condition], use[condition].allocs, use[condition].peak_bytes, retained[condition], ops[condition]);
        std::printf("%s: %lld allocs, %lld peak bytes, %lld retained bytes, %d ops\n", names[condition], use[condition].allocs, use[condition].peak_bytes, retained[condition], ops[condition]);
    }
    std::fclose(csv);
    std::printf("wrote %s\n", csv_path);
    return 0;
}
