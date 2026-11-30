#include "metadata.h"

#include <ctime>

#include "config.h"

void write_metadata(std::FILE* out) {
    std::time_t now = std::time(nullptr);
    char utc_time[32];
    std::strftime(utc_time, sizeof(utc_time), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));

    // GIT_COMMIT, GIT_DIRTY, MACHINE, OS_VERSION and BUILD_FLAGS come from the Makefile's METAFLAGS
    std::fprintf(out, "# git_commit: %s\n", GIT_COMMIT);
    std::fprintf(out, "# git_dirty: %s\n", GIT_DIRTY);
    std::fprintf(out, "# machine: %s\n", MACHINE);
    std::fprintf(out, "# os: %s\n", OS_VERSION);
    std::fprintf(out, "# compiler: %s\n", __VERSION__);
    std::fprintf(out, "# flags: %s\n", BUILD_FLAGS);
    std::fprintf(out, "# utc_time: %s\n", utc_time);
    std::fprintf(out, "# n: %d\n", n);
    std::fprintf(out, "# d: %d\n", d);
    std::fprintf(out, "# tau: %.17g\n", tau);
    std::fprintf(out, "# repetitions: %d\n", repetitions);
    std::fprintf(out, "# batch_k: %d\n", batch_k);
    std::fprintf(out, "# warm_up_calls: %d\n", warm_up_calls);
    std::fprintf(out, "# min_batch_ns: %lld\n", min_batch_ns);
    std::fprintf(out, "# data_seed: %llu\n", static_cast<unsigned long long>(data_seed));
    std::fprintf(out, "# beta0_seed: %llu\n", static_cast<unsigned long long>(beta0_seed));
    std::fprintf(out, "# replay_seed: %llu\n", static_cast<unsigned long long>(replay_seed));
    std::fprintf(out, "# shuffle_seed: %llu\n", static_cast<unsigned long long>(shuffle_seed));
    std::fprintf(out, "# reference: tape rebuilt at beta0\n");
    std::fprintf(out, "# tolerance: 1e-12\n");
}
