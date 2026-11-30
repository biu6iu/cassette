#include <cstdio>
#include <cstring>

#include "conditions.h"
#include "config.h"
#include "metadata.h"
#include "model/data_gen.h"
#include "timing.h"
#include "verification.h"

static bool file_exists(const char* path) {
    std::FILE* file = std::fopen(path, "r");
    if (file == nullptr) {
        return false;
    }
    std::fclose(file);
    return true;
}

int main(int argc, char** argv) {
    bool calibrate = argc == 2 && std::strcmp(argv[1], "--calibrate") == 0;
    if (!calibrate && argc != 3) {
        std::printf("usage: ./build/benchmark <timing.csv> <verification.csv> or ./build/benchmark --calibrate\n");
        return 1;
    }
    const char* csv_path = calibrate ? nullptr : argv[1];
    const char* verification_path = calibrate ? nullptr : argv[2];

    for (const char* path : {csv_path, verification_path}) {
        if (path != nullptr && file_exists(path)) {
            std::printf("%s already exists: move it before running again\n", path);
            return 1;
        }
    }

    Data data = generate_data(n, d, tau, data_seed);
    Vector beta0 = sample_prior(d, tau, beta0_seed);
    Conditions c;
    setup_conditions(c, data, tau, sample_prior(d, tau, replay_seed));

    std::vector<VerificationRow> verification;
    bool verified = run_verification(c, data, tau, beta0, verification);
    // written before the gate decides, so a failed check is on record too
    if (!calibrate) {
        std::FILE* out = std::fopen(verification_path, "wx");
        if (out == nullptr) {
            std::printf("could not create %s\n", verification_path);
            return 1;
        }
        write_metadata(out);
        std::fprintf(out, "check,conditions,error,tolerance,passed\n");
        for (const VerificationRow& row : verification) {
            std::fprintf(out, "%s,%s,%.17g,%g,%s\n", row.check.c_str(), row.conditions.c_str(), row.error, row.tolerance, row.passed ? "yes" : "no");
        }
        std::fclose(out);
        std::printf("wrote %s\n", verification_path);
    }
    if (!verified) {
        std::printf("verification failed: no timings produced\n");
        return 1;
    }
    std::printf("verification passed\n");

    Vector grad_out{std::vector<double>(d, 0.0)};
    // run once to calibrate K
    if (calibrate) {
        std::printf("calibrated K = %d (copy into batch_k in src/config.h)\n", calibrate_k(c, beta0, grad_out));
        return 0;
    }

    const char* names[] = {"graph", "graph_reused", "tape", "tape_reused"};
    // tape rebuilt at beta0 is the reference
    Vector reference{std::vector<double>(d, 0.0)};
    run_once(c, TAPE, beta0, reference);
    std::vector<Measurement> measurements = run_repetitions(c, beta0, reference, grad_out, repetitions);
    for (const Measurement& m : measurements) {
        // a wrong gradient means the timed batch did not do the real computation, so its time means nothing
        if (!(m.max_error <= 1e-12)) {
            std::printf("rep %d, position %d, %s: gradient differs from the reference by %g: no timings produced\n", m.rep, m.position, names[m.condition], m.max_error);
            return 1;
        }
        // a short batch means timer noise could matter, so the run is invalid rather than reported
        if (m.batch_ns < min_batch_ns) {
            std::printf("rep %d, position %d, %s: batch took %lld ns, under the %lld ns minimum: no timings produced\n", m.rep, m.position, names[m.condition], m.batch_ns, min_batch_ns);
            return 1;
        }
    }

    // "wx" fails rather than replace a file that appeared during the run
    std::FILE* csv = std::fopen(csv_path, "wx");
    if (csv == nullptr) {
        std::printf("could not create %s: no timings written\n", csv_path);
        return 1;
    }
    write_metadata(csv);
    std::fprintf(csv, "rep,position,condition,batch_ns,max_error\n");
    for (const Measurement& m : measurements) {
        std::fprintf(csv, "%d,%d,%s,%lld,%.17g\n", m.rep, m.position, names[m.condition], m.batch_ns, m.max_error);
    }
    std::fclose(csv);
    std::printf("wrote %s\n", csv_path);

    for (int condition = 0; condition < 4; condition++) {
        long long fastest = -1;
        long long slowest = -1;
        for (const Measurement& m : measurements) {
            if (m.condition != condition) {
                continue;
            }
            if (fastest < 0 || m.batch_ns < fastest) {
                fastest = m.batch_ns;
            }
            if (m.batch_ns > slowest) {
                slowest = m.batch_ns;
            }
        }
        std::printf("%s: %d batches of K = %d, %.2f to %.2f us per call\n", names[condition], repetitions, batch_k, fastest / 1000.0 / batch_k, slowest / 1000.0 / batch_k);
    }

    return 0;
}
