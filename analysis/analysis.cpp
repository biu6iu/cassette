#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "bootstrap.h"
#include "config.h"
#include "statistics.h"
#include "timing_csv.h"

static void write_row(std::FILE* out, const char* quantity, double estimate, Interval interval, const char* verdict) {
    std::fprintf(out, "%s,%.17g,%.17g,%.17g,%s\n", quantity, estimate, interval.lower, interval.upper, verdict);
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::printf("usage: ./build/analysis <timing.csv> <output.csv>\n");
        return 1;
    }
    std::ifstream in(argv[1]);
    if (!in) {
        std::printf("could not open %s\n", argv[1]);
        return 1;
    }
    TimingData data;
    if (!read_timing_csv(in, data)) {
        std::printf("%s refused: no analysis produced\n", argv[1]);
        return 1;
    }
    if (data.git_dirty) {
        std::printf("WARNING: %s was produced from uncommitted code (git_dirty: yes)\n", argv[1]);
    }

    Estimates point = estimate(data.us_per_call);
    std::vector<Estimates> replicates = bootstrap(data.us_per_call, bootstrap_replicates, bootstrap_seed);
    std::vector<double> medians[4];
    std::vector<double> s_graph_reuse, s_tape_reuse, s_tape_over_graph, interaction;
    for (const Estimates& e : replicates) {
        for (int i = 0; i < 4; i++) {
            medians[i].push_back(e.median[i]);
        }
        s_graph_reuse.push_back(e.s_graph_reuse);
        s_tape_reuse.push_back(e.s_tape_reuse);
        s_tape_over_graph.push_back(e.s_tape_over_graph);
        interaction.push_back(e.interaction);
    }
    Interval graph_reuse = percentile_interval(s_graph_reuse);
    Interval tape_reuse = percentile_interval(s_tape_reuse);
    Interval layout = percentile_interval(s_tape_over_graph);
    Interval interaction_interval = percentile_interval(interaction);
    const char* h1 = supported(graph_reuse) && supported(tape_reuse) ? "supported" : "not supported";

    std::FILE* out = std::fopen(argv[2], "w");
    if (out == nullptr) {
        std::printf("could not create %s\n", argv[2]);
        return 1;
    }
    for (const std::string& line : data.header_lines) {
        std::fprintf(out, "%s\n", line.c_str());
    }
    std::fprintf(out, "# input: %s\n", argv[1]);
    std::fprintf(out, "# bootstrap_replicates: %d\n", bootstrap_replicates);
    std::fprintf(out, "# bootstrap_seed: %llu\n", static_cast<unsigned long long>(bootstrap_seed));
    std::fprintf(out, "# interval: 95%% percentile, drops floor(0.025 * B) sorted replicates from each end\n");
    std::fprintf(out, "# verdict: supported if the lower bound > 1; H1 needs both reuse speedups\n");
    std::fprintf(out, "# units: medians and recording costs in microseconds per call\n");
    std::fprintf(out, "quantity,estimate,lower,upper,verdict\n");
    const char* names[] = {"median_graph", "median_graph_reused", "median_tape", "median_tape_reused"};
    for (int i = 0; i < 4; i++) {
        write_row(out, names[i], point.median[i], percentile_interval(medians[i]), "");
    }
    write_row(out, "s_graph_reuse", point.s_graph_reuse, graph_reuse, h1);
    write_row(out, "s_tape_reuse", point.s_tape_reuse, tape_reuse, h1);
    write_row(out, "interaction", point.interaction, interaction_interval, supported(interaction_interval) ? "supported" : "not supported");
    write_row(out, "s_tape_over_graph", point.s_tape_over_graph, layout, supported(layout) ? "supported" : "not supported");
    std::fprintf(out, "recording_cost_graph,%.17g,,,\n", point.median[0] - point.median[1]);
    std::fprintf(out, "recording_cost_tape,%.17g,,,\n", point.median[2] - point.median[3]);
    std::fclose(out);
    std::printf("H1 %s, H2 %s, H3 %s; wrote %s\n", h1, supported(interaction_interval) ? "supported" : "not supported", supported(layout) ? "supported" : "not supported", argv[2]);
    return 0;
}
