#include "timing_csv.h"

#include <cstdio>
#include <sstream>

bool read_timing_csv(std::istream& in, TimingData& data) {
    const char* names[] = {"graph", "graph_reused", "tape", "tape_reused"};
    std::string line;
    while (std::getline(in, line) && line.rfind("# ", 0) == 0) {
        data.header_lines.push_back(line);
        std::size_t colon = line.find(": ");
        std::string key = line.substr(2, colon - 2);
        std::string value = line.substr(colon + 2);
        if (key == "batch_k") {
            data.batch_k = std::stoi(value);
        } else if (key == "repetitions") {
            data.repetitions = std::stoi(value);
        } else if (key == "min_batch_ns") {
            data.min_batch_ns = std::stoll(value);
        } else if (key == "git_dirty") {
            data.git_dirty = value == "yes";
        }
    }
    if (data.batch_k <= 0 || data.repetitions <= 0 || data.min_batch_ns <= 0) {
        std::printf("header is missing batch_k, repetitions or min_batch_ns\n");
        return false;
    }
    if (line != "rep,position,condition,batch_ns,max_error") {
        std::printf("unexpected column header: %s\n", line.c_str());
        return false;
    }

    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string rep, position, condition, batch_ns, max_error;
        std::getline(row, rep, ',');
        std::getline(row, position, ',');
        std::getline(row, condition, ',');
        std::getline(row, batch_ns, ',');
        std::getline(row, max_error, ',');
        int index = -1;
        for (int i = 0; i < 4; i++) {
            if (condition == names[i]) {
                index = i;
            }
        }
        if (index < 0) {
            std::printf("unknown condition in row: %s\n", line.c_str());
            return false;
        }
        long long ns = std::stoll(batch_ns);
        // written this way round so a NaN error is refused too
        if (!(std::stod(max_error) <= 1e-12)) {
            std::printf("gradient error above 1e-12 in row: %s\n", line.c_str());
            return false;
        }
        if (ns < data.min_batch_ns) {
            std::printf("batch shorter than min_batch_ns in row: %s\n", line.c_str());
            return false;
        }
        data.us_per_call[index].push_back(ns / 1000.0 / data.batch_k);
    }

    for (int i = 0; i < 4; i++) {
        if (static_cast<int>(data.us_per_call[i].size()) != data.repetitions) {
            std::printf("%s has %zu rows, expected %d\n", names[i], data.us_per_call[i].size(), data.repetitions);
            return false;
        }
    }
    return true;
}
