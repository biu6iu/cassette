#pragma once

#include <cstdint>

// the one place these are set, so every check and the benchmark use the same problem
const int n = 1000;
const int d = 32;
const double tau = 1.0;
const std::uint64_t data_seed = 20261124;
const std::uint64_t beta0_seed = 20261125;
// the replay gate's 100 points. Draw k uses replay_seed + k
const std::uint64_t replay_seed = 20261126;
const int replay_points = 100;

// benchmark protocol
const int warm_up_calls = 10;
const long long min_batch_ns = 10000000;
// calls per timed batch, shared by all four conditions. Set from ./build/benchmark --calibrate
const int batch_k = 512;
const int repetitions = 30;
const std::uint64_t shuffle_seed = 20261127;

// analysis
const int bootstrap_replicates = 10000;
const std::uint64_t bootstrap_seed = 20261128;
