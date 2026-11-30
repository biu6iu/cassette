#pragma once

#include <string>
#include <vector>

#include "conditions.h"
#include "linalg.h"
#include "model/data_gen.h"

struct VerificationRow {
    std::string check;
    std::string conditions;
    double error;
    double tolerance;
    bool passed;
};

// runs all three checks even if one fails, so every problem shows at once
bool run_verification(Conditions& c, const Data& data, double tau, const Vector& beta0, std::vector<VerificationRow>& rows);
