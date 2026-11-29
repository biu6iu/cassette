#pragma once

#include "conditions.h"
#include "linalg.h"
#include "model/data_gen.h"

// each check prints PASS or FAIL per line and returns true only if every line passed
bool check_closed_form(Conditions& c, const Vector& beta0);
bool check_finite_differences(const Data& data, double tau, const Vector& beta0);
bool check_conditions(Conditions& c, const Vector& beta0);

bool run_verification(Conditions& c, const Data& data, double tau, const Vector& beta0);
