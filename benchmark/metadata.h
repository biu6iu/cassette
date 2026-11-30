#pragma once

#include <cstdio>

// the "# key: value" lines every raw results file starts with
void write_metadata(std::FILE* out);
