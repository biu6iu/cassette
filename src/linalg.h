#pragma once

#include <vector>

struct Matrix {
    int rows;
    int cols;
    std::vector<double> data;  // row-major: element (i, j) is at i * cols + j
};

Matrix make_matrix(int rows, int cols);

double& at(Matrix& m, int i, int j);
double at(const Matrix& m, int i, int j);
