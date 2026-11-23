#include "linalg.h"

#include <cassert>

Matrix make_matrix(int rows, int cols) {
    assert(rows >= 0 && cols >= 0);
    return Matrix{rows, cols, std::vector<double>(rows * cols, 0.0)};
}

double& at(Matrix& m, int i, int j) {
    assert(i >= 0 && i < m.rows && j >= 0 && j < m.cols);
    return m.data[i * m.cols + j];
}

double at(const Matrix& m, int i, int j) {
    assert(i >= 0 && i < m.rows && j >= 0 && j < m.cols);
    return m.data[i * m.cols + j];
}
