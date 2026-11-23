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

Vector matvec(const Matrix& X, const Vector& v) {
    assert(static_cast<int>(v.data.size()) == X.cols);
    Vector result{std::vector<double>(X.rows, 0.0)};
    for (int i = 0; i < X.rows; i++) {
        double sum = 0.0;
        for (int j = 0; j < X.cols; j++) {
            sum += at(X, i, j) * v.data[j];
        }
        result.data[i] = sum;
    }
    return result;
}
