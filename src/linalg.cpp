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

    Vector result{
        std::vector<double>(X.rows, 0.0)
    };

    for (int i = 0; i < X.rows; i++) {
        double sum = 0.0;
        for (int j = 0; j < X.cols; j++) {
            sum += at(X, i, j) * v.data[j];
        }
        result.data[i] = sum;
    }
    return result;
}

Vector matvec_transpose(const Matrix& X, const Vector& v) {
    assert(static_cast<int>(v.data.size()) == X.rows);

    Vector result{
        std::vector<double>(X.cols, 0.0)
    };

    // row by row rather than column by column, so X is read in memory order
    for (int i = 0; i < X.rows; i++) {
        for (int j = 0; j < X.cols; j++) {
            result.data[j] += at(X, i, j) * v.data[i];
        }
    }
    return result;
}

Vector add(const Vector& a, const Vector& b) {
    assert(a.data.size() == b.data.size());

    Vector result{
        std::vector<double>(a.data.size())
    };

    for (size_t i = 0; i < a.data.size(); i++) {
        result.data[i] = a.data[i] + b.data[i];
    }
    return result;
}

Vector subtract(const Vector& a, const Vector& b) {
    assert(a.data.size() == b.data.size());

    Vector result{
        std::vector<double>(a.data.size())
    };

    for (size_t i = 0; i < a.data.size(); i++) {
        result.data[i] = a.data[i] - b.data[i];
    }
    return result;
}

Vector scale(double s, const Vector& a) {
    Vector result{
        std::vector<double>(a.data.size())
    };
    
    for (size_t i = 0; i < a.data.size(); i++) {
        result.data[i] = s * a.data[i];
    }
    return result;
}
