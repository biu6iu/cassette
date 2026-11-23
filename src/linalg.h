#pragma once

#include <vector>

struct Matrix {
    int rows;
    int cols;
    std::vector<double> data;  // row-major: element (i, j) is at i * cols + j
};

struct Vector {
    std::vector<double> data;
};

Matrix make_matrix(int rows, int cols);

double& at(Matrix& m, int i, int j);
double at(const Matrix& m, int i, int j);

Vector matvec(const Matrix& X, const Vector& v);
Vector matvec_transpose(const Matrix& X, const Vector& v);

Vector add(const Vector& a, const Vector& b);
Vector subtract(const Vector& a, const Vector& b);
Vector scale(double s, const Vector& a);
