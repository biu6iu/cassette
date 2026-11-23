#include "check.h"
#include "linalg.h"

int main() {
    // make_matrix: shape and zero fill
    Matrix m = make_matrix(2, 3);
    check_close("make_matrix has rows * cols elements", 6.0, m.data.size(), 0.0);
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 3; j++) {
            check_close("make_matrix fills with zeros", 0.0, at(m, i, j), 0.0);
        }
    }

    // at: writing, const reading and row-major layout
    at(m, 0, 1) = 5.0;
    at(m, 1, 2) = 7.0;
    const Matrix& read_only = m;
    check_close("const at reads back a written element", 5.0, at(read_only, 0, 1), 0.0);
    // (1, 2) is the last element of a 2 x 3 matrix in row-major order
    check_close("row-major layout", 7.0, m.data[5], 0.0);

    // matvec: X v
    Matrix X = make_matrix(2, 3);
    X.data = {1, 2, 3,
              4, 5, 6};
    Vector v{{1, 2, 3}};
    Vector Xv = matvec(X, v);
    check_close("matvec has X.rows elements", 2.0, Xv.data.size(), 0.0);
    check_close("matvec row 0: 1*1 + 2*2 + 3*3", 14.0, Xv.data[0], 0.0);
    check_close("matvec row 1: 4*1 + 5*2 + 6*3", 32.0, Xv.data[1], 0.0);

    // matvec_transpose: X^T w, reusing X from above
    Vector w{{1, 2}};
    Vector Xtw = matvec_transpose(X, w);
    check_close("matvec_transpose has X.cols elements", 3.0, Xtw.data.size(), 0.0);
    check_close("matvec_transpose col 0: 1*1 + 4*2", 9.0, Xtw.data[0], 0.0);
    check_close("matvec_transpose col 1: 2*1 + 5*2", 12.0, Xtw.data[1], 0.0);
    check_close("matvec_transpose col 2: 3*1 + 6*2", 15.0, Xtw.data[2], 0.0);

    // add, subtract and scale, sharing a and b
    Vector a{{1, 2, 3}};
    Vector b{{4, 6, 9}};
    Vector sum = add(a, b);
    check_close("add [0]", 5.0, sum.data[0], 0.0);
    check_close("add [1]", 8.0, sum.data[1], 0.0);
    check_close("add [2]", 12.0, sum.data[2], 0.0);

    Vector diff = subtract(a, b);
    check_close("subtract is a - b, not b - a [0]", -3.0, diff.data[0], 0.0);
    check_close("subtract [1]", -4.0, diff.data[1], 0.0);
    check_close("subtract [2]", -6.0, diff.data[2], 0.0);

    Vector scaled = scale(2.5, a);
    check_close("scale [0]", 2.5, scaled.data[0], 0.0);
    check_close("scale [1]", 5.0, scaled.data[1], 0.0);
    check_close("scale [2]", 7.5, scaled.data[2], 0.0);

    return failure_count() == 0 ? 0 : 1;
}
