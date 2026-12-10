#include <stddef.h>
void add(const double *restrict a, const double *restrict b,
         double *restrict c, size_t n) {
    for (size_t i = 0; i < n; ++i)
        c[i] = a[i] + b[i];
}

void affine(const double *restrict x, double *restrict y,
            size_t n, double alpha, double beta) {
    for (size_t i = 0; i < n; ++i)
        y[i] = alpha*x[i]+beta;
}

double sum_naive(const double *x, size_t n) {
    double total = 0.0;
    for (size_t i = 0; i < n; ++i)
        total += x[i];
    return total;
}

/* Explicitly different addition order: four independent dependency chains. */
double sum_four(const double *x, size_t n) {
    double a = 0.0, b = 0.0, c = 0.0, d = 0.0;
    size_t i = 0;
    for (; n - i >= 4; i += 4) {
        a += x[i]; b += x[i+1]; c += x[i+2]; d += x[i+3];
    }
    for (; i < n; ++i)
        a += x[i];
    return (a+b)+(c+d);
}

double dot_naive(const double *restrict a, const double *restrict b, size_t n) {
    double total = 0.0;
    for (size_t i = 0; i < n; ++i)
        total += a[i]*b[i];
    return total;
}
