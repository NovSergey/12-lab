/* Starter implementation. Improve this kernel; keep the interface and contract.
 * Do not add fast-math or assume a particular n multiple. NaN/Inf are optional extension.
 */
#include <stddef.h>
void transform(const double *restrict x, double *restrict y,
               size_t n, double alpha, double beta) {
    for (size_t i = 0; i < n; ++i) {
        double value = alpha*x[i]+beta;
        if (value < 0.0) value = 0.0;
        if (value > 1.0) value = 1.0;
        y[i] = value;
    }
}
