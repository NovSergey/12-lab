#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from lab import *

def experiment(args):
    """Optimize student C for a fixed float64 affine/clamp pipeline."""
    lib = load_library('build/libkernel_o3.so', {
        'transform': ([DOUBLE_PTR, DOUBLE_PTR, ctypes.c_size_t, ctypes.c_double, ctypes.c_double], None)})
    rng = np.random.default_rng(42)
    alpha, beta = 1.25, -.2
    for n in (0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 257):
        x = rng.uniform(-3, 3, n)
        snapshot = x.copy()
        guarded = np.full(n+2, 123456.)
        lib.transform(ptr(x), ptr(guarded[1:-1]), n, alpha, beta)
        np.testing.assert_allclose(guarded[1:-1], np.clip(alpha*x+beta, 0., 1.), rtol=0, atol=0)
        np.testing.assert_array_equal(x, snapshot)
        assert guarded[0] == guarded[-1] == 123456.
    for x in (np.array([-3., 0., .16, .5, .96, 2.]), np.linspace(-1, 1, 65)):
        out = np.empty_like(x)
        lib.transform(ptr(x), ptr(out), x.size, alpha, beta)
        np.testing.assert_allclose(out, np.clip(alpha*x+beta, 0., 1.), rtol=0, atol=0)
    sizes = (64,) if args.check else (1024, 16384) if args.smoke else (1024, 65536, 1048576, 4194304)
    timings = []
    for n in sizes:
        for case, limits in [('mixed', (-3., 3.)), ('inside', (.2, .8)), ('below', (-3., -1.)), ('above', (2., 3.))]:
            x = rng.uniform(*limits, size=n)
            out = np.empty(n)
            px, py = ptr(x), ptr(out)
            def expression():
                return np.clip(alpha*x+beta, 0., 1.)
            def numpy_out():
                np.multiply(x, alpha, out=out)
                np.add(out, beta, out=out)
                return np.clip(out, 0., 1., out=out)
            def student():
                lib.transform(px, py, n, alpha, beta)
                return out
            expected = expression()
            for fn in (numpy_out, student):
                np.testing.assert_allclose(fn(), expected, rtol=0, atol=0)
            measured = measure_many(dict(numpy_expression=expression, numpy_out=numpy_out, c_student=student), args)
            timings += rows_from_timings(measured, n, n=n, case=case)
    return dict(title='Specialized C vs NumPy: affine clamp', timings=timings,
                conditions='Main competitor is preallocated numpy_out, not allocating expression. '
                           'Finite bounded inputs; alpha=1.25, beta=-0.2; ffp-contract=off, no fast-math; '
                           'input/output disjoint; exact-value equality required. No performance threshold is asserted.')

if __name__ == '__main__':
    run_main(experiment)
