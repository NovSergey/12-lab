#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from lab import *


def loop_method(case, a, b, out):
    """Same interpreted indexed loops for Python lists and ndarray scalars."""
    def run():
        if case == 'add':
            for i in range(len(a)):
                out[i] = a[i] + b[i]
            return out
        if case == 'affine':
            for i in range(len(a)):
                out[i] = 1.25*a[i] - .2
            return out
        total = 0.0
        if case == 'sum':
            for i in range(len(a)):
                total += a[i]
        else:
            for i in range(len(a)):
                total += a[i]*b[i]
        return total
    return run


def check_kernels(libraries, rng):
    """Independent small checks, including tails, empty reductions and output guards."""
    alpha, beta = np.float64(1.25), np.float64(-.2)
    for n in (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 257):
        a, b = rng.normal(size=n), rng.normal(size=n)
        saved_a, saved_b = a.copy(), b.copy()
        sum_reference = math.fsum(map(float, a))
        dot_reference = math.fsum(float(x)*float(y) for x, y in zip(a, b))
        for library in libraries.values():
            guarded = np.full(n+2, 123456., dtype=np.float64)
            out = guarded[1:-1]
            library.add(ptr(a), ptr(b), ptr(out), n)
            np.testing.assert_array_equal(out, a+b)
            assert guarded[0] == guarded[-1] == 123456.
            guarded[:] = 123456.
            library.affine(ptr(a), ptr(out), n, alpha, beta)
            np.testing.assert_array_equal(out, alpha*a+beta)
            assert guarded[0] == guarded[-1] == 123456.
            for function in (library.sum_naive, library.sum_four):
                np.testing.assert_allclose(function(ptr(a), n), sum_reference,
                                           rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(library.dot_naive(ptr(a), ptr(b), n), dot_reference,
                                       rtol=1e-11, atol=1e-12)
        np.testing.assert_array_equal(a, saved_a)
        np.testing.assert_array_equal(b, saved_b)
        np.testing.assert_allclose(np.dot(a, b), dot_reference, rtol=1e-11, atol=1e-12)


def experiment(args):
    """Four problems, the same C source at O0/O3, NumPy and optional SIMD diagnostics."""
    selected_case = os.environ.get('LAB_CASE', 'all')
    all_cases = ('add', 'affine', 'sum', 'dot')
    if selected_case not in ('all', *all_cases):
        raise ValueError('LAB_CASE must be all, add, affine, sum or dot')
    signature = {
        'add': ([DOUBLE_PTR, DOUBLE_PTR, DOUBLE_PTR, ctypes.c_size_t], None),
        'affine': ([DOUBLE_PTR, DOUBLE_PTR, ctypes.c_size_t, ctypes.c_double, ctypes.c_double], None),
        'sum_naive': ([DOUBLE_PTR, ctypes.c_size_t], ctypes.c_double),
        'sum_four': ([DOUBLE_PTR, ctypes.c_size_t], ctypes.c_double),
        'dot_naive': ([DOUBLE_PTR, DOUBLE_PTR, ctypes.c_size_t], ctypes.c_double),
    }
    variants = ['o0', 'o3']
    if os.environ.get('LAB_NO_VECTOR') == '1':
        variants.append('o3_novec')
    libraries = {v: load_library(Path('build')/f'libkernel_{v}.so', signature) for v in variants}
    rng = np.random.default_rng(42)
    check_kernels(libraries, rng)
    sizes = ((64,) if args.check else (1024, 65536) if args.smoke
             else (1024, 65536, 1048576, 4194304))
    alpha, beta = np.float64(1.25), np.float64(-.2)
    timings, checks = [], []
    for n in sizes:
        # Positive reduction inputs avoid an accidentally near-zero relative-error denominator.
        a, b = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
        pa, pb = ptr(a), ptr(b)
        list_a, list_b = a.tolist(), b.tolist()
        for case in all_cases:
            if selected_case not in ('all', case):
                continue
            outputs = ({name: np.empty(n) for name in ('numpy', *(f'c_{v}' for v in variants))}
                       if case in ('add', 'affine') else {})
            methods = {}
            methods['python_list_loop'] = loop_method(case, list_a, list_b, [0.0]*n)
            methods['python_ndarray_loop'] = loop_method(case, a, b, np.empty(n))
            if case == 'add':
                reference = a+b
                methods['numpy'] = lambda: np.add(a, b, out=outputs['numpy'])
                for variant, library in libraries.items():
                    out = outputs['c_'+variant]
                    pc = ptr(out)
                    def native(library=library, pc=pc, out=out):
                        library.add(pa, pb, pc, n)
                        return out
                    methods['c_'+variant] = native
                work = n
            elif case == 'affine':
                reference = alpha*a+beta
                def numpy_out():
                    np.multiply(a, alpha, out=outputs['numpy'])
                    return np.add(outputs['numpy'], beta, out=outputs['numpy'])
                methods['numpy'] = numpy_out
                methods['numpy_expression'] = lambda: alpha*a+beta
                for variant, library in libraries.items():
                    out = outputs['c_'+variant]
                    pc = ptr(out)
                    def native(library=library, pc=pc, out=out):
                        library.affine(pa, pc, n, alpha, beta)
                        return out
                    methods['c_'+variant] = native
                work = 2*n
            elif case == 'sum':
                reference = math.fsum(map(float, a))
                methods['numpy'] = lambda: np.sum(a, dtype=np.float64)
                for variant, library in libraries.items():
                    methods['c_'+variant] = lambda library=library: library.sum_naive(pa, n)
                methods['c_four_accumulators'] = lambda: libraries['o3'].sum_four(pa, n)
                work = max(0, n-1)
            else:
                reference = math.fsum(float(x)*float(y) for x, y in zip(a, b))
                methods['numpy'] = lambda: np.dot(a, b)
                methods['numpy_product_sum'] = lambda: np.sum(a*b, dtype=np.float64)
                for variant, library in libraries.items():
                    methods['c_'+variant] = lambda library=library: library.dot_naive(pa, pb, n)
                work = 2*n
            # Always validate every implementation, even when profile mode times just one.
            for method, function in methods.items():
                actual = function()
                if case in ('add', 'affine'):
                    np.testing.assert_array_equal(actual, reference)
                else:
                    np.testing.assert_allclose(actual, reference, rtol=1e-11, atol=1e-12)
                maximum = float(np.max(np.abs(np.asarray(actual)-reference)))
                scale = max(float(np.max(np.abs(reference))), 1e-300)
                checks.append(dict(case=case, n=n, method=method,
                                   max_absolute_difference=maximum,
                                   max_difference_over_max_reference=maximum/scale))
            measured = measure_many(methods, args)
            timings += rows_from_timings(measured, n, n=n, case=case+'_float64',
                                        useful_flop_model=work)
    return dict(
        title='NumPy vs C vs Python loops: add, affine, sum, dot', timings=timings, checks=checks,
        selected_case=selected_case, c_variants=variants,
        conditions='Same C source at O0 and O3; strict floating point, FMA contraction disabled. '
                   'Inputs, pointers and output buffers prepared before timing. Python/native call included. '
                   'numpy_expression and numpy_product_sum include temporary allocations. '
                   'Python list conversion and loop output buffers are prepared before timing; '
                   'Python arithmetic and scalar indexing remain inside timing. '
                   'SIMD-disabled O3 and four accumulators are labeled diagnostic implementations. '
                   'No performance winner is asserted.',
        work_models={
            'add': 'W=n; logical array traffic: two reads plus one write, 24*n bytes',
            'affine': 'W=2*n; fused C: 16*n logical bytes; preallocated NumPy pipeline: 32*n',
            'sum': 'W=n-1 shared useful-work model; input read model: 8*n bytes; orders differ',
            'dot': 'W=2*n approximate shared model; two inputs: 16*n bytes; product_sum also writes/reads a temporary',
            'note': 'These are logical models, not measured RAM traffic or literal instruction counts.'})


if __name__ == '__main__':
    run_main(experiment)
