#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from lab import *

def make_view(values, kind):
    n = values.size
    if kind == 'contiguous':
        out = np.empty(n)
    elif kind == 'offset':
        out = np.empty(n+1)[1:]
    elif kind.startswith('step'):
        step = int(kind[4:])
        out = np.empty(n*step)[::step]
    elif kind == 'reverse':
        out = np.empty(n)[::-1]
    else:
        raise ValueError(kind)
    out[:] = values
    return out


def experiment(args):
    """Same logical inputs, transformed storage: SIMD hypotheses are not proven by timing."""
    rng = np.random.default_rng(42)
    sizes = (33,) if args.check else (1024, 16384) if args.smoke else (1024, 16384, 262144)
    rows, observations = [], []
    for n in sizes:
        av, bv = rng.normal(size=n), rng.normal(size=n)
        for kind in ('contiguous', 'offset', 'step2', 'step8', 'reverse'):
            a, b = make_view(av, kind), make_view(bv, kind)
            out = np.empty(n)
            measured = measure_many({'numpy_add': lambda: np.add(a, b, out=out)}, args)
            np.testing.assert_array_equal(out, av+bv)
            rows += rows_from_timings(measured, n, n=n, case=kind)
            observations.append(dict(case=kind, n=n, a=describe(a),
                                     input_address_mod64=a.ctypes.data % 64))
        b = make_view(bv, 'contiguous')
        out = np.empty(n)
        a = np.broadcast_to(np.array([2.]), (n,))
        measured = measure_many({'numpy_add': lambda: np.add(a, b, out=out)}, args)
        np.testing.assert_array_equal(out, 2+bv)
        rows += rows_from_timings(measured, n, n=n, case='broadcast_scalar')
        assert a.strides == (0,)
    m = 8 if args.check else 64 if args.smoke else 512
    av, bv = rng.normal(size=(m, m)), rng.normal(size=(m, m))
    for order_a, order_b, order_out in (('C', 'C', 'C'), ('F', 'F', 'F'), ('F', 'C', 'C')):
        a, b = np.array(av, order=order_a), np.array(bv, order=order_b)
        out = np.empty((m, m), order=order_out)
        measured = measure_many({'numpy_add': lambda: np.add(a, b, out=out)}, args)
        np.testing.assert_array_equal(out, av+bv)
        rows += rows_from_timings(measured, m*m, shape=[m, m],
                                 case=f'orders_{order_a}{order_b}{order_out}')
    return dict(title='Array transformations', timings=rows, observations=observations,
                conditions='Each layout uses the same logical values except the explicitly labeled scalar-broadcast case. '
                           'Inputs/outputs prepared before timing; address mod64 is not a SIMD guarantee.')

if __name__ == '__main__':
    run_main(experiment)
