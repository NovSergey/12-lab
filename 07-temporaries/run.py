#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from lab import *

def experiment(args):
    """Compare allocation policies without confusing reuse with loop fusion."""
    rng, timings = np.random.default_rng(42), []
    sizes = (32,) if args.check else (1024, 16384) if args.smoke else (1024, 65536, 1048576)
    for n in sizes:
        x = rng.uniform(-2, 2, n)
        y = 2*x+1+rng.normal(0, .1, n)
        k, b = np.float64(1.8), np.float64(.9)
        work = np.empty(n)
        def expression():
            return np.sum((k*x+b-y)**2, dtype=np.float64)
        def named():
            t = k*x
            u = t+b
            r = u-y
            squared = r*r
            return np.sum(squared, dtype=np.float64)
        def with_buffer(buffer):
            np.multiply(x, k, out=buffer)
            np.add(buffer, b, out=buffer)
            np.subtract(buffer, y, out=buffer)
            np.square(buffer, out=buffer)
            return np.sum(buffer, dtype=np.float64)
        def reused():
            return with_buffer(work)
        def allocate_inside():
            return with_buffer(np.empty_like(x))
        methods = {'expression': expression, 'named_arrays': named,
                   'reused_out': reused, 'allocate_out_inside': allocate_inside}
        residual = k*x+b-y
        reference = math.fsum(map(float, residual*residual))
        for fn in methods.values():
            np.testing.assert_allclose(fn(), reference, rtol=1e-12, atol=1e-12)
        measured = measure_many(methods, args)
        timings += rows_from_timings(measured, n, n=n, case='sse_float64')
    return dict(title='Temporaries and out', timings=timings,
                conditions='Inputs excluded. expression/named include their temporary allocations; reused_out '
                           'excludes one preallocated work buffer; allocate_out_inside includes its allocation. '
                           'Named arrays remain live; RSS and actual memory traffic are not measured.')

if __name__ == '__main__':
    run_main(experiment)
