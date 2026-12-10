#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from lab import *

def experiment(args):
    """Find when a prepared contiguous copy repays its construction cost."""
    sizes = (32,) if args.check else (1024, 8192) if args.smoke else (4096, 65536, 262144)
    timings, estimates = [], []
    for n in sizes:
        for step in (2, 8, 16):
            storage = np.zeros(n*step)
            view = storage[::step]
            view[:] = np.linspace(-1, 2, n)
            dense = np.ascontiguousarray(view)
            assert not np.shares_memory(view, dense)
            np.testing.assert_array_equal(view, dense)
            reference = math.fsum(map(float, view))
            methods = {'strided_sum': lambda: np.sum(view, dtype=np.float64),
                       'dense_sum': lambda: np.sum(dense, dtype=np.float64),
                       'copy_only': lambda: np.ascontiguousarray(view)}
            measured = measure_many(methods, args)
            for name in ('strided_sum', 'dense_sum'):
                np.testing.assert_allclose(methods[name](), reference, rtol=1e-12, atol=1e-12)
            case = f'step{step}'
            timings += rows_from_timings(measured, n, n=n, case=case)
            if not args.check:
                estimate_available = all(name in measured for name in methods)
                saving = (measured['strided_sum']['seconds']-measured['dense_sum']['seconds']
                          if estimate_available else 0)
                k = max(1, math.floor(measured['copy_only']['seconds']/saving)+1) if saving > 0 else None
                # Validate complete paths near the estimated boundary, with bounded run time.
                trials = sorted({1, min(k or 8, 64), min(2*(k or 8), 64)})
                for repetitions in trials:
                    def direct():
                        total = 0.
                        for _ in range(repetitions):
                            total += np.sum(view, dtype=np.float64)
                        return total
                    def copied():
                        local = np.ascontiguousarray(view)
                        total = 0.
                        for _ in range(repetitions):
                            total += np.sum(local, dtype=np.float64)
                        return total
                    np.testing.assert_allclose(direct(), copied(), rtol=1e-12, atol=1e-12)
                    full = measure_many({'direct_repeated': direct, 'copy_then_repeat': copied}, args)
                    timings += rows_from_timings(full, n*repetitions, n=n, case=case,
                                                 repetitions=repetitions)
                estimates.append(dict(n=n, step=step, predicted_reuses=k,
                                      estimate_available=estimate_available,
                                      verification_reuses=trials, verification_cap=64))
    return dict(title='Copy break-even', timings=timings, estimates=estimates,
                conditions='copy_only includes allocation; complete copied path constructs one copy per call. '
                           'Threshold estimates are noisy; verification is capped at 64 reuses and may not reach the threshold.')

if __name__ == '__main__':
    run_main(experiment)
