#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from lab import *

def experiment(args):
    """Same four cycles and same loads; serial chains versus four interleaved chains."""
    signature = {name: ([UINT64_PTR, UINT64_PTR, ctypes.c_size_t], ctypes.c_uint64)
                 for name in ('walk_serial', 'walk_four')}
    lib = load_library('build/libkernel_o3.so', signature)
    sizes = (64,) if args.check else (1024, 16384) if args.smoke else (1024, 65536, 1048576, 2097152)
    rng, timings = np.random.default_rng(42), []
    for n in sizes:
        permutation = rng.permutation(n).astype(np.uint64)
        groups = permutation.reshape(4, -1)
        next_index = np.empty(n, dtype=np.uint64)
        for group in groups:
            next_index[group] = np.roll(group, -1)
        heads = groups[:, 0].copy()
        chain_length = n//4
        pn, ph = ptr(next_index, UINT64_PTR), ptr(heads, UINT64_PTR)
        methods = {'serial_chains': lambda: lib.walk_serial(pn, ph, chain_length),
                   'four_interleaved': lambda: lib.walk_four(pn, ph, chain_length)}
        expected = n*(n-1)//2
        assert all(fn() == expected for fn in methods.values())
        measured = measure_many(methods, args)
        timings += rows_from_timings(measured, n, n=n, case='random_cycles', array_bytes=next_index.nbytes)
    assert lib.walk_serial(ptr(next_index, UINT64_PTR), ptr(heads, UINT64_PTR), 0) == 0
    assert lib.walk_four(ptr(next_index, UINT64_PTR), ptr(heads, UINT64_PTR), 0) == 0
    return dict(title='Dependent loads', timings=timings,
                conditions='Each call visits all indices once: n dependent loads total in both methods. '
                           'Same randomized four cycles; integer checksums, not floating-point work. '
                           'Four independent chains use one OS thread, not four threads.')

if __name__ == '__main__':
    run_main(experiment)
