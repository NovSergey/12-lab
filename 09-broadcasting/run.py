#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from lab import *

def experiment(args):
    """Broadcast a row versus constructing an explicit repeated matrix."""
    rng, timings, observations = np.random.default_rng(42), [], []
    shapes = ((8, 4),) if args.check else ((64, 32), (256, 64)) if args.smoke else ((64, 32), (1024, 256), (2048, 1024))
    for m, n in shapes:
        a, row = rng.normal(size=(m, n)), rng.normal(size=n)
        repeated = np.tile(row, (m, 1))
        broadcast_view = np.broadcast_to(row, a.shape)
        out = np.empty_like(a)
        def broadcast():
            return np.subtract(a, row, out=out)
        def tiled_prepared():
            return np.subtract(a, repeated, out=out)
        def tile_only():
            return np.tile(row, (m, 1))
        def tile_then_subtract():
            local = np.tile(row, (m, 1))
            return np.subtract(a, local, out=out)
        expected = a-row
        for fn in (broadcast, tiled_prepared, tile_then_subtract):
            np.testing.assert_array_equal(fn(), expected)
        methods = dict(broadcast=broadcast, tile_prepared=tiled_prepared,
                       tile_only=tile_only, tile_and_subtract=tile_then_subtract)
        measured = measure_many(methods, args)
        timings += rows_from_timings(measured, m*n, shape=[m, n], case='subtract_row')
        observations.append(dict(shape=[m, n], broadcast_strides=list(broadcast_view.strides),
                                 broadcast_shares_memory=np.shares_memory(row, broadcast_view),
                                 row_bytes=row.nbytes, materialized_bytes=repeated.nbytes,
                                 output_bytes=out.nbytes))
        assert broadcast_view.strides[0] == 0
    return dict(title='Broadcast versus materialization', timings=timings, observations=observations,
                conditions='Output allocation excluded in all subtraction methods; tile allocation included only '
                           'in tile_only and tile_and_subtract. Broadcasting avoids repeated input storage, not output writes.')

if __name__ == '__main__':
    run_main(experiment)
