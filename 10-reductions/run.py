#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from lab import *

def experiment(args):
    """Compare the same axis across C/F storage before comparing different reductions."""
    rng, timings, observations = np.random.default_rng(42), [], []
    shapes = ((8, 5), (5, 8)) if args.check else ((128, 32), (32, 128)) if args.smoke else ((1024, 1024), (4096, 256), (256, 4096))
    for shape in shapes:
        integers = rng.integers(-10, 11, size=shape, dtype=np.int64)
        arrays = {order: np.array(integers, dtype=np.float64, order=order) for order in ('C', 'F')}
        methods = {}
        references = {axis: integers.sum(axis=axis, dtype=np.int64) for axis in (0, 1)}
        for order, array in arrays.items():
            for axis in (0, 1):
                out = np.empty(shape[1-axis], dtype=np.float64)
                def reduce(array=array, axis=axis, out=out):
                    return np.sum(array, axis=axis, dtype=np.float64, out=out)
                np.testing.assert_array_equal(reduce(), references[axis])
                methods[f'{order}_axis{axis}'] = reduce
        measured = measure_many(methods, args)
        timings += rows_from_timings(measured, math.prod(shape), shape=list(shape), case=f'shape_{shape[0]}x{shape[1]}')
        observations.append(dict(shape=list(shape), layouts={o: describe(a) for o, a in arrays.items()}))
    return dict(title='Reduction axis and storage', timings=timings, observations=observations,
                conditions='Same values; small exact integers represented as float64. Output buffers prepared. '
                           'Compare one axis across C/F first; axis0 and axis1 produce differently shaped answers. '
                           'Iterator traversal and reduction strategy are implementation choices, not inferred from timing alone.')

if __name__ == '__main__':
    run_main(experiment)
