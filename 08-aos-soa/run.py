#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from lab import *

def experiment(args):
    """Choose layout from the fields actually used; account for conversion separately."""
    rng, rows = np.random.default_rng(42), []
    sizes = (32,) if args.check else (1024, 16384) if args.smoke else (1024, 65536, 1048576)
    observations = []
    for n in sizes:
        points = np.ascontiguousarray(rng.normal(size=(n, 3)))
        x, y, z = (points[:, i].copy() for i in range(3))
        ax, ay, az = (points[:, i] for i in range(3))
        out, work = np.empty(n), np.empty(n)
        def only_x(view):
            np.square(view, out=out)
            return out
        def radius(vx, vy, vz):
            np.square(vx, out=out)
            np.square(vy, out=work)
            np.add(out, work, out=out)
            np.square(vz, out=work)
            np.add(out, work, out=out)
            return out
        def convert_then_radius():
            cx, cy, cz = (points[:, i].copy() for i in range(3))
            return radius(cx, cy, cz)
        references = {'only_x': x*x, 'radius': x*x+y*y+z*z}
        for case, methods in [
            ('only_x', {'aos': lambda: only_x(ax), 'soa': lambda: only_x(x)}),
            ('radius', {'aos': lambda: radius(ax, ay, az), 'soa': lambda: radius(x, y, z),
                        'convert_then_soa': convert_then_radius})]:
            for fn in methods.values():
                np.testing.assert_allclose(fn(), references[case], rtol=1e-12, atol=1e-12)
            measured = measure_many(methods, args)
            rows += rows_from_timings(measured, n, n=n, case=case)
        observations.append(dict(n=n, aos=describe(points), aos_x=describe(ax), soa_x=describe(x)))
    return dict(title='AoS and SoA', timings=rows, observations=observations,
                conditions='Identical coordinates. One-field and three-field workloads are distinct cases. '
                           'Same NumPy operations and preallocated work/output; conversion included only in labeled method. '
                           'This is not a fused AoS native kernel; no universal AoS/SoA winner follows.')

if __name__ == '__main__':
    run_main(experiment)
