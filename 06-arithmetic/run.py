#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from lab import *

def experiment(args):
    """Storage dtype, intermediate arithmetic and accumulator are distinct."""
    a = np.array([100, 120], dtype=np.int8)
    with np.errstate(over='ignore'):
        wrong = np.sum(a*a, dtype=np.int64)
    fixed = np.sum(a.astype(np.int64)**2, dtype=np.int64)
    exact = sum(int(value)**2 for value in a)
    assert int(wrong) != exact and int(fixed) == exact == 24400
    print('int8 square then int64 sum:', wrong, '; widen before square:', fixed)
    v = np.array([2**24, 1, -(2**24)], dtype=np.float32)
    left = np.float32(np.float32(v[0]+v[1])+v[2])
    paired = np.float32(np.float32(v[0]+v[2])+v[1])
    assert float(left) == 0. and float(paired) == 1.
    wide = np.sum(v, dtype=np.float64)
    assert float(wide) == math.fsum(map(float, v)) == 1.
    # Do not prescribe a particular NumPy float32 sum implementation.
    observations = dict(integer_input=a.tolist(), intermediate_product=(a*a).tolist(),
                        wrong_sum=int(wrong), fixed_sum=int(fixed),
                        float_input=v.tolist(), left_order=float(left), paired_order=float(paired),
                        numpy_float32_sum=float(np.sum(v, dtype=np.float32)),
                        float64_sum=float(wide), exact_for_input_values=1.)
    spacing = np.spacing(np.float32(2**24))
    assert spacing == 2.
    observations['spacing_at_2_pow_24'] = float(spacing)
    return dict(title='Intermediate precision', observations=observations, timings=[],
                conditions='Explicit dtypes; reference represents the given input values. '
                           'Wide accumulation cannot undo overflow or rounding that already occurred.')

if __name__ == '__main__':
    run_main(experiment)
