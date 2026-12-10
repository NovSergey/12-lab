#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from lab import *

def experiment(args):
    """Predict addresses before running; distinguish array strides from cache-line mapping."""
    a = np.arange(24., dtype=np.float64).reshape(4, 6)
    samples = {'original': a, 'offset_slice': a[1:, 1:], 'step_slice': a[::2, 1::2],
               'transpose': a.T, 'reverse': a[::-1, ::-1],
               'broadcast_column': np.broadcast_to(a[:, :1], a.shape)}
    records = []
    base = a.ctypes.data
    for name, view in samples.items():
        indices = list(np.ndindex(view.shape))[:8]
        offsets = [view.ctypes.data-base + sum(i*s for i, s in zip(index, view.strides))
                   for index in indices]
        values = []
        for index, offset in zip(indices, offsets):
            # Independent address check: read one double from the computed address.
            value = ctypes.c_double.from_address(base+offset).value
            assert value == view[index]
            values.append(value)
        rec = dict(case=name, **describe(view), indices=indices, offsets_from_a=offsets,
                   values=values, shares_memory=np.shares_memory(a, view),
                   modeled_lines_base_aligned_64=line_count(offsets, 8, 64),
                   modeled_lines_base_offset_8=line_count(offsets, 8, 64, base_mod=8))
        records.append(rec)
        print(name, 'strides', view.strides, 'offsets', offsets)
    copy = a[:, ::2].copy()
    assert not np.shares_memory(copy, a)
    return dict(title='Address sequences', observations=records, timings=[],
                conditions='Traversal is explicitly np.ndindex row order; actual NumPy iteration can differ. '
                           '64-byte lines and base residues are hypothetical, not detected cache properties.')

if __name__ == '__main__':
    run_main(experiment)
