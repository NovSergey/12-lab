"""Shared measurement protocol; no CPU-specific performance thresholds."""
import argparse
import contextlib
import ctypes
import hashlib
import json
import math
import os
import platform
import random
import select
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

DOUBLE_PTR = ctypes.POINTER(ctypes.c_double)
UINT64_PTR = ctypes.POINTER(ctypes.c_uint64)


def ptr(array, pointer=DOUBLE_PTR):
    return array.ctypes.data_as(pointer)


def load_library(path, signatures):
    library = ctypes.CDLL(str(Path(path).resolve()))
    for name, (arguments, result) in signatures.items():
        function = getattr(library, name)
        function.argtypes, function.restype = arguments, result
    return library


def measure_many(methods, args):
    """Warm up, calibrate, then interleave methods. Each function must be repeatable."""
    if args.profile_method:
        methods = {name: fn for name, fn in methods.items() if name == args.profile_method}
        if not methods:
            return {}
        args.profile_seen = True
    if args.check:
        for function in methods.values():
            function()
        return {}
    samples = {name: [] for name in methods}
    loops = {}
    target = 0.002 if args.smoke else 0.015
    for name, function in methods.items():
        function()
        start = perf_counter()
        function()
        elapsed = perf_counter() - start
        loops[name] = (args.profile_loops if args.profile_method else
                       max(1, min(2000, math.ceil(target/max(elapsed, 1e-9)))))
    generator = random.Random(42)
    repeats = 3 if args.smoke else args.repeats
    for _ in range(repeats):
        order = list(methods)
        generator.shuffle(order)
        for name in order:
            with perf_region(args):
                start = perf_counter()
                for _ in range(loops[name]):
                    methods[name]()
                samples[name].append((perf_counter()-start)/loops[name])
    return {
        name: dict(seconds=statistics.median(values), samples_seconds=values,
                   loops_per_sample=loops[name])
        for name, values in samples.items()
    }


@contextlib.contextmanager
def perf_region(args):
    """Optional perf stat FIFO control: exclude imports, setup, warmup and checks."""
    if not args.perf_fifos:
        yield
        return
    if args.perf_descriptors is None:
        args.perf_descriptors = tuple(os.open(path, os.O_RDWR) for path in args.perf_fifos)
    command, acknowledgement = args.perf_descriptors
    def control(message):
        os.write(command, (message+'\n').encode())
        ready, _, _ = select.select([acknowledgement], [], [], 15)
        if not ready or not os.read(acknowledgement, 1024).startswith(b'ack'):
            raise RuntimeError('perf control acknowledgement missing; inspect the perf log')
    control('enable')
    try:
        yield
    finally:
        control('disable')


def rows_from_timings(timings, elements, **fields):
    return [dict(method=name, elements=elements,
                 nanoseconds_per_element=value['seconds']*1e9/elements,
                 **fields, **value) for name, value in timings.items()]


def describe(array):
    return dict(shape=list(array.shape), dtype=array.dtype.name,
                itemsize=array.itemsize, strides=list(array.strides),
                nbytes=array.nbytes, c_contiguous=array.flags.c_contiguous,
                f_contiguous=array.flags.f_contiguous)


def line_count(offsets, width, line_size, base_mod=0):
    """Count touched lines, including an element crossing a line boundary."""
    touched = set()
    for offset in offsets:
        first = (base_mod+offset)//line_size
        last = (base_mod+offset+width-1)//line_size
        touched.update(range(first, last+1))
    return len(touched)


def cpu_model():
    path = Path('/proc/cpuinfo')
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith(('model name', 'Hardware')):
                return line.split(':', 1)[1].strip()
    return platform.processor() or 'unknown'


def run_main(experiment):
    parser = argparse.ArgumentParser(description=experiment.__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check', action='store_true', help='small correctness checks; no benchmark')
    modes.add_argument('--smoke', action='store_true', help='small measurements; not final performance data')
    parser.add_argument('--output', type=Path, default=Path('results/run.json'))
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--cpu', type=int, help='pin to one allowed logical CPU on Linux')
    parser.add_argument('--profile-method', help='measure only this method; checks still cover all methods')
    parser.add_argument('--profile-loops', type=int, default=20, help='fixed calls per series in profile mode')
    parser.add_argument('--perf-fifos', nargs=2, metavar=('COMMAND', 'ACK'), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.profile_seen, args.perf_descriptors = False, None
    if args.repeats < 1 or args.profile_loops < 1:
        parser.error('--repeats and --profile-loops must be positive')
    if args.perf_fifos and (not args.profile_method or args.check):
        parser.error('perf control requires --profile-method and cannot use --check')
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    with threadpool_limits(limits=1, user_api='blas'):
        try:
            report = experiment(args)
        finally:
            for descriptor in args.perf_descriptors or ():
                os.close(descriptor)
        if args.profile_method and not args.profile_seen:
            parser.error('the requested profile method was not found')
        runtime = np.show_config(mode='dicts')
        report['environment'] = dict(
            platform=platform.platform(), machine=platform.machine(), cpu=cpu_model(),
            python=platform.python_version(), numpy=np.__version__,
            affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
            threadpools=threadpool_info(), numpy_config=runtime)
        report['build'] = {str(path): path.read_text() for path in Path('build').glob('*.txt')}
        report['native_sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in Path('build').glob('*.so')}
        report['source_sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in (Path('run.py'), Path('kernel.c'), Path(__file__))
                                  if path.is_file()}
    report['protocol'] = dict(
        mode='check' if args.check else 'smoke' if args.smoke else 'measurement',
        timer='perf_counter wall time; median of interleaved batched repeats',
        repeated_arrays=True, forced_cache_flush=False,
        seed=42,
        allocation='see per-task conditions; Python/native calls included',
        hardware_cache_counters='external perf with FIFO control' if args.perf_fifos else 'not collected',
        profiled_method=args.profile_method,
        fixed_calls_per_series=args.profile_loops if args.profile_method else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                      default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
                                      allow_nan=False)+'\n')
    print('PASS', Path.cwd().name, args.output)
    for row in report.get('timings', []):
        print(row.get('case', ''), row.get('n', row.get('shape', '')),
              row['method'], f"{row['seconds']*1e3:.4f} ms")
