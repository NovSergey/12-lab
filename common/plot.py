"""Plot nanoseconds per element from a task's JSON report."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('report', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
report = json.loads(args.report.read_text())
groups = defaultdict(list)
for row in report.get('timings', []):
    if 'elements' in row:
        key = row.get('case', '')+' / '+row['method']
        groups[key].append((row['elements'], row['nanoseconds_per_element']))
if not groups:
    parser.error('report has no timing rows with elements')
figure, axis = plt.subplots(figsize=(9, 6))
for label, values in groups.items():
    points = sorted(values)
    axis.plot([x for x, _ in points], [y for _, y in points], marker='o', label=label)
axis.set_xscale('log', base=2)
axis.set_yscale('log')
axis.set_xlabel('Work items per call (see task definition)')
axis.set_ylabel('Wall time, ns/element')
axis.set_title(report.get('title', 'Measurement'))
axis.grid(True, which='both', alpha=.25)
axis.legend(fontsize=8)
figure.tight_layout()
args.output.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(args.output)
print(args.output)
