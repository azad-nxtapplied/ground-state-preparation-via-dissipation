"""Plot the end-to-end circuit runs (shots) against the exact averages.

Usage:  python src/plot_circuit.py     (after run_all.py and run_circuit.py)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from svgplot import two_panel_multi   # noqa: E402

R = os.path.join(os.path.dirname(__file__), '..', 'results')
load = lambda f: np.loadtxt(os.path.join(R, f), delimiter=',', skiprows=1)
RUNS = {'TFIM-4': '\u03c4 = 1, r = 1', 'TFIM-6': '\u03c4 = 1, r = 2', 'Hubbard-4': '\u03c4 = 0.5, r = 2'}

for name, lab in RUNS.items():
    tag = name.lower()
    ex, sh = load(f'{tag}.csv'), load(f'circuit/{tag}.csv')
    series = [dict(t=ex[:, 0], tH=ex[:, 1], y=ex[:, 2], color='#222222', width=3.5, label='exact Lindblad step (NumPy)'),
              dict(t=sh[:, 0], tH=sh[:, 1], y=sh[:, 2], color='#c0392b', width=1.6, label='quantum circuit, 100 shots')]
    two_panel_multi(os.path.join(R, 'circuit', f'{tag}_circuit.svg'),
                    f'{name}: full circuit with mid-circuit measurement ({lab})', series,
                    dict(xlabel='Lindblad simulation time', ylabel='overlap p\u2080', ref=1.0),
                    dict(xlabel='total Hamiltonian simulation time', ylabel='overlap p\u2080', log=True, ref=1.0))
    print(f'{name}: final p0 exact {ex[-1,2]:.3f}, circuit {sh[-1,2]:.3f}; ancilla=1 rate {np.nanmean(sh[:,3]):.3f}')
