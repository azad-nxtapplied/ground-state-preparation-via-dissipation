"""Figures for the gate-noise runs in results/noise (needs matplotlib).

  overlap_with_noise.png     overlap per step for several gate errors p
  overlap_near_threshold.png the same, plus a zoom around the bound p_c

Usage: python src/plot_noise.py
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'noise')
L = lambda f: json.load(open(os.path.join(OUT, f)))
COL = {'1e-09': '#8a5cd0', '1e-08': '#d6589a', '1e-07': '#2a78d6', '1e-06': '#1baf7a',
       '1e-05': '#eda100', '0.0001': '#e34948', '0.001': '#4a3c8f'}
MODELS = [('TFIM-4', 'tfim4.json'), ('TFIM-6', 'tfim6.json'), ('Hubbard-4', 'hubbard4.json')]
# first-order bound p_c of the draft noise analysis, and the target 1 - eta it is for
BOUND = {'TFIM-4': (1.1e-8, 0.005), 'TFIM-6': (1.2e-9, 0.01)}
TITLE = 'Gate-level circuit with Pauli noise of probability $p$ on every gate and on the reset'


def ex(p):
    return r'$p=10^{%d}$' % int(round(np.log10(float(p))))


def full_scale(axes, low_noise_hubbard):
    for a, (name, f) in zip(axes, MODELS):
        d = L(f)
        m = np.arange(d['steps'] + 1)
        a.plot(m, d['noiseless']['p0'], color='#111', lw=2.2, label='no noise (exact)')
        noisy = dict(d['noisy'])
        if name == 'Hubbard-4' and low_noise_hubbard:
            noisy = {**L('hubbard4_low.json')['noisy'], **noisy}
        for p, v in noisy.items():
            y, s = np.array(v['p0']), np.array(v['p0_sem'])
            a.plot(m, y, color=COL[p], lw=1.6, label=ex(p))
            a.fill_between(m, y - s, y + s, color=COL[p], alpha=0.18, lw=0)
            if name == 'Hubbard-4':
                a.plot(m, v['sector'], color=COL[p], lw=1.0, ls='--')
        if name == 'Hubbard-4':
            a.plot([], [], color='#666', lw=1.0, ls='--', label='weight in half-filled sector')
        a.set_title(f"{name}: {d['n2']:,} CNOT + {d['n1']:,} one-qubit gates per step", fontsize=11)
        a.set_ylim(-0.02, 1.02)
        a.grid(alpha=0.25)
        a.legend(fontsize=8.5, loc='center right', frameon=False)
    axes[0].set_ylabel(r'overlap $p_0$ with the ground state')


def near_threshold(axes):
    zc = ['#2a78d6', '#1baf7a', '#eda100', '#e34948', '#4a3c8f']
    for a, (name, f) in zip(axes[:2], [('TFIM-4', 'pert_tfim4.json'), ('TFIM-6', 'pert_tfim6.json')]):
        pc, eta = BOUND[name]
        d = L(f)
        m = np.arange(d['steps'] + 1)
        p0, sl = np.array(d['p0']), np.array(d['slope'])
        a.plot(m, p0, color='#111', lw=2.2, label='no noise')
        for k, c in zip((0.5, 1, 2, 4, 8), zc):
            a.plot(m, p0 + k * pc * sl, color=c, lw=1.6, label=r'$p = %g\,p_c$' % k)
        a.axhline(1 - eta, color='#111', ls=':', lw=1.4)
        a.text(4, 1 - eta, r'target $1-\eta$ = %g' % (1 - eta), va='bottom', ha='left', fontsize=9)
        pstar = (p0[-1] - (1 - eta)) / -sl[-1]
        a.set_title('%s near the bound $p_c$ = %.1e\nplateau meets the target at $p$ = %.1e = %.1f $p_c$'
                    % (name, pc, pstar, pstar / pc), fontsize=10)
        a.set_ylim(1 - 3.2 * eta, 1.0005)
        a.set_xlim(0, d['steps'])
        a.grid(alpha=0.25)
        a.legend(fontsize=8.5, loc='lower right', frameon=False, ncol=2)
        a.set_xlabel('step $m$')
    axes[0].set_ylabel(r'overlap $p_0$ (zoom)')
    a = axes[2]
    d0, lo = L('hubbard4.json'), L('hubbard4_low.json')['noisy']
    m = np.arange(d0['steps'] + 1)
    p0 = np.array(d0['noiseless']['p0'])
    a.plot(m, p0, color='#111', lw=2.2, label='no noise')
    y9 = np.array(lo['1e-09']['p0'])
    a.plot(m, p0 + 0.1 * (y9 - p0), color='#2a78d6', lw=1.4, ls='-.', label=r'$p=10^{-10}$ (scaled from $10^{-9}$)')
    for p in ('1e-09', '1e-08'):
        y, s = np.array(lo[p]['p0']), np.array(lo[p]['p0_sem'])
        a.plot(m, y, color=COL[p], lw=1.6, label=ex(p))
        a.fill_between(m, y - s, y + s, color=COL[p], alpha=0.18, lw=0)
        a.plot(m, lo[p]['sector'], color=COL[p], lw=1.0, ls='--')
    a.plot([], [], color='#666', lw=1.0, ls='--', label='weight in half-filled sector')
    a.axhline(0.995, color='#111', ls=':', lw=1.4)
    a.text(198, 0.985, 'target 0.995', va='top', ha='right', fontsize=9)
    a.set_ylim(0.6, 1.005)
    a.set_xlim(0, 200)
    a.grid(alpha=0.25)
    a.legend(fontsize=8.5, loc='lower center', frameon=False)
    a.set_title('Hubbard-4 at very low noise\nno plateau, the overlap keeps falling', fontsize=10)
    a.set_xlabel('step $m$')


def main():
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    full_scale(ax, low_noise_hubbard=False)
    for a in ax:
        a.set_xlabel('step $m$')
    fig.suptitle(TITLE + ' (bands: standard error over trajectories)', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'overlap_with_noise.png'), dpi=140)

    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    full_scale(ax[0], low_noise_hubbard=True)
    near_threshold(ax[1])
    fig.suptitle(TITLE + '.  Top: full scale (trajectories).  Bottom: around the bound $p_c$.', fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'overlap_near_threshold.png'), dpi=140)


if __name__ == '__main__':
    main()
