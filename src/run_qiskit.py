"""Qiskit version: the same discrete-time runs as run_all.py, with every
e^{-iHt} block built as a second-order Trotter circuit.

For each model the step circuit (e^{-iH tau}, W, ancilla reset) is built in
Qiskit; Aer gives its unitaries, from which the step channel follows exactly
(equal to Aer's density-matrix simulation with `reset`, checked for TFIM-4).
Compared: exact Hamiltonian simulation vs n_tau = 1, 4, 16 Trotter slices for
e^{-iH tau}; every e^{-+iH tau_s} uses one slice (tau_s ~ 0.1 is already small).

Usage:  .venv/Scripts/python src/run_qiskit.py     (writes results/qiskit/)
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from lindblad import paper_parameters, run_channel, run_discrete                     # noqa: E402
from models import tfim, hubbard_full, random_orthogonal_state, hubbard_initial_state  # noqa: E402
from qiskit_circuit import tfim_pauli, hubbard_pauli, step_kraus, gate_counts  # noqa: E402
from svgplot import two_panel_multi                                     # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'qiskit')
SLICES = [None, 16, 4, 1]          # None = exact e^{-iH tau}
TROTTER_S = 1
STYLE = {None: dict(color='#222222', width=3.5, label='exact H simulation'),
         16: dict(color='#2e6f8e', dash='6 3', label='Trotter, 16 slices'),
         4: dict(color='#c0392b', label='Trotter, 4 slices'),
         1: dict(color='#e0a100', label='Trotter, 1 slice')}


def setups():
    H, A = tfim(4)
    psi0, gs = random_orthogonal_state(H, 1)
    yield 'TFIM-4', tfim_pauli(4), H, H, psi0, gs, dict(tau=1.0, r=1, T=80)
    H, A = tfim(6)
    psi0, gs = random_orthogonal_state(H, 1)
    yield 'TFIM-6', tfim_pauli(6), H, H, psi0, gs, dict(tau=1.0, r=2, T=200)
    # Hubbard: qubits hold the full Fock space; the state stays at half filling
    Hf, Af, H0f, keep = hubbard_full()
    Hs, H0s = Hf[np.ix_(keep, keep)], H0f[np.ix_(keep, keep)]
    psi_s, gs_s = hubbard_initial_state(Hs, H0s)
    psi0, gs = np.zeros(len(Hf)), np.zeros(len(Hf))
    psi0[keep], gs[keep] = psi_s, gs_s
    yield 'Hubbard-4', hubbard_pauli(), Hf, Hs, psi0, gs, dict(tau=0.5, r=2, T=100)


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = {}
    for name, (Hq, Aq), H, H_sector, psi0, gs, run in setups():
        A_np = Aq.to_matrix()
        p = paper_parameters(H_sector)          # exact ||H|| and gap, as in the paper
        tag = name.lower()
        series, info = [], {}
        cols, header = [], []
        for n_tau in SLICES:
            t0 = time.time()
            if n_tau is None:
                # exact reference from NumPy: a Qiskit circuit of exact dense blocks gives
                # the same Kraus operators to 1e-15 (TFIM-4 check) but needs GBs of memory
                # for Hubbard (thousands of 256x256 unitary gates)
                res = run_discrete(H, A_np, psi0, gs, p=p, **run)
            else:
                UH, K0, K1 = step_kraus(Hq, Aq, p, run['tau'], run['r'], n_tau, TROTTER_S)
                res = run_channel(UH, K0, K1, H, psi0, gs, p=p, **run)
            key = 'exact' if n_tau is None else f'trotter_{n_tau}'
            info[key] = dict(final_overlap=float(res['p0'][-1]), seconds=round(time.time() - t0, 1))
            series.append(dict(t=res['t'], tH=res['tH'], y=res['p0'], **STYLE[n_tau]))
            if not cols:
                cols += [res['t'], res['tH']]
                header += ['lindblad_time', 'hamiltonian_sim_time']
            cols.append(res['p0'])
            header.append(f'p0_{key}')
            print(f"{name} {key:>10}: final p0 = {res['p0'][-1]:.4f}  [{time.time()-t0:.1f}s]")
        cx, total = gate_counts(Hq, Aq, p, run['tau'], run['r'], 4, TROTTER_S)
        n_steps = int(round(run['T'] / run['tau']))
        info.update(qubits=Hq.num_qubits + 1, cx_per_step=cx, gates_per_step=total, steps=n_steps,
                    cx_total=cx * n_steps, **run)
        print(f"{name}: {Hq.num_qubits + 1} qubits, {cx} CNOT / {total} gates per step (4 slices)")
        summary[name] = info
        np.savetxt(os.path.join(OUT, f'{tag}.csv'), np.column_stack(cols), delimiter=',',
                   header=','.join(header), comments='', fmt='%.10g')
        lab = f'τ = {run["tau"]:g}, r = {run["r"]}'
        two_panel_multi(os.path.join(OUT, f'{tag}_trotter.svg'), f'{name} in Qiskit: Trotterized e^(-iHτ) ({lab})',
                        series,
                        dict(xlabel='Lindblad simulation time', ylabel='overlap p₀', ref=1.0),
                        dict(xlabel='total Hamiltonian simulation time', ylabel='overlap p₀', log=True, ref=1.0))
    with open(os.path.join(OUT, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)


if __name__ == '__main__':
    main()
