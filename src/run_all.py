"""Run the discrete-time Lindblad dynamics for the paper's three models.

Settings follow Section V of the paper and its reference notebooks:
  TFIM-4:    L=4, g=1.2, A=Z_1,      tau=1,   r=1, T=80
  TFIM-6:    L=6, g=1.2, A=Z_1,      tau=1,   r=2, T=200
  Hubbard-4: L=4, J=1, U=4, A=hop(1,2), tau=0.5, r=2, T=100
Filter (Eqs. 21-22): a=2.5||H||, da=0.5||H||, b=db=gap, S_s=5/db, tau_s ~ pi/(2a).

Usage:  python src/run_all.py      (writes into results/)
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from lindblad import paper_parameters, run_discrete            # noqa: E402
from models import tfim, hubbard, random_orthogonal_state, hubbard_initial_state  # noqa: E402
from svgplot import two_panel                                   # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results')


def setups():
    H, A = tfim(4, 1.2)
    psi0, gs = random_orthogonal_state(H, seed=1)
    yield 'TFIM-4', H, A, psi0, gs, dict(tau=1.0, r=1, T=80)
    H, A = tfim(6, 1.2)
    psi0, gs = random_orthogonal_state(H, seed=1)
    yield 'TFIM-6', H, A, psi0, gs, dict(tau=1.0, r=2, T=200)
    H, A, H0 = hubbard(4, 1.0, 4.0)
    psi0, gs = hubbard_initial_state(H, H0)
    yield 'Hubbard-4', H, A, psi0, gs, dict(tau=0.5, r=2, T=100)


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = {}
    for name, H, A, psi0, gs, run in setups():
        t0 = time.time()
        p = paper_parameters(H)
        res = run_discrete(H, A, psi0, gs, p=p, **run)
        tag = name.lower()
        np.savetxt(os.path.join(OUT, f'{tag}.csv'),
                   np.column_stack([res['t'], res['tH'], res['p0'], res['E']]),
                   delimiter=',', header='lindblad_time,hamiltonian_sim_time,overlap_p0,energy',
                   comments='', fmt='%.10g')
        lab = f'τ = {run["tau"]:g}, r = {run["r"]}'
        two_panel(os.path.join(OUT, f'{tag}_overlap.svg'), f'{name}: discrete-time Lindblad ({lab})',
                  dict(x=res['t'], y=res['p0'], xlabel='Lindblad simulation time', ylabel='overlap p₀', ref=1.0),
                  dict(x=res['tH'], y=res['p0'], xlabel='total Hamiltonian simulation time', ylabel='overlap p₀',
                       log=True, ref=1.0))
        E = np.linalg.eigvalsh(H)
        summary[name] = dict(dim=int(H.shape[0]), E0=float(E[0]), **{k: float(v) for k, v in p.items()},
                             **run, final_overlap=float(res['p0'][-1]), final_energy=float(res['E'][-1]),
                             total_H_time=float(res['tH'][-1]), kraus_err=float(res['kraus_err']),
                             trace_err=float(res['trace_err']), seconds=round(time.time() - t0, 1))
        print(f"{name}: dim={H.shape[0]} gap={p['gap']:.6f} M_s={p['M_s']} "
              f"final p0={res['p0'][-1]:.4f} E={res['E'][-1]:.4f} (E0={E[0]:.4f}) "
              f"H-time={res['tH'][-1]:.0f} kraus_err={res['kraus_err']:.1e} [{time.time()-t0:.1f}s]")
    with open(os.path.join(OUT, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)


if __name__ == '__main__':
    main()
