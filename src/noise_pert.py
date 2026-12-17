"""Exact first-order effect of gate noise on the overlap curve.

For small p the noisy step is  E_p = E_0 + p D + O(p^2), with
  D(rho) = sum over gates of (step with one Pauli error after that gate, averaged
           over the Paulis) - (number of gates) E_0(rho) + (faulty reset term).
Then rho_m(p) = rho_m(0) + p delta_m with delta_{m+1} = E_0(delta_m) + D(rho_m(0)),
so p0(m; p) = p0(m; 0) + p <psi_0|delta_m|psi_0>. Valid while p * gates / gamma << 1,
which is the regime around the threshold p_c. No sampling noise.

Usage: python src/noise_pert.py MODEL STEPS OUT.json [probe]
       (probe: time one application of D and stop)
"""
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_sim as ns                            # noqa: E402

G = ns.G


def conj1(X, U, q, nq):
    X = ns.apply1(X, U, q, nq)
    return ns.apply1(X.conj().T, U, q, nq).conj().T


def dep(X, q, nq):
    """I_q (x) Tr_q X."""
    d = 2 ** nq
    hi, lo = d >> (q + 1), 1 << q
    t = X.reshape(hi, 2, lo, hi, 2, lo)
    Z = t[:, 0, :, :, 0, :] + t[:, 1, :, :, 1, :]
    out = np.zeros_like(t)
    out[:, 0, :, :, 0, :] = Z
    out[:, 1, :, :, 1, :] = Z
    return out.reshape(d, d)


def one_error_sum(rho):
    """Tr_anc of sum_g (step with one averaged Pauli error after gate g)."""
    gates, perms, nq, h = G['gates'], G['perms'], G['nq'], G['half']
    d = 2 * h
    X = np.zeros((d, d), dtype=complex)
    X[:h, :h] = rho
    Y = np.zeros((d, d), dtype=complex)
    for kind, q0, q1, U in gates:
        if kind == 'cx':
            pm = perms[(q0, q1)]
            X = X[pm][:, pm]
            Y = Y[pm][:, pm]
            Y += (4 * dep(dep(X, q0, nq), q1, nq) - X) / 15
        else:
            X = conj1(X, U, q0, nq)
            Y = conj1(Y, U, q0, nq)
            Y += (2 * dep(X, q0, nq) - X) / 3
    return Y[:h, :h] + Y[h:, h:]


def E0(rho, anc=0):
    h, U = G['half'], G['U']
    c = slice(0, h) if anc == 0 else slice(h, 2 * h)
    K0, K1 = U[:h, c], U[h:, c]
    return K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T


def D(rho):
    ng = len(G['gates'])
    return one_error_sum(rho) - ng * E0(rho) + E0(rho, 1) - E0(rho)


def main():
    name, steps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    meta = ns.build(name, 8)
    gs, phi = G['gs'], G['phi']
    rho = np.outer(phi, phi.conj())
    rhos = [rho]
    for _ in range(steps):
        rhos.append(E0(rhos[-1]))
    if len(sys.argv) > 4:                                  # timing probe: one application of D
        t0 = time.time()
        d = D(rhos[5])
        print(f'probe {name}: one D takes {time.time()-t0:.2f}s, trace {abs(np.trace(d)):.1e}', flush=True)
        return
    if name == 'TFIM-4':
        sel = list(range(steps))
    else:
        sel = sorted(set(list(range(0, 40)) + list(range(40, 200, 8)) + list(range(200, steps, 25)) + [steps - 1]))
    t0 = time.time()
    with mp.get_context('fork').Pool(int(os.environ.get('NPROC', '4'))) as pool:
        Ds = pool.map(D, [rhos[m] for m in sel], chunksize=1)
    print(f'{name}: {len(sel)} applications of D in {time.time()-t0:.0f}s', flush=True)

    def D_at(m):                                           # linear interpolation in m
        j = int(np.searchsorted(sel, m))
        if sel[j] == m:
            return Ds[j]
        a, b = sel[j - 1], sel[j]
        w = (m - a) / (b - a)
        return (1 - w) * Ds[j - 1] + w * Ds[j]

    delta = np.zeros_like(rho)
    p0 = [float(np.real(gs.conj() @ rhos[0] @ gs))]
    slope = [0.0]
    for m in range(steps):
        delta = E0(delta) + D_at(m)
        p0.append(float(np.real(gs.conj() @ rhos[m + 1] @ gs)))
        slope.append(float(np.real(gs.conj() @ delta @ gs)))
    json.dump(dict(model=name, steps=steps, n1=meta['n1'], n2=meta['n2'], p0=p0, slope=slope), open(out, 'w'))
    print(f'{name}: p0(inf) = {p0[-1]:.5f}, d p0 / d p at the end = {slope[-1]:.4g}', flush=True)
    for eta in (0.005, 0.01):
        if p0[-1] > 1 - eta:
            print(f'  eta = {eta}: plateau stays above {1-eta} for p < {(p0[-1] - (1 - eta)) / -slope[-1]:.3g}')
        else:
            print(f'  eta = {eta}: noiseless plateau is already below {1-eta}')


if __name__ == '__main__':
    main()
