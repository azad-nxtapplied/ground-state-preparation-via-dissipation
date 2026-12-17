"""Gate-noise simulation of the single-ancilla ground-state circuit.

Uses the circuit of run_circuit.py (pieces(name)) and adds Pauli noise on every gate, simulated by quantum trajectories:

  - one-qubit gate on q : with probability p, X, Y or Z on q (each p/3)
  - CNOT on (c, t)      : with probability p, one of the 15 two-qubit Paulis
  - ancilla reset       : with probability p, X on the ancilla

The step is compiled to {cx, u}. It is cut into chunks whose unitaries are
precomputed; a chunk is simulated gate by gate only when an error falls in it.
The noiseless curve is exact (density matrix with the step's Kraus pair).

Usage: python src/noise_sim.py MODEL STEPS TRAJ OUT.json p1 p2 ...
       (NPROC=4 sets the number of worker processes, default 4)
"""
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qiskit import transpile                      # noqa: E402
from run_circuit import pieces                    # noqa: E402
from models import hubbard_full                   # noqa: E402

PAULI = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
G = {}


def apply1(psi, U, q, nq):
    """One-qubit matrix U on qubit q of psi (shape (2**nq, B))."""
    B = psi.shape[1]
    t = psi.reshape(-1, 2, 2 ** q, B)
    return np.einsum('ab,xblB->xalB', U, t).reshape(2 ** nq, B)


def cx_perm(c, t, nq):
    idx = np.arange(2 ** nq)
    return np.where((idx >> c) & 1, idx ^ (1 << t), idx)


def compile_step(name, n_chunks):
    prep, step, info = pieces(name)
    nq = info['n'] + 1
    tq = transpile(info['gates'], basis_gates=['cx', 'u'], optimization_level=1)
    gates = []
    for inst in tq.data:
        op = inst.operation
        qs = [tq.find_bit(b).index for b in inst.qubits]
        if op.name == 'cx':
            gates.append(('cx', qs[0], qs[1], None))
        elif op.name == 'u':
            gates.append(('u', qs[0], -1, np.asarray(op.to_matrix())))
        elif op.name in ('barrier',):
            continue
        else:
            raise ValueError(op.name)
    perms = {}
    for g in gates:
        if g[0] == 'cx' and (g[1], g[2]) not in perms:
            perms[(g[1], g[2])] = cx_perm(g[1], g[2], nq)
    bounds = np.linspace(0, len(gates), n_chunks + 1).astype(int)
    return gates, perms, bounds, info, nq


def run_gates(psi, gates, perms, nq, a, b, errors=None):
    """Apply gates[a:b]; errors = {gate index: (pauli on q0, pauli on q1)}."""
    for i in range(a, b):
        kind, q0, q1, U = gates[i]
        if kind == 'cx':
            psi = psi[perms[(q0, q1)]]
        else:
            psi = apply1(psi, U, q0, nq)
        if errors and i in errors:
            e0, e1 = errors[i]
            if e0:
                psi = apply1(psi, PAULI[e0], q0, nq)
            if e1:
                psi = apply1(psi, PAULI[e1], q1, nq)
    return psi


def build(name, n_chunks):
    gates, perms, bounds, info, nq = compile_step(name, n_chunks)
    dim = 2 ** nq
    t0 = time.time()
    chunks = []
    for k in range(n_chunks):
        chunks.append(run_gates(np.eye(dim, dtype=complex), gates, perms, nq, bounds[k], bounds[k + 1]))
    U = np.eye(dim, dtype=complex)
    for C in chunks:
        U = C @ U
    half = dim // 2
    n1 = sum(g[0] == 'u' for g in gates)
    n2 = len(gates) - n1
    sector = None
    if name.startswith('Hubbard'):
        sector = np.asarray(hubbard_full()[3])
    G.update(gates=gates, perms=perms, bounds=bounds, nq=nq, chunks=chunks, U=U, half=half,
             gs=info['gs'].astype(complex), phi=info['phi'].astype(complex), sector=sector,
             is2=np.array([g[0] == 'cx' for g in gates]))
    return dict(n1=n1, n2=n2, build_seconds=round(time.time() - t0, 1), S_s=float(info['p']['S_s']),
                M_s=int(info['p']['M_s']), run=info['run'])


def exact_noiseless(steps):
    half, U, gs, phi = G['half'], G['U'], G['gs'], G['phi']
    K0, K1 = U[:half, :half], U[half:, :half]
    rho = np.outer(phi, phi.conj())
    p0 = [float(np.real(gs.conj() @ rho @ gs))]
    sec = []
    for _ in range(steps):
        rho = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
        p0.append(float(np.real(gs.conj() @ rho @ gs)))
        if G['sector'] is not None:
            sec.append(float(np.real(np.trace(rho[np.ix_(G['sector'], G['sector'])]))))
    return p0, sec


def trajectory(args):
    p, steps, seed = args
    rng = np.random.default_rng(seed)
    gates, perms, bounds, nq, chunks = G['gates'], G['perms'], G['bounds'], G['nq'], G['chunks']
    half, gs, is2, sector = G['half'], G['gs'], G['is2'], G['sector']
    ng = len(gates)
    psi = np.zeros((2 * half, 1), dtype=complex)
    psi[:half, 0] = G['phi']
    p0 = np.zeros(steps + 1)
    sec = np.zeros(steps + 1)
    p0[0] = abs(gs.conj() @ psi[:half, 0]) ** 2
    sec[0] = 1.0
    n_err = 0
    for m in range(steps):
        k = rng.binomial(ng, p)
        if k == 0:
            psi = G['U'] @ psi
        else:
            pos = rng.choice(ng, size=k, replace=False)
            errs = {}
            for i in pos:
                if is2[i]:
                    e = rng.integers(1, 16)
                    errs[int(i)] = (int(e) & 3, int(e) >> 2)
                else:
                    errs[int(i)] = (int(rng.integers(1, 4)), 0)
            bad = set(np.searchsorted(bounds, pos, side='right') - 1)
            for c in range(len(chunks)):
                if c in bad:
                    psi = run_gates(psi, gates, perms, nq, bounds[c], bounds[c + 1], errs)
                else:
                    psi = chunks[c] @ psi
            n_err += k
        w1 = float(np.vdot(psi[half:], psi[half:]).real)          # ancilla reads 1
        if rng.random() < w1:
            sysv = psi[half:, 0] / np.sqrt(w1)
        else:
            sysv = psi[:half, 0] / np.sqrt(max(1 - w1, 1e-300))
        p0[m + 1] = abs(gs.conj() @ sysv) ** 2
        sec[m + 1] = float(np.sum(np.abs(sysv[sector]) ** 2)) if sector is not None else 1.0
        psi = np.zeros((2 * half, 1), dtype=complex)
        if rng.random() < p:                                       # faulty reset: ancilla left in |1>
            psi[half:, 0] = sysv
            n_err += 1
        else:
            psi[:half, 0] = sysv
    return p0, sec, n_err


def main():
    name, steps, traj, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    ps = [float(x) for x in sys.argv[5:]]
    n_chunks = {'TFIM-4': 16, 'TFIM-6': 64, 'Hubbard-4': 128}[name]
    meta = build(name, n_chunks)
    print(name, meta, flush=True)
    res = dict(model=name, steps=steps, traj=traj, **meta)
    p0, sec = exact_noiseless(steps)
    res['noiseless'] = dict(p0=p0, sector=sec)
    print(f'  noiseless: final p0 = {p0[-1]:.4f}', flush=True)
    ctx = mp.get_context('fork')
    res['noisy'] = {}
    with ctx.Pool(int(os.environ.get('NPROC', '4'))) as pool:
        for p in ps:
            t0 = time.time()
            outs = pool.map(trajectory, [(p, steps, 1000 * i + 7) for i in range(traj)], chunksize=1)
            P = np.array([o[0] for o in outs])
            S = np.array([o[1] for o in outs])
            nerr = float(np.mean([o[2] for o in outs])) / steps
            res['noisy'][f'{p:g}'] = dict(p0=P.mean(0).tolist(), p0_sem=(P.std(0) / np.sqrt(traj)).tolist(),
                                          sector=S.mean(0).tolist(), errors_per_step=nerr,
                                          seconds=round(time.time() - t0, 1))
            tail = P[:, -max(1, steps // 10):].mean()
            print(f'  p = {p:g}: errors/step = {nerr:.3f}, final p0 = {P[:, -1].mean():.4f}, '
                  f'last-10% mean = {tail:.4f}, sector = {S[:, -1].mean():.4f}  [{time.time()-t0:.0f}s]', flush=True)
            json.dump(res, open(out, 'w'))
    json.dump(res, open(out, 'w'))


if __name__ == '__main__':
    main()
