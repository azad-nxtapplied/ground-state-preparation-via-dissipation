"""The whole algorithm as one Qiskit quantum circuit, run shot by shot.

build_circuit(model) returns the circuit for a real backend, gates only:
  1. state preparation of the initial state (zero overlap with the ground state),
  2. for every step m: e^{-iH tau} (second-order Trotter, 4 slices), W
     (coupling gates and e^{-+iH tau_s}, Trotter 1 slice), mid-circuit
     measurement of the ancilla into c[m], reset of the ancilla,
  3. final measurement of the system qubits.
Run it on hardware with e.g. `transpile(build_circuit('TFIM-4'), backend)`.

Simulation (Aer statevector, 100 shots as in the paper): the same circuit,
plus simulator-only save instructions after each step to read the
ground-state overlap p0 = |<psi_0|psi>|^2, averaged over shots.

Aer needs ~2 kB of memory per gate, so for long runs (TFIM-6: 2.4M gates,
Hubbard-4: 15M) `--sim fused` multiplies each step's gates into one matrix
before simulating (what Aer's gate fusion does internally) and splits the run
into chunks. `--sim gates` simulates gate by gate; both agree exactly.

Usage:  .venv/Scripts/python src/run_circuit.py [model ...] [--shots N] [--sim gates|fused] [--chunk K]
        (Hubbard-4: --sim fused --chunk 40 keeps memory near 1 GB)
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister, transpile
from qiskit.circuit.library import StatePreparation, UnitaryGate
from qiskit_aer import AerSimulator
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(__file__))
from lindblad import paper_parameters                                    # noqa: E402
from models import tfim, hubbard_full, random_orthogonal_state, hubbard_initial_state  # noqa: E402
from qiskit_circuit import tfim_pauli, hubbard_pauli, step_circuit, fused_unitary  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'circuit')
SIM = AerSimulator(method='statevector')
TROTTER_TAU, TROTTER_S = 4, 1
MODELS = ['TFIM-4', 'TFIM-6', 'Hubbard-4']


# ---------------------------------------------------------------- models
def setup(name):
    """(H, A) as Pauli operators, H matrix, H on the physical sector (for the
    filter parameters), initial state, ground state, run parameters."""
    if name.startswith('TFIM'):
        L = int(name[-1])
        H, _ = tfim(L)
        psi0, gs = random_orthogonal_state(H, 1)
        run = dict(tau=1.0, r=1, T=80) if L == 4 else dict(tau=1.0, r=2, T=200)
        return tfim_pauli(L), H, H, psi0, gs, run
    Hf, Af, H0f, keep = hubbard_full()                 # qubits hold the full Fock space
    Hs, H0s = Hf[np.ix_(keep, keep)], H0f[np.ix_(keep, keep)]
    psi_s, gs_s = hubbard_initial_state(Hs, H0s)
    psi0, gs = np.zeros(len(Hf)), np.zeros(len(Hf))
    psi0[keep], gs[keep] = psi_s, gs_s
    return hubbard_pauli(), Hf, Hs, psi0, gs, dict(tau=0.5, r=2, T=100)


# ---------------------------------------------------------------- circuit
def pieces(name):
    """State-preparation circuit and one step (gates, measure, reset)."""
    (Hq, Aq), H, H_sector, psi0, gs, run = setup(name)
    p = paper_parameters(H_sector)                     # exact ||H|| and gap, as in the paper
    n = Hq.num_qubits
    phi = expm(1j * p['S_s'] * H) @ psi0               # e^{+iHS_s} psi0, as in the paper
    prep = QuantumCircuit(QuantumRegister(n + 1, 'q'))
    prep.append(StatePreparation(phi), list(range(n)))
    st = step_circuit(Hq, Aq, p, run['tau'], run['r'], TROTTER_TAU, TROTTER_S)
    st.data.pop()                                      # drop its reset; add measure + reset
    step = QuantumCircuit(QuantumRegister(n + 1, 'q'), ClassicalRegister(1, 'c'))
    step.compose(st, inplace=True)
    step.measure(n, 0)
    step.reset(n)
    return prep, step, dict(n=n, p=p, phi=phi, gs=gs, run=run, H=H, gates=st)


def build_circuit(name, n_steps=None):
    """The full algorithm as one gate-level circuit for a real backend."""
    prep, step, info = pieces(name)
    n, run = info['n'], info['run']
    n_steps = n_steps or int(round(run['T'] / run['tau']))
    anc_bits, out = ClassicalRegister(n_steps, 'anc'), ClassicalRegister(n, 'out')
    qc = QuantumCircuit(QuantumRegister(n + 1, 'q'), anc_bits, out)
    qc.compose(prep, inplace=True)
    for m in range(n_steps):
        qc.compose(step, clbits=[anc_bits[m]], inplace=True)
    qc.measure(list(range(n)), out)
    return qc


# ---------------------------------------------------------------- simulation
def simulate(name, shots, sim_mode, chunk, n_steps=None, seed=1):
    prep, step_gates, info = pieces(name)
    n, run, gs, phi = info['n'], info['run'], info['gs'], info['phi']
    N = 2 ** n
    n_steps = n_steps or int(round(run['T'] / run['tau']))
    prep = transpile(prep, SIM, optimization_level=1)
    step = transpile(step_gates, SIM, optimization_level=1)
    if sim_mode == 'fused':                            # same gates, multiplied into one matrix
        U = fused_unitary(info['gates'])
        step = QuantumCircuit(QuantumRegister(n + 1, 'q'), ClassicalRegister(1, 'c'))
        step.append(UnitaryGate(U, check_input=False), list(range(n + 1)))
        step.measure(n, 0)
        step.reset(n)
    gs_full = np.concatenate([gs, np.zeros(N)])        # ancilla is |0> after reset
    p0 = np.zeros(n_steps + 1)
    jumps = np.zeros(n_steps)
    p0[0] = abs(gs @ phi) ** 2
    states = None
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for start in range(0, n_steps, chunk):
        k = min(chunk, n_steps - start)
        inits, shot_list = ([prep], [shots]) if states is None else (states, [1] * shots)
        new_states, bits = [], []
        for init, ns in zip(inits, shot_list):        # build, run and release one circuit at a time
            qc = QuantumCircuit(QuantumRegister(n + 1, 'q'), ClassicalRegister(k, 'c'))
            if isinstance(init, QuantumCircuit):
                qc.compose(init, inplace=True)
            else:                                      # carry a shot's state into the next chunk
                qc.set_statevector(init)
            for j in range(k):
                qc.compose(step, clbits=[j], inplace=True)
                qc.save_statevector(label=f's{j}', pershot=True)     # simulator-only readout
            res = SIM.run(qc, shots=ns, seed_simulator=int(rng.integers(2**31)), memory=True).result()
            del qc
            data = res.data(0)
            for j in range(k):
                sv = np.asarray([np.asarray(v) for v in data[f's{j}']])
                p0[start + j + 1] += np.sum(np.abs(sv @ gs_full.conj()) ** 2)
            new_states += [np.asarray(v) for v in data[f's{k-1}']]
            bits += res.get_memory(0)
            del res, data
            gc.collect()
        states = new_states
        for b in bits:                                 # bit string c[k-1] ... c[0]
            jumps[start:start + k] += np.array([int(c) for c in b[::-1]])
        print(f'  {name}: steps {start+k}/{n_steps}, p0 = {p0[start+k]/shots:.3f}  [{time.time()-t0:.0f}s]', flush=True)
    p0[1:] /= shots
    jumps /= shots
    tH = np.arange(n_steps + 1) * (run['tau'] + 2 * run['r'] * info['p']['S_s'])
    t = np.arange(n_steps + 1) * run['tau']
    return dict(t=t, tH=tH, p0=p0, jump_rate=jumps, run=run, seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', default=MODELS)
    ap.add_argument('--shots', type=int, default=100)
    ap.add_argument('--sim', choices=['gates', 'fused'], default='gates')
    ap.add_argument('--chunk', type=int, default=1000)
    ap.add_argument('--steps', type=int, default=None, help='stop after this many steps (checks)')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'summary.json')
    summary = json.load(open(path)) if os.path.exists(path) else {}
    for name in a.models:
        res = simulate(name, a.shots, a.sim, a.chunk, a.steps)
        tag = name.lower() + a.tag
        np.savetxt(os.path.join(OUT, f'{tag}.csv'),
                   np.column_stack([res['t'], res['tH'], res['p0'], np.r_[np.nan, res['jump_rate']]]),
                   delimiter=',', header='lindblad_time,hamiltonian_sim_time,p0_shots,ancilla_one_rate',
                   comments='', fmt='%.10g')
        summary[name + a.tag] = dict(sim=a.sim, shots=a.shots, trotter_tau=TROTTER_TAU, trotter_s=TROTTER_S,
                                     final_overlap=float(res['p0'][-1]), steps=len(res['p0']) - 1, seconds=res['seconds'], **res['run'])
        print(f"{name}{a.tag}: final p0 = {res['p0'][-1]:.3f} ({a.shots} shots, sim {a.sim}), {res['seconds']}s")
        with open(path, 'w') as fh:
            json.dump(summary, fh, indent=2)


if __name__ == '__main__':
    main()
