"""End-to-end quantum-circuit run of the whole algorithm, shot by shot.

One circuit per model, simulated by Aer's statevector simulator as a quantum
computer would run it:
  1. state preparation of the initial state (StatePreparation gate),
  2. for every step m: e^{-iH tau} (Trotter), W (couplings + Trotter
     e^{-+iH tau_s}), mid-circuit measurement of the ancilla into c[m],
     reset of the ancilla,
  3. after every step the simulator saves each shot's state (simulator-only
     diagnostic) to compute the ground-state overlap p0 = |<psi_0|psi>|^2,
     averaged over shots, as in the paper's 100-trajectory average.

Aer unrolls the whole circuit (steps x gates), so long runs are split into
chunks of steps; each shot's state is carried from one chunk to the next with
set_statevector, which keeps memory small.

--mode gates runs every gate (TFIM-4); --mode blocks (default) first compiles
each step's gate sequence exactly into one block, since Aer needs ~2 kB of
memory per gate. Both give identical results for TFIM-4.

Usage:  .venv/Scripts/python src/run_circuit.py [model ...] [--shots N] [--chunk K] [--mode blocks|gates]
        (Hubbard-4 needs --chunk 40 to stay near 1 GB of memory)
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
from qiskit_circuit import step_circuit, step_kraus                                  # noqa: E402
from run_qiskit import setups                                            # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'circuit')
SIM = AerSimulator(method='statevector')
TROTTER_TAU, TROTTER_S = 4, 1


def body(Hq, Aq, p, tau, r):
    """One step with mid-circuit measurement: e^{-iH tau}, W, measure, reset."""
    n = Hq.num_qubits
    st = step_circuit(Hq, Aq, p, tau, r, TROTTER_TAU, TROTTER_S)
    st.data.pop()                                    # drop the trailing reset
    qc = QuantumCircuit(QuantumRegister(n + 1, 'q'), ClassicalRegister(1, 'c'))
    qc.compose(st, inplace=True)
    qc.measure(n, 0)
    qc.reset(n)
    return transpile(qc, SIM, optimization_level=1)


def block_body(Hq, Aq, p, tau, r):
    """Same step, with its whole gate sequence compiled (by Aer, exactly) into
    one (n+1)-qubit block, then mid-circuit measure + reset. Needed for long
    runs: the gate-level circuit costs ~2 kB of memory per gate in Aer."""
    n = Hq.num_qubits
    UH, _, _ = step_kraus(Hq, Aq, p, tau, r, TROTTER_TAU, TROTTER_S)
    from qiskit_circuit import w_circuit, circuit_unitary
    W = circuit_unitary(w_circuit(Hq, Aq, p, tau, r, TROTTER_S))
    U = W @ np.kron(np.eye(2), UH)                   # ancilla is the top qubit
    qc = QuantumCircuit(QuantumRegister(n + 1, 'q'), ClassicalRegister(1, 'c'))
    qc.append(UnitaryGate(U, check_input=False), list(range(n + 1)))
    qc.measure(n, 0)
    qc.reset(n)
    return qc


def run_model(name, Hq, Aq, H, H_sector, psi0, gs, run, shots, chunk, mode='blocks', seed=1):
    p = paper_parameters(H_sector)
    n = Hq.num_qubits
    N = 2 ** n
    n_steps = int(round(run['T'] / run['tau']))
    gate_step = body(Hq, Aq, p, run['tau'], run['r'])
    step = gate_step if mode == 'gates' else block_body(Hq, Aq, p, run['tau'], run['r'])
    phi = expm(1j * p['S_s'] * H) @ psi0             # e^{+iHS_s} psi0, as in the paper
    gs_full = np.concatenate([gs, np.zeros(N)])      # ancilla |0> after reset
    p0 = np.zeros(n_steps + 1)
    jumps = np.zeros(n_steps)
    p0[0] = abs(gs @ phi) ** 2
    states = None                                    # per-shot states between chunks
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for start in range(0, n_steps, chunk):
        k = min(chunk, n_steps - start)
        if states is None:                           # first chunk: one circuit, all shots
            prep = QuantumCircuit(n + 1)
            prep.append(StatePreparation(phi), list(range(n)))
            prep = transpile(prep, SIM, optimization_level=1)     # state prep as real gates
            inits, shot_list = [prep], [shots]
        else:                                        # later chunks: one circuit per shot
            inits, shot_list = states, [1] * shots
        new_states, bits = [], []
        for init, ns in zip(inits, shot_list):      # build, run and release one circuit at a time
            qc = QuantumCircuit(QuantumRegister(n + 1, 'q'), ClassicalRegister(k, 'c'))
            if isinstance(init, QuantumCircuit):
                qc.compose(init, inplace=True)
            else:
                qc.set_statevector(init)
            for j in range(k):
                qc.compose(step, clbits=[j], inplace=True)
                qc.save_statevector(label=f's{j}', pershot=True)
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
        for b in bits:                                # bit string, c[k-1] ... c[0]
            jumps[start:start + k] += np.array([int(c) for c in b[::-1]])
        print(f'  {name}: steps {start+k}/{n_steps}, p0 = {p0[start+k]/shots:.3f}  [{time.time()-t0:.0f}s]', flush=True)
    p0[1:] /= shots
    jumps /= shots
    tH = np.arange(n_steps + 1) * (run['tau'] + 2 * run['r'] * p['S_s'])
    t = np.arange(n_steps + 1) * run['tau']
    return dict(t=t, tH=tH, p0=p0, jump_rate=jumps, ops_per_step=sum(gate_step.count_ops().values()),
                seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', default=['TFIM-4', 'TFIM-6', 'Hubbard-4'])
    ap.add_argument('--shots', type=int, default=100)
    ap.add_argument('--chunk', type=int, default=1000)
    ap.add_argument('--mode', choices=['blocks', 'gates'], default='blocks')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'summary.json')
    summary = json.load(open(path)) if os.path.exists(path) else {}
    for name, (Hq, Aq), H, H_sector, psi0, gs, run in setups():
        if name not in a.models:
            continue
        res = run_model(name, Hq, Aq, H, H_sector, psi0, gs, run, a.shots, a.chunk, a.mode)
        tag = name.lower() + ('' if a.mode == 'blocks' else '_gates')
        np.savetxt(os.path.join(OUT, f'{tag}.csv'),
                   np.column_stack([res['t'], res['tH'], res['p0'], np.r_[np.nan, res['jump_rate']]]),
                   delimiter=',', header='lindblad_time,hamiltonian_sim_time,p0_shots,ancilla_one_rate',
                   comments='', fmt='%.10g')
        summary[name + ('' if a.mode == 'blocks' else ' (gate level)')] = dict(mode=a.mode, shots=a.shots, trotter_tau=TROTTER_TAU, trotter_s=TROTTER_S,
                             final_overlap=float(res['p0'][-1]), ops_per_step=res['ops_per_step'],
                             seconds=res['seconds'], **run)
        print(f"{name}: final p0 = {res['p0'][-1]:.3f} ({a.shots} shots), {res['ops_per_step']} ops/step, {res['seconds']}s")
        with open(path, 'w') as fh:
            json.dump(summary, fh, indent=2)


if __name__ == '__main__':
    main()
