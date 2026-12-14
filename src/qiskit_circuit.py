"""Qiskit circuit for one step of the single-ancilla algorithm.

One step (notes Eq. 28):  e^{-iH tau} on the system, then W(sqrt(tau)/r)^r on
ancilla + system, then reset of the ancilla.

Hamiltonian simulation: every e^{-iHt} block is a PauliEvolutionGate,
synthesized either exactly (a dense unitary, `trotter=None`) or with
second-order Suzuki-Trotter, `SuzukiTrotter(order=2, reps=n)`.
The coupling gates  A~_l = exp(-i c_l sigma_l (x) A)  are exact: sigma_l =
Rz(th) X Rz(th)^+, and X (x) A is a sum of commuting Pauli strings.

Qubit layout: site/mode k of the NumPy models is qubit (n-1-k) and the ancilla
is qubit n, so Qiskit's little-endian matrices equal the NumPy (ancilla (x)
system) Kronecker matrices.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate, UnitaryGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.synthesis import SuzukiTrotter
from qiskit_aer import AerSimulator
from scipy.linalg import expm

from lindblad import filter_time


# ---------------------------------------------------------------- Pauli models
def tfim_pauli(L, g=1.2):
    q = lambda i: L - 1 - i
    terms = [('ZZ', [q(i), q(i + 1)], -1.0) for i in range(L - 1)]
    terms += [('X', [q(i)], -g) for i in range(L)]
    H = SparsePauliOp.from_sparse_list(terms, num_qubits=L)
    A = SparsePauliOp.from_sparse_list([('Z', [q(0)], 1.0)], num_qubits=L)
    return H, A


def hubbard_pauli(L=4, J=1.0, U=4.0):
    """Jordan-Wigner Hubbard chain; modes (1up..Lup, 1dn..Ldn) -> qubits n-1-k.
    Hopping between neighbouring modes k, k+1 of one spin chain:
    c+_k c_k+1 + h.c. = (X X + Y Y)/2 (no Z string). XX and YY of the same
    bond are kept next to each other so the Trotter factors conserve N."""
    n = 2 * L
    q = lambda k: n - 1 - k
    terms = []
    for s in (0, L):
        for i in range(L - 1):
            a, b = q(s + i), q(s + i + 1)
            terms += [('XX', [a, b], J / 2), ('YY', [a, b], J / 2)]
    for i in range(L):                       # U n_up n_dn, n = (1 - Z)/2
        a, b = q(i), q(L + i)
        terms += [('ZZ', [a, b], U / 4), ('Z', [a], -U / 4), ('Z', [b], -U / 4), ('', [], U / 4)]
    H = SparsePauliOp.from_sparse_list(terms, num_qubits=n)
    A = SparsePauliOp.from_sparse_list(
        [(P, [q(s), q(s + 1)], 0.5) for s in (0, L) for P in ('XX', 'YY')], num_qubits=n)
    return H, A


# ---------------------------------------------------------------- circuits
def evolution(H, t, trotter):
    """Gate for e^{-iHt}: exact dense unitary if trotter is None, else
    second-order Suzuki-Trotter with `trotter` slices."""
    if trotter is None:
        return UnitaryGate(expm(-1j * t * H.to_matrix()), check_input=False)
    return PauliEvolutionGate(H, time=t, synthesis=SuzukiTrotter(order=2, reps=trotter))


def w_circuit(H, A, p, tau, r, trotter_s):
    """(W(sqrt(tau)/r))^r of notes Eq. (26) on n system qubits + ancilla (qubit n)."""
    n = H.num_qubits
    S_s, M_s = p['S_s'], p['M_s']
    tau_s = S_s / M_s
    grid = -S_s + np.arange(2 * M_s + 1) * tau_s
    F = filter_time(grid, p['a'], p['da'], p['b'], p['db'])
    F[0] /= 2
    F[-1] /= 2
    XA = SparsePauliOp('X').tensor(A)                 # X on the ancilla, A on the system
    fwd = evolution(H, tau_s, trotter_s)
    bwd = evolution(H, -tau_s, trotter_s)
    sys_q, anc = list(range(n)), n

    def coupling(qc, Fl):
        c = 0.5 * tau_s * abs(Fl) * np.sqrt(tau) / r
        th = float(np.angle(Fl))
        qc.rz(-th, anc)
        qc.append(PauliEvolutionGate(XA, time=c), sys_q + [anc])   # terms commute: exact
        qc.rz(th, anc)

    qc = QuantumCircuit(n + 1)
    for _ in range(r):
        for Fl in F:                     # forward sweep
            coupling(qc, Fl)
            qc.append(fwd, sys_q)
        for Fl in F[::-1]:               # backward sweep
            qc.append(bwd, sys_q)
            coupling(qc, Fl)
    return qc


def step_circuit(H, A, p, tau, r, trotter_tau, trotter_s):
    """Full step: e^{-iH tau}, W, reset ancilla."""
    n = H.num_qubits
    qc = QuantumCircuit(n + 1)
    qc.append(evolution(H, tau, trotter_tau), list(range(n)))
    qc.compose(w_circuit(H, A, p, tau, r, trotter_s), inplace=True)
    qc.reset(n)
    return qc


# ---------------------------------------------------------------- unitaries
_SIM = AerSimulator(method='unitary')


def circuit_unitary(qc):
    tq = transpile(qc, _SIM, optimization_level=0)
    tq.save_unitary()
    return np.asarray(_SIM.run(tq).result().get_unitary())


def step_kraus(H, A, p, tau, r, trotter_tau, trotter_s):
    """Unitary of the Hamiltonian step and Kraus operators K0 = <0|W|0>,
    K1 = <1|W|0> of the (Trotterized) circuit."""
    n = H.num_qubits
    N = 2 ** n
    qh = QuantumCircuit(n)
    qh.append(evolution(H, tau, trotter_tau), list(range(n)))
    UH = circuit_unitary(qh)
    W = circuit_unitary(w_circuit(H, A, p, tau, r, trotter_s))
    return UH, W[:N, :N], W[N:, :N]


def gate_counts(H, A, p, tau, r, trotter_tau, trotter_s):
    """CNOT and total gate count of one step in the basis {rz, sx, x, cx}."""
    qc = step_circuit(H, A, p, tau, r, trotter_tau, trotter_s)
    tq = transpile(qc, basis_gates=['rz', 'sx', 'x', 'cx', 'reset'], optimization_level=1)
    ops = tq.count_ops()
    return int(ops.get('cx', 0)), int(sum(ops.values()))
