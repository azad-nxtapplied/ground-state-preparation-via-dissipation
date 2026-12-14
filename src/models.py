"""Hamiltonians, coupling operators and initial states of the paper's Section V.

Conventions follow the paper's reference notebooks (QuSpin, Pauli matrices):
  TFIM:    H = -sum_{i} Z_i Z_{i+1} - g sum_i X_i  (open chain),  A = Z_1
  Hubbard: H = J sum_{i,s} (c+_{i,s} c_{i+1,s} + h.c.) + U sum_i n_{i,up} n_{i,dn}
           (open chain, half filling N_up = N_dn = L/2),
           A = sum_s (c+_{1,s} c_{2,s} + c+_{2,s} c_{1,s})
The hopping sign is a gauge choice on an open chain and does not change
the spectrum.
"""
from functools import reduce
from itertools import combinations
import numpy as np

X = np.array([[0, 1], [1, 0]], dtype=float)
Z = np.diag([1.0, -1.0])
I2 = np.eye(2)


def _site_op(P, k, L):
    return reduce(np.kron, [P if i == k else I2 for i in range(L)])


def tfim(L, g=1.2):
    H = -sum(_site_op(Z, i, L) @ _site_op(Z, i + 1, L) for i in range(L - 1))
    H = H - g * sum(_site_op(X, i, L) for i in range(L))
    A = _site_op(Z, 0, L)
    return H, A


def random_orthogonal_state(H, seed=1):
    """Paper's TFIM initial state: Gaussian random vector (seed 1) with the
    ground-state component removed (zero initial overlap)."""
    E, V = np.linalg.eigh(H)
    gs = V[:, 0]
    rng = np.random.RandomState(seed)
    v = rng.randn(H.shape[0])
    v = v - gs * (gs @ v)
    return v / np.linalg.norm(v), gs


# ---------------------------------------------------------------- Hubbard
def _fermion_ops(n_modes):
    """Jordan-Wigner annihilation operators on 2**n_modes Fock space."""
    a = np.array([[0, 1], [0, 0]], dtype=float)   # |1> -> |0>
    ops = []
    for k in range(n_modes):
        ops.append(reduce(np.kron, [Z] * k + [a] + [I2] * (n_modes - k - 1)))
    return ops


def hubbard(L=4, J=1.0, U=4.0):
    """Half-filled spinful Hubbard chain restricted to N_up = N_dn = L/2.
    Modes are ordered (1 up, ..., L up, 1 dn, ..., L dn)."""
    H, A, H0, keep = hubbard_full(L, J, U)
    P = lambda M: M[np.ix_(keep, keep)]
    return P(H), P(A), P(H0)


def hubbard_full(L=4, J=1.0, U=4.0):
    """Same as hubbard() on the full 2**(2L) Fock space (one qubit per mode),
    plus the indices `keep` of the half-filled sector."""
    n = 2 * L
    c = _fermion_ops(n)
    cd = [op.T for op in c]
    num = [cd[k] @ c[k] for k in range(n)]
    up = lambda i: i
    dn = lambda i: L + i
    H = np.zeros((2**n, 2**n))
    for s in (up, dn):
        for i in range(L - 1):
            H += J * (cd[s(i)] @ c[s(i + 1)] + cd[s(i + 1)] @ c[s(i)])
    H0 = H.copy()                                   # U = 0 part
    for i in range(L):
        H += U * num[up(i)] @ num[dn(i)]
    A = sum(cd[s(0)] @ c[s(1)] + cd[s(1)] @ c[s(0)] for s in (up, dn))
    # basis states of the half-filled sector
    occ = np.array([[(k >> (n - 1 - m)) & 1 for m in range(n)] for k in range(2**n)])
    keep = np.where((occ[:, :L].sum(1) == L // 2) & (occ[:, L:].sum(1) == L // 2))[0]
    return H, A, H0, keep


def hubbard_initial_state(H, H0):
    """Paper's Hubbard initial state: ground state of the U = 0 Hamiltonian
    with the ground-state component of H removed."""
    E, V = np.linalg.eigh(H)
    gs = V[:, 0]
    e0, v0 = np.linalg.eigh(H0)
    v = v0[:, 0] - gs * (gs @ v0[:, 0])
    return v / np.linalg.norm(v), gs
