"""Discrete-time single-ancilla Lindblad dynamics for ground-state preparation.

Implements the algorithm of Ding, Chen, Lin, "Single-ancilla ground state
preparation via Lindbladians", PRR 6, 033147 (2024), Appendix C:

    rho_{m+1} = exp(L_H tau) W(tau, r)[rho_m]

where W(tau, r) applies the Trotterized dilated jump operator
(W(sqrt(tau)/r))^r to |0><0| (x) rho and traces out the ancilla.

Instead of sampling measurement outcomes trajectory by trajectory, the
channel is applied to the density matrix exactly, through its two Kraus
operators K_0 = <0|U|0> and K_1 = <1|U|0>. This equals the average over
infinitely many trajectories.
"""
import numpy as np
from scipy.linalg import expm
from scipy.special import erf


# ---------------------------------------------------------------- filter
def filter_freq(w, a, da, b, db):
    """Paper Eq. (21): f_hat(w) = (erf((w+a)/da) - erf((w+b)/db)) / 2."""
    return 0.5 * (erf((w + a) / da) - erf((w + b) / db))


def filter_time(s, a, da, b, db):
    """Paper Eq. (22): inverse Fourier transform of filter_freq,
    f(s) = (1/2pi) int f_hat(w) exp(-i w s) dw."""
    s = np.asarray(s, dtype=float)
    out = np.empty(s.shape, dtype=complex)
    small = np.abs(s) < 1e-12
    out[small] = (a - b) / (2 * np.pi)
    t = s[~small]
    out[~small] = (np.exp(-da**2 * t**2 / 4) * np.exp(1j * a * t)
                   - np.exp(-db**2 * t**2 / 4) * np.exp(1j * b * t)) / (2j * np.pi * t)
    return out


# ---------------------------------------------------------------- parameters
def paper_parameters(H):
    """Parameter choice of the paper's Section V (and its code):
    a = 2.5||H||, da = 0.5||H||, b = db = gap, S_s = 5/db,
    M_s = int(S_s / (2 pi / (4 a))), i.e. tau_s ~ pi / (2a)."""
    E = np.linalg.eigvalsh(H)
    normH = np.max(np.abs(E))
    gap = E[1] - E[0]
    a, da = 2.5 * normH, 0.5 * normH
    b = db = gap
    S_s = 5.0 / db
    M_s = int(S_s / (2 * np.pi / (4 * a)))
    return dict(a=a, da=da, b=b, db=db, S_s=S_s, M_s=M_s, normH=normH, gap=gap)


# ---------------------------------------------------------------- circuit
def _coupling_gate_factors(A, c):
    """exp(-i c sigma (x) A) = I (x) cos(cA) - i sigma (x) sin(cA),
    valid for any Hermitian A and any sigma with sigma^2 = I."""
    E, V = np.linalg.eigh(A)
    cosA = (V * np.cos(c * E)) @ V.conj().T
    sinA = (V * np.sin(c * E)) @ V.conj().T
    return cosA, sinA


def dissipative_isometry(H, A, p, tau, r):
    """Return (K0, K1): the ancilla-|0> column of (W(sqrt(tau)/r))^r.

    W is the second-order Trotter product of the paper (Proposition 5 and
    Fig. 2): couplings exp(-i (tau_s/2) (sqrt(tau)/r) |F_l| sigma_l (x) A)
    on the grid s_l = -S_s + l tau_s, l = 0..2M_s, swept forward with
    exp(-i H tau_s) between them and then backward with exp(+i H tau_s).
    End points carry trapezoid weight 1/2. sigma_l has phase arg F_l:
    sigma_l = [[0, e^{-i th}], [e^{i th}, 0]], so the lower-left block of the
    generator is K = sum_l w_l f(s_l) A(s_l).
    """
    N = H.shape[0]
    S_s, M_s = p['S_s'], p['M_s']
    tau_s = S_s / M_s
    grid = -S_s + np.arange(2 * M_s + 1) * tau_s
    F = filter_time(grid, p['a'], p['da'], p['b'], p['db'])
    F[0] /= 2
    F[-1] /= 2
    eHt = expm(-1j * tau_s * H)
    scal = np.sqrt(tau) / r

    gates = []
    for Fl in F:
        c = 0.5 * tau_s * np.abs(Fl) * scal
        th = np.angle(Fl)
        cosA, sinA = _coupling_gate_factors(A, c)
        # exp(-i c sigma (x) A) acting on (top=ancilla 0, bottom=ancilla 1)
        gates.append((cosA, -1j * np.exp(-1j * th) * sinA, -1j * np.exp(1j * th) * sinA))

    def apply_gate(g, top, bot):
        cosA, up, low = g          # [[cos, e^{-ith}(-i sin)], [e^{ith}(-i sin), cos]]
        return cosA @ top + up @ bot, low @ top + cosA @ bot

    top = np.eye(N, dtype=complex)
    bot = np.zeros((N, N), dtype=complex)
    for _ in range(r):
        for g in gates:                     # forward sweep
            top, bot = apply_gate(g, top, bot)
            top, bot = eHt @ top, eHt @ bot
        for g in gates[::-1]:               # backward sweep
            top, bot = eHt.conj().T @ top, eHt.conj().T @ bot
            top, bot = apply_gate(g, top, bot)
    return top, bot


# ---------------------------------------------------------------- dynamics
def run_discrete(H, A, psi0, psi_gs, tau, r, T, p=None):
    """Discrete-time Lindblad dynamics (paper Eq. C4), exact density matrix.

    Returns dict with Lindblad time t, total Hamiltonian simulation time,
    ground-state overlap <psi_gs|rho|psi_gs> and energy Tr(rho H).
    Per step the Hamiltonian simulation time grows by tau + 2 r S_s
    (the e^{-iH tau} step plus the e^{+-iH tau_s} steps inside W), as in the
    paper's code.
    """
    if p is None:
        p = paper_parameters(H)
    K0, K1 = dissipative_isometry(H, A, p, tau, r)
    UH = expm(-1j * tau * H)
    return run_channel(UH, K0, K1, H, psi0, psi_gs, tau, r, T, p)


def run_channel(UH, K0, K1, H, psi0, psi_gs, tau, r, T, p):
    """Iterate rho -> K0 (UH rho UH^+) K0^+ + K1 (...) K1^+ for given
    Hamiltonian-step unitary UH and Kraus operators K0, K1 (exact, or built
    from a Trotterized circuit)."""
    # the paper starts from exp(+i H S_s) psi0 (the outer phase of Prop. 5)
    phi = expm(1j * p['S_s'] * H) @ psi0
    rho = np.outer(phi, phi.conj())
    n = int(round(T / tau))
    t = np.arange(n + 1) * tau
    tH = np.zeros(n + 1)
    p0 = np.zeros(n + 1)
    E = np.zeros(n + 1)
    p0[0] = np.real(psi_gs.conj() @ rho @ psi_gs)
    E[0] = np.real(np.trace(rho @ H))
    for m in range(n):
        rho = UH @ rho @ UH.conj().T
        rho = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
        tH[m + 1] = tH[m] + tau + 2 * r * p['S_s']
        p0[m + 1] = np.real(psi_gs.conj() @ rho @ psi_gs)
        E[m + 1] = np.real(np.trace(rho @ H))
    return dict(t=t, tH=tH, p0=p0, E=E, trace_err=abs(np.trace(rho) - 1),
                kraus_err=np.linalg.norm(K0.conj().T @ K0 + K1.conj().T @ K1 - np.eye(H.shape[0])))
