# Ground-State Preparation via Dissipation with a Single Ancilla

Study notes and a from-scratch reproduction of the numerics in

> Z. Ding, C.-F. Chen, L. Lin, *Single-ancilla ground state preparation via Lindbladians*,
> Phys. Rev. Research **6**, 033147 (2024), [arXiv:2308.15676](https://arxiv.org/abs/2308.15676).
> Reference code: [lin-lin/oneancillaground](https://github.com/lin-lin/oneancillaground).

Only the **discrete-time** algorithm (paper Appendix C) is reproduced here, for the three models of
Section V. The plots show the overlap with the ground state, $`p_0 = \langle\psi_0|\rho|\psi_0\rangle`$,
against Lindblad simulation time and against total Hamiltonian simulation time.

## Contents

| path | what |
|---|---|
| `src/lindblad.py` | filter (paper Eqs. 21–22), parameters, the circuit $`W(\sqrt\tau/r)^r`$, discrete-time dynamics |
| `src/models.py` | TFIM and half-filled Hubbard Hamiltonians, coupling operators, initial states |
| `src/run_all.py` | runs all three models, writes `results/` |
| `src/svgplot.py` | dependency-free SVG plotting |
| `results/` | `*.csv` time series, `*_overlap.svg` plots, `summary.json` |
| `docs/notes.html` | the study notes as a standalone web page (open in a browser) |
| `docs/notes.md`, `docs/figures/` | the same notes in markdown (reproduced below) |
| `tools/notes_to_markdown.py` | converts `docs/notes.html` to `docs/notes.md` |

## Run

Needs only `numpy` and `scipy`. All three models run in about a second.

```bash
python src/run_all.py
```

## Method

One step of the discrete-time dynamics (paper Eq. C4):

```math
\rho_{m+1} = e^{-iH\tau}\Big(K_0\,\rho_m K_0^\dagger + K_1\,\rho_m K_1^\dagger\Big)e^{iH\tau}\ \text{(order as in the paper's code: }e^{-iH\tau}\text{ first, then the dissipative step)},
```

where $`K_0 = \langle 0|U|0\rangle`$ and $`K_1 = \langle 1|U|0\rangle`$ are the blocks of
$`U = \big(W(\sqrt\tau/r)\big)^r`$ acting on ancilla $`\otimes`$ system. $`W`$ is the second-order
Trotter product of the paper (Proposition 5): coupling gates
$`e^{-i\frac{\tau_s}{2}\frac{\sqrt\tau}{r}|f(s_l)|\,\sigma_l\otimes A}`$ on the grid
$`s_l = -S_s + l\tau_s`$, separated by $`e^{\mp iH\tau_s}`$, swept forward and then backward, with
trapezoid end-point weights.

Parameters follow the paper's Section V and its code:

```math
a = 2.5\|H\|,\quad \delta_a = 0.5\|H\|,\quad b = \delta_b = \Delta,\quad S_s = 5/\delta_b,\quad M_s = \Big\lfloor \frac{S_s}{2\pi/(4a)}\Big\rfloor .
```

As in the paper's code, $`\|H\|`$ and $`\Delta`$ are taken from exact diagonalization. Each step adds
$`\tau + 2rS_s`$ to the total Hamiltonian simulation time.

**Difference from the paper's code.** The paper samples the ancilla measurement and averages 100
trajectories. Here the channel is applied to the density matrix exactly, which is the average over
infinitely many trajectories, so the curves are smooth.

| model | $`H`$ | $`A`$ | $`\tau`$ | $`r`$ | $`T`$ | initial state |
|---|---|---|---|---|---|---|
| TFIM-4 | $`-\sum Z_iZ_{i+1} - 1.2\sum X_i`$, 4 sites | $`Z_1`$ | 1 | 1 | 80 | random, ground-state component removed |
| TFIM-6 | same, 6 sites | $`Z_1`$ | 1 | 2 | 200 | random, ground-state component removed |
| Hubbard-4 | $`J=1,\ U=4`$, 4 sites, half filling | $`\sum_\sigma (c^\dagger_{1\sigma}c_{2\sigma} + \text{h.c.})`$ | 0.5 | 2 | 100 | $`U=0`$ ground state, ground-state component removed |

## Results

| model | dim | $`E_0`$ | gap $`\Delta`$ | $`\|H\|`$ | $`S_s`$ | $`M_s`$ | final $`p_0`$ | total H-time |
|---|---|---|---|---|---|---|---|---|
| TFIM-4 | 16 | -5.4315 | 1.0280 | 5.4315 | 4.864 | 42 | 0.9953 | 858 |
| TFIM-6 | 64 | -8.2693 | 0.8055 | 8.2693 | 6.207 | 81 | 0.9942 | 5166 |
| Hubbard-4 | 36 | -1.9531 | 0.5402 | 9.9531 | 9.255 | 146 | 0.9974 | 7504 |

![TFIM-4](results/tfim-4_overlap.svg)

![TFIM-6](results/tfim-6_overlap.svg)

![Hubbard-4](results/hubbard-4_overlap.svg)

**Checks.**
- The gaps match the values printed in the paper's notebooks: 1.0279826 (TFIM-4), 0.8054850 (TFIM-6), 0.5402466 (Hubbard-4).
- The closed form $`f(s)`$ matches a numerical inverse Fourier transform of $`\hat f(\omega)`$ to $`10^{-16}`$.
- $`K_0^\dagger K_0 + K_1^\dagger K_1 = \mathbb 1`$ to $`10^{-12}`$.
- The overlap curves agree with the discrete-time curves in the paper's Figs. 4–6, up to the 100-trajectory noise in those figures. For example, TFIM-4 gives $`p_0 = 0.59, 0.80, 0.90`$ at $`t = 10, 20, 30`$.

---

## Study notes

The notes below derive the algorithm step by step. They are also available as a standalone page in
[`docs/notes.html`](docs/notes.html). Equation numbers refer to these notes, not to the paper.

### 1. The Lindblad master equation

For one jump operator $`K`$, the state evolves as

```math
\frac{d\rho}{dt} \;=\; \underbrace{-i[H,\rho]}_{\mathcal{L}_H[\rho]} \;+\; \underbrace{K\rho K^\dagger - \tfrac12\{K^\dagger K,\rho\}}_{\mathcal{L}_K[\rho]} . \tag{1}
```

Both $`\mathcal{L}_H`$ and $`\mathcal{L}_K`$ are *superoperators*: linear maps that take an operator $`\rho`$ to another operator. So (1) is simply

```math
\dot\rho = (\mathcal{L}_H + \mathcal{L}_K)[\rho]. \tag{2}
```

### 2. Formal solution and short-time expansion

Solving (2):

```math
\rho(t) = e^{(\mathcal{L}_H+\mathcal{L}_K)t}[\rho]. \tag{3}
```

Expanding the exponential in (3),

```math
\rho(t) = \Big[\,\mathbb{1} + (\mathcal{L}_H+\mathcal{L}_K)\,t + \tfrac{1}{2}(\mathcal{L}_H+\mathcal{L}_K)^2 t^2 + \dots\Big][\rho] = \rho + (\mathcal{L}_H+\mathcal{L}_K)[\rho]\,t + O(t^2). \tag{4}
```

To first order (4) reproduces the master equation (2), $`\rho'(t) = (\mathcal{L}_H+\mathcal{L}_K)[\rho]`$, as it should.

> **Do we need $`\mathcal{L}_H`$ and $`\mathcal{L}_K`$ as explicit matrices?**
>
> No. We never build the superoperators explicitly. We only need to know how to *apply* $`e^{\mathcal{L}_H\tau}`$ and $`e^{\mathcal{L}_K\tau}`$ to a state, which the next sections do with a unitary and a pair of Kraus operators.

### 3. First-order Trotter splitting

We split the evolution (3) into $`n = t/\tau`$ short steps and alternate them:

```math
\rho(t) = \Big(e^{\mathcal{L}_H\tau}\, e^{\mathcal{L}_K\tau}\Big)^{t/\tau}[\rho] \;+\; O(t\,\tau). \tag{5}
```

That is, in (5) apply $`e^{\mathcal{L}_H\tau}e^{\mathcal{L}_K\tau}`$ to $`\rho`$, then again to the result, $`t/\tau`$ times in total.

> **Error bookkeeping**
>
> Each step is wrong by $`O(\tau^2)`$ (from the commutator $`[\mathcal{L}_H,\mathcal{L}_K]`$). Over $`t/\tau`$ steps these add up to a total error of $`O(t\,\tau)`$, so halving $`\tau`$ halves the error.

The remaining task: find how to apply the two factors of (5), $`e^{\mathcal{L}_H\tau}[\rho]`$ and $`e^{\mathcal{L}_K\tau}[\rho]`$.

### 4. The Hamiltonian step is exact

```math
e^{\mathcal{L}_H\tau}[\rho] = U\rho\, U^\dagger, \qquad U = e^{-iH\tau}. \tag{6}
```

Exact; verify by Taylor-expanding both sides in $`\tau`$.

### 5. The dissipative step as two Kraus operators

Expand the second factor of (5) to first order in $`\tau`$:

```math
e^{\mathcal{L}_K\tau}[\rho] = \rho + \tau\,\mathcal{L}_K[\rho] + \tfrac{\tau^2}{2}\mathcal{L}_K^2[\rho] + \dots = \rho + \tau\Big(K\rho K^\dagger - \tfrac12\{K^\dagger K,\rho\}\Big) + O(\tau^2). \tag{7}
```

Write (7) in Kraus form with

```math
M_0 = \mathbb{1} - \tfrac{\tau}{2}K^\dagger K, \qquad M_1 = \sqrt{\tau}\,K . \tag{8}
```

Indeed, from (8), $`M_0\rho M_0^\dagger = \rho - \tfrac{\tau}{2}\{K^\dagger K,\rho\} + O(\tau^2)`$ and $`M_1\rho M_1^\dagger = \tau K\rho K^\dagger`$, so (7) becomes

> **Dissipative step**
>
> ```math
> e^{\mathcal{L}_K\tau}[\rho] = M_0\rho M_0^\dagger + M_1\rho M_1^\dagger + O(\tau^2). \tag{9}
> ```

- **It is a physical channel.** A Kraus form exists, and $`M_0^\dagger M_0 + M_1^\dagger M_1 = \mathbb{1} + O(\tau^2)`$, so it is trace-preserving to the order we work at.
- **It is not unitary.** A unitary channel has a single Kraus operator. Here there are two, so we cannot apply it with a gate on the system alone.

### 6. Implementing the channel with an ancilla

Any channel with $`r`$ Kraus operators can be applied by a unitary on the system together with $`\lceil\log_2 r\rceil`$ ancilla qubits, followed by discarding the ancilla (Stinespring dilation). Channel (9) has $`r=2`$, so **one ancilla qubit** is enough. We want a unitary $`V`$ with

```math
V\big(|0\rangle\otimes|\psi\rangle\big) = \sum_k |k\rangle\otimes M_k|\psi\rangle = |0\rangle\otimes M_0|\psi\rangle + |1\rangle\otimes M_1|\psi\rangle . \tag{10}
```

The paper chooses

```math
V = e^{-i\sqrt{\tau}\,\tilde K}, \qquad \tilde K = \begin{pmatrix} 0 & K^\dagger \\ K & 0 \end{pmatrix} = |0\rangle\langle 1|\otimes K^\dagger + |1\rangle\langle 0|\otimes K . \tag{11}
```

$`K`$ itself need not be Hermitian, but $`\tilde K`$ always is, so $`V`$ in (11) is unitary.

> **Check that $`V`$ gives the right Kraus operators**
>
> Expanding (11), since $`\tilde K^2 = \begin{pmatrix} K^\dagger K & 0 \\ 0 & KK^\dagger\end{pmatrix}`$,
>
> ```math
> V = \mathbb{1} - i\sqrt{\tau}\,\tilde K - \tfrac{\tau}{2}\tilde K^2 + O(\tau^{3/2}). \tag{12}
> ```
>
> Acting with (12) on $`|0\rangle\otimes|\psi\rangle`$ (the first block column):
>
> ```math
> V|0\rangle|\psi\rangle = |0\rangle\otimes\Big(\mathbb{1} - \tfrac{\tau}{2}K^\dagger K\Big)|\psi\rangle \;+\; |1\rangle\otimes\big(-i\sqrt{\tau}\,K\big)|\psi\rangle + \dots \tag{13}
> ```
>
> Comparing (13) with (10) and (8): the ancilla-$`0`$ branch carries $`M_0`$ and the ancilla-$`1`$ branch carries $`-i M_1`$. The phase $`-i`$ cancels in $`M_1\rho M_1^\dagger`$, so it does not matter. With the sign convention $`e^{+i\sqrt\tau\tilde K}`$ written in the handwritten notes you get $`+iM_1`$ instead; same channel.

### 7. Recovering the channel by tracing out the ancilla

Prepare the ancilla in $`|0\rangle`$, apply $`V`$ from (11), then discard (trace out) the ancilla:

```math
\operatorname{Tr}_a\!\Big[V\big(|0\rangle\langle 0|\otimes\rho\big)V^\dagger\Big] = \sum_k M_k\,\rho\, M_k^\dagger . \tag{14}
```

By (9), the right side of (14) is $`e^{\mathcal{L}_K\tau}[\rho]+O(\tau^2)`$. This is Lemma 7 of the paper; prove it by expanding $`V`$ as in (12) to first order in $`\sqrt{\tau}`$ and taking the partial trace.

![Figure 1](docs/figures/notes_fig1.svg)

Figure 1. Circuit for one Trotter step of (5). Run it $`t/\tau`$ times, resetting the ancilla to $`|0\rangle`$ before each step.

### 8. The jump operator

```math
K = \int_{-\infty}^{\infty} f(s)\,A(s)\,ds, \qquad A(s) = e^{iHs}Ae^{-iHs} \tag{15}
```

Put (15) into $`\tilde K`$ from (11). Since $`A(s)^\dagger = A(s)`$, $`K^\dagger = \int \overline{f(s)}\,A(s)\,ds`$:

```math
\tilde K = \begin{pmatrix} 0 & \int \overline{f(s)}\,A(s)\,ds \\[4pt] \int f(s)\,A(s)\,ds & 0 \end{pmatrix} \tag{16}
```

### 9. Discretizing the integral

Cut to $`[-S_s,S_s]`$, grid $`s_l = l\,\tau_s`$, $`l=-M_s,\dots,M_s`$, $`\tau_s = S_s/M_s`$, trapezoidal weights $`w_l`$:

```math
K \approx K_s = \sum_{l=-M_s}^{M_s} f(s_l)\,A(s_l)\,w_l \tag{17}
```

> **Lemma 4 (paper, informal)**
>
> If $`S_s = \Omega\!\big(\tfrac{1}{\Delta}\,\mathrm{polylog}\tfrac{1}{\epsilon'}\big)`$ and $`\tau_s = O\!\big(\tfrac{1}{\|H\|}\big)`$, then $`\|K - K_s\| = O(\epsilon')`$.
>
> So a small number of points $`M_s`$ is enough.

### 10. Writing $`\tilde K_s`$ as one sum $`\sum_l \tilde H_l`$

Replace $`K`$ by $`K_s`$ from (17) in (16):

```math
\tilde K_s = \begin{pmatrix} 0 & \sum_l \overline{f(s_l)}\,A(s_l)\,w_l \\[4pt] \sum_l f(s_l)\,A(s_l)\,w_l & 0 \end{pmatrix} \tag{18}
```

Both blocks sum over the same $`l`$, so the sum comes out of the matrix:

```math
\tilde K_s = \sum_l \begin{pmatrix} 0 & \overline{f(s_l)}\,w_l \\ f(s_l)\,w_l & 0 \end{pmatrix} \otimes A(s_l) = \sum_{l=-M_s}^{M_s} \tilde H_l \tag{19}
```

The $`2\times 2`$ ancilla part is a combination of Paulis:

```math
\begin{pmatrix} 0 & \overline{f} \\ f & 0 \end{pmatrix} = \mathrm{Re}\,f\;\sigma_x + \mathrm{Im}\,f\;\sigma_y \tag{20}
```

> **Result (paper Eq. 12)**
>
> ```math
> \tilde H_l = \sigma_l \otimes A(s_l), \qquad \sigma_l = w_l\big(\sigma_x\,\mathrm{Re}\,f(s_l) + \sigma_y\,\mathrm{Im}\,f(s_l)\big) \tag{21}
> ```

### 11. The circuit for one step

```math
U = e^{-i\tau H} = e^{-i\tau\sum_j h_j P_j} \tag{22}
```

```math
V_s = e^{-i\sqrt{\tau}\,\tilde K_s} = e^{-i\sqrt{\tau}\sum_l \tilde H_l} \tag{23}
```

Both have the same form: exponential of a sum of terms. In (22) each term $`h_jP_j`$ is a Pauli string; in (23) each term is $`\tilde H_l = \sigma_l\otimes A(s_l)`$ from (21).

![Figure 2](docs/figures/notes_fig2.svg)

Figure 2. One step. Repeat $`t/\tau`$ times.

### 12. Second-order Trotter splitting of $`V_s`$

```math
V_s = e^{-i\sqrt{\tau}\sum_l \tilde H_l} \approx \overrightarrow{\prod_l}\, e^{-i\frac{\sqrt{\tau}}{2}\tilde H_l}\;\overleftarrow{\prod_l}\, e^{-i\frac{\sqrt{\tau}}{2}\tilde H_l} \tag{24}
```

### 13. Simplifying with Proposition 5

A single term of (24), using (21), looks like:

```math
e^{-i\frac{\sqrt{\tau}}{2}\tilde H_l} = \big(I\otimes e^{iHs_l}\big)\,\underbrace{e^{-i\frac{\sqrt{\tau}}{2}\sigma_l\otimes A}}_{=:\,\tilde A_l(\sqrt{\tau})}\,\big(I\otimes e^{-iHs_l}\big) \tag{25}
```

Putting all these single terms together, the inner Hamiltonian evolutions cancel by Proposition 5:

```math
V_s \approx \big(I\otimes e^{-iHS_s}\big)\,\underbrace{\Big(\overrightarrow{\prod_l}\,\tilde A_l(\sqrt{\tau})\big(I\otimes e^{iH\tau_s}\big)\Big)\Big(\overleftarrow{\prod_l}\big(I\otimes e^{-iH\tau_s}\big)\tilde A_l(\sqrt{\tau})\Big)}_{=:\,W(\sqrt{\tau})}\,\big(I\otimes e^{iHS_s}\big) \tag{26}
```

The outer $`e^{\mp iHS_s}`$ act only on the system and commute with the Hamiltonian part $`e^{-i\tau H}`$ (all are functions of $`H`$), so each one slides past it and cancels with the next repetition of $`V_s`$. Only the first $`e^{iHS_s}`$ (start of the algorithm) and the last $`e^{-iHS_s}`$ (end) remain; for ground-state preparation they can be dropped too, since $`e^{\pm iHS_s}`$ leaves the ground state unchanged:

```math
\mathcal{W}(\tau)[\rho] = \operatorname{Tr}_a\!\Big(W(\sqrt{\tau})\big[|0\rangle\langle 0|\otimes\rho\big]W^\dagger(\sqrt{\tau})\Big) \tag{27}
```

```math
\rho_{m+1} = e^{\mathcal{L}_H\tau}\,\mathcal{W}(\tau)[\rho_m] \tag{28}
```

![Figure 3](docs/figures/notes_fig3.svg)

Figure 3. Combined circuit for one step, Eq. (28). Repeat $`t/\tau`$ times.

### 14. What $`K`$ does

In the eigenbasis of $`H = \sum_i \lambda_i|\psi_i\rangle\langle\psi_i|`$, (15) becomes

```math
K = \sum_{i,j} \hat f(\lambda_i-\lambda_j)\,A_{ij}\,|\psi_i\rangle\langle\psi_j|, \qquad A_{ij} = \langle\psi_i|A|\psi_j\rangle \tag{29}
```

Grouping terms with the same $`\omega = \lambda_i-\lambda_j`$:

```math
K = \sum_{\omega} \hat f(\omega)\,A_\omega, \qquad A_\omega = \sum_{\lambda_i-\lambda_j=\omega} A_{ij}\,|\psi_i\rangle\langle\psi_j| \tag{30}
```

Each term is a jump $`\psi_j\to\psi_i`$ with energy change $`\omega`$. Two parts:

- Filter $`\hat f`$: removes the terms with $`\omega \ge 0`$ (upward jumps) and keeps $`\omega < 0`$.
- Coupling $`A`$: $`A_{ij}\neq 0`$ provides the jump $`\psi_j\to\psi_i`$. $`A`$ must connect the energy levels so every state has a downhill path to $`\psi_0`$.

#### 14.1 $`A(s)`$: a chord of jumps

Insert $`H = \sum_i \lambda_i|\psi_i\rangle\langle\psi_i|`$ into $`A(s) = e^{iHs}Ae^{-iHs}`$ from (15), and group by $`\omega`$ as in (30):

```math
A(s) = \sum_{i,j} e^{i(\lambda_i-\lambda_j)s}A_{ij}\,|\psi_i\rangle\langle\psi_j| = \sum_\omega e^{i\omega s}A_\omega \tag{31}
```

Each $`A_\omega`$ oscillates at its own frequency $`\omega`$. So $`A(s)`$ is a sum of pure oscillations: a chord made of notes.

![Figure 4](docs/figures/notes_fig4.svg)

Figure 4. Time domain: each jump is a pure oscillation (a note); $`A(s)`$ is their sum (a chord).

The Fourier transform takes a chord apart into its notes:

```math
\int A(s)\,e^{-i\nu s}\,ds = 2\pi\sum_\omega A_\omega\,\delta(\nu-\omega) \tag{32}
```

since $`\int e^{i(\omega-\nu)s}\,ds = 2\pi\,\delta(\nu-\omega)`$. In the energy domain $`A(s)`$ is a set of peaks, one at each energy change $`\omega = \lambda_i-\lambda_j`$:

![Figure 5](docs/figures/notes_fig5.svg)

Figure 5. Energy domain: one peak at each $`\omega = \lambda_i-\lambda_j`$, with height $`\|A_\omega\|`$. Ideally each peak is a $`\delta`$; drawn with small width. Peaks come in pairs $`\pm\omega`$, since $`A_{-\omega} = A_\omega^\dagger`$.

We want $`K`$ to keep only the peaks with $`\omega < 0`$ and remove those with $`\omega \ge 0`$. That is the job of the filter.

#### 14.2 The filter

Put the eigenvalues of $`H`$ on a line:

![Figure 6](docs/figures/notes_fig6.svg)

Figure 6. Eigenvalues of $`H`$ on the energy axis.

```math
\Delta = \lambda_1-\lambda_0, \qquad S_\omega \ge \lambda_{\max}-\lambda_0+\Delta \tag{33}
```

$`\Delta`$ is the smallest drop into $`\psi_0`$. $`S_\omega`$ is the width of the filter: $`\hat f = 0`$ outside $`[-S_\omega, 0]`$ (paper Eq. B2). Since $`\lambda_{\max}-\lambda_0 \le 2\|H\|`$, $`S_\omega = 2\|H\|+\Delta`$ works.

A drop $`\psi_j\to\psi_0`$ has $`\omega = \lambda_0-\lambda_j`$, so every drop into $`\psi_0`$ has $`-S_\omega+\Delta \le \omega \le -\Delta`$. This splits the $`\omega`$ axis into four ranges:

| | | |
|---|---|---|
| $`\omega \ge 0`$ | upward jumps (or no change) | mute |
| $`-\Delta < \omega < 0`$ | small drops between excited states only | edge |
| $`-S_\omega+\Delta \le \omega \le -\Delta`$ | all drops into $`\psi_0`$ | keep |
| $`\omega < -S_\omega+\Delta`$ | no jumps exist | edge, then 0 |

So the filter should satisfy

```math
\hat f(\omega) = 0 \;\;(\omega \notin [-S_\omega, 0]), \qquad \hat f(\omega) \approx 1 \;\;(-S_\omega+\Delta \le \omega \le -\Delta) \tag{34}
```

with a smooth edge of width $`\Delta`$ at each end:

![Figure 7](docs/figures/notes_fig7.svg)

Figure 7. The ranges of $`\omega`$ and the shape the filter should have.

#### 14.3 Putting $`A`$ and the filter together

The filter in time and energy are related by

```math
\int f(s)\,e^{i\omega s}\,ds = \hat f(\omega) \tag{35}
```

Put (31) into $`K`$ from (15) and use (35) on each note:

```math
K = \int f(s)\,A(s)\,ds = \sum_\omega \Big[\int f(s)\,e^{i\omega s}\,ds\Big] A_\omega = \sum_\omega \hat f(\omega)\,A_\omega \tag{36}
```

This is (30). The integral over $`s`$ in time is a multiplication in energy: each peak of $`A(s)`$ is scaled by the filter at its own $`\omega`$.

![Figure 8](docs/figures/notes_fig8.svg)

Figure 8. Multiplying each peak by $`\hat f(\omega)`$: the $`\omega \ge 0`$ peaks are removed, the $`\omega < 0`$ peaks stay. Peaks inside the edge range $`(-\Delta,0)`$ are only partly kept.

Acting on an eigenstate, $`K`$ only moves it down:

```math
K|\psi_j\rangle = \sum_{i:\,\lambda_i < \lambda_j} \hat f(\lambda_i-\lambda_j)\,A_{ij}\,|\psi_i\rangle \tag{37}
```

For the ground state every $`\omega = \lambda_i-\lambda_0 \ge 0`$, so

```math
K|\psi_0\rangle = 0 \tag{38}
```

$`\psi_0`$ has nowhere to go: it is the fixed point. Every other state is pushed down, along the jumps $`A`$ provides, until it reaches $`\psi_0`$.

#### 14.4 Choosing $`A`$

The peaks of $`A(s)`$ in (31) are set by $`A_\omega`$: there is a peak at $`\omega`$ only if $`A_{ij}\neq 0`$ for some pair with $`\lambda_i-\lambda_j=\omega`$.

- If $`[A,H]=0`$, then $`A(s)=A`$ and (31) has only $`\omega=0`$. All jump peaks are gone:

![Figure 9](docs/figures/notes_fig9.svg)

- Otherwise, some $`A_{ij}`$ can still be zero and remove peaks. The peaks that remain must give every state a downhill path to $`\psi_0`$.

The $`\psi_i`$ are unknown, so we cannot check which $`A_{ij}`$ vanish. The paper instead draws $`A`$ at random, independently at each step (Assumption 6).

### 15. Example: TFIM-4

#### 15.1 $`H`$ and the filter

```math
H = -\sum_{i=1}^{3} Z_iZ_{i+1} - g\sum_{i=1}^{4} X_i, \qquad g = 1.2, \qquad A = Z_1 \tag{39}
```

$`\|H\|`$ and $`\Delta`$ are not known, so we use estimates:

```math
\|H\| \le \sum_j |h_j| = 3 + 4g = 7.8, \qquad \Delta \approx 2(g-1) = 0.4 \;\;\text{(TFIM gap at large } L) \tag{40}
```

Filter (paper Eqs. 21–22):

```math
\hat f(\omega) = \tfrac12\Big[\mathrm{erf}\Big(\frac{\omega+a}{\delta_a}\Big) - \mathrm{erf}\Big(\frac{\omega+b}{\delta_b}\Big)\Big], \qquad f(s) = \frac{e^{-\delta_a^2 s^2/4}\,e^{ias} - e^{-\delta_b^2 s^2/4}\,e^{ibs}}{2\pi i s} \tag{41}
```

```math
a = 2.5\|H\|,\quad \delta_a = 0.5\|H\|,\quad b = \delta_b = \Delta,\quad S_s = 5/\delta_b,\quad \tau_s = \pi/(2a) \tag{42}
```

![Figure 10](docs/figures/notes_fig10.svg)

Figure 10. $`-S_\omega = -(a+2\delta_a)`$: beyond it $`\hat f \approx 0`$. Dots: $`\hat f(-S_\omega) = 0.002`$, $`\hat f(-\Delta) = 0.50`$, $`\hat f(0) = 0.08`$.
