# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: dynamics_notes
#     language: python
#     name: python3
# ---

# %% [markdown]
# - File: `topics/closed_orbit_green_function/closed_orbit_green_function.py`
# - Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
# - SPDX-License-Identifier: GPL-3.0-or-later
# - Licensed under GPL-3.0-or-later; see LICENSE. Provided WITHOUT ANY WARRANTY.

# %% [markdown]
# # Green function of the closed-orbit distortion in a storage ring
#
# Memo 2026-015
#
# A thin kick $\theta$ at one place $s_0$ of a storage ring distorts the closed orbit around the whole ring. The
# closed-orbit distortion (COD) is proportional to the kick, $x(s) = G(s; s_0)\,\theta$, and $G$ is the Green function
# of the COD. This memo derives $G$ in closed form with the beta function, the betatron phase advance, and the
# betatron tune.
#
# Scope:
# - Transverse motion only, x-y uncoupled; the horizontal plane is written out, the vertical plane is identical with
#   $\beta_y$, $\psi_y$, $\nu_y$.
# - Static magnetic field (no RF), so $\delta' = 0$ and $\delta = 0$; the dispersion term is not treated.
# - A thin kick $(\Delta x, \Delta p_x) = (0, \theta)$, the thin-kick limit of the steering magnet of [2026-002, Sec. 8].
#   To first order $p_x = x'$.
# - The ring is stable and not on an integer resonance, $\nu \notin \mathbb{Z}$.
#
# The result is standard (see [lee2019] and [wiedemann2015]; the page-level content of those references was not
# re-checked while writing this memo). Every formula is derived or verified with sympy and checked numerically against
# a direct solution of the closed-orbit condition for a thin-lens FODO ring.

# %%
import numpy as np
import sympy as sp
from IPython.display import display

# Symbols at the kick position s0 and at the observation point s. Dpsi = psi(s) - psi(s0) is the phase advance
# downstream of the kick, 0 <= Dpsi < 2 pi nu. nu is the betatron tune and mu = 2 pi nu the phase advance per turn.
beta0 = sp.Symbol("beta_0", positive=True)
alpha0 = sp.Symbol("alpha_0", real=True)
beta = sp.Symbol("beta", positive=True)
alpha = sp.Symbol("alpha", real=True)
Dpsi = sp.Symbol(r"\Delta\psi", real=True)
nu = sp.Symbol("nu", positive=True)
theta = sp.Symbol(r"\theta", real=True)
mu = 2 * sp.pi * nu

# %% [markdown]
# ## 1. Transfer matrix in Courant-Snyder form
#
# For uncoupled linear motion in a periodic lattice, the transfer matrix from $s_0$ to $s$ is, with the Twiss
# parameters $\beta, \alpha$ and the phase advance $\Delta\psi$,
# $$
# \mathbf{M}(s_0 \to s) =
# \begin{pmatrix}
# \sqrt{\beta/\beta_0}\,(\cos\Delta\psi + \alpha_0 \sin\Delta\psi) & \sqrt{\beta\beta_0}\,\sin\Delta\psi \\
# \dfrac{(\alpha_0 - \alpha)\cos\Delta\psi - (1 + \alpha\alpha_0)\sin\Delta\psi}{\sqrt{\beta\beta_0}} &
# \sqrt{\beta_0/\beta}\,(\cos\Delta\psi - \alpha\sin\Delta\psi)
# \end{pmatrix}.
# $$
# The one-turn matrix at $s_0$ is the case $s = s_0$, $\Delta\psi = \mu = 2\pi\nu$:
# $\mathbf{M}_0 = \mathbf{I}\cos\mu + \mathbf{J}_0 \sin\mu$ with $\mathbf{J}_0 = \begin{pmatrix}\alpha_0 & \beta_0 \\
# -\gamma_0 & -\alpha_0\end{pmatrix}$ and $\gamma_0 = (1 + \alpha_0^2)/\beta_0$.


# %%
def cs_matrix(b0, a0, b1, a1, dpsi):
    """Return the Courant-Snyder transfer matrix from (b0, a0) to (b1, a1) with phase advance dpsi."""
    c, s = sp.cos(dpsi), sp.sin(dpsi)
    return sp.Matrix(
        [
            [sp.sqrt(b1 / b0) * (c + a0 * s), sp.sqrt(b1 * b0) * s],
            [((a0 - a1) * c - (1 + a1 * a0) * s) / sp.sqrt(b1 * b0), sp.sqrt(b0 / b1) * (c - a1 * s)],
        ]
    )


M_s = cs_matrix(beta0, alpha0, beta, alpha, Dpsi)
display(sp.Eq(sp.Symbol(r"\mathbf{M}(s_0 \to s)"), M_s))

# The determinant is 1 if (beta, alpha) is a point of the same ellipse family; here det = 1 identically.
assert sp.simplify(M_s.det()) == 1

# One-turn matrix at s0: I cos(mu) + J0 sin(mu)
gamma0 = (1 + alpha0**2) / beta0
J0 = sp.Matrix([[alpha0, beta0], [-gamma0, -alpha0]])
M0 = cs_matrix(beta0, alpha0, beta0, alpha0, mu)
M0_expected = sp.eye(2) * sp.cos(mu) + J0 * sp.sin(mu)
assert sp.simplify(M0 - M0_expected) == sp.zeros(2, 2)
display(sp.Eq(sp.Symbol(r"\mathbf{M}_0"), M0_expected))

# %% [markdown]
# ## 2. Closed-orbit condition for one thin kick
#
# Let $\mathbf{u}_+ = (x, x')^\mathsf{T}$ be the closed orbit just after the kick at $s_0$. One turn brings it back to
# $s_0$ as $\mathbf{M}_0\mathbf{u}_+$, and the kick is added to get $\mathbf{u}_+$ again:
# $$
# \mathbf{u}_+ = \mathbf{M}_0\,\mathbf{u}_+ + \begin{pmatrix}0\\ \theta\end{pmatrix}
# \quad\Rightarrow\quad
# \mathbf{u}_+ = (\mathbf{I} - \mathbf{M}_0)^{-1}\begin{pmatrix}0\\ \theta\end{pmatrix}.
# $$
# Since $\det(\mathbf{I} - \mathbf{M}_0) = 2 - 2\cos\mu = 4\sin^2\pi\nu$, the inverse exists unless $\nu$ is an integer.

# %%
kick = sp.Matrix([0, theta])
IminusM0 = sp.eye(2) - M0_expected
det_I_M0 = sp.simplify(IminusM0.det())
display(sp.Eq(sp.Symbol(r"\det(\mathbf{I}-\mathbf{M}_0)"), det_I_M0))
assert sp.simplify(det_I_M0 - 4 * sp.sin(sp.pi * nu) ** 2) == 0

u_plus = sp.simplify(IminusM0.inv() * kick)
# Expected closed forms: x_+ = theta beta0 cot(pi nu) / 2, x'_+ = theta (1 - alpha0 cot(pi nu)) / 2
x_plus = theta * beta0 * sp.cot(sp.pi * nu) / 2
xp_plus = theta * (1 - alpha0 * sp.cot(sp.pi * nu)) / 2
assert sp.simplify(u_plus[0] - x_plus) == 0
assert sp.simplify(u_plus[1] - xp_plus) == 0
display(sp.Eq(sp.Symbol(r"\mathbf{u}_+"), sp.Matrix([x_plus, xp_plus])))

# %% [markdown]
# ## 3. Closed form of the Green function
#
# For $s$ downstream of $s_0$ within the same turn, $\mathbf{u}(s) = \mathbf{M}(s_0 \to s)\,\mathbf{u}_+$. The terms with
# $\alpha_0$ cancel, and
# $$
# G(s; s_0) = \frac{\sqrt{\beta(s)\beta(s_0)}}{2\sin\pi\nu}\cos(\Delta\psi - \pi\nu), \qquad 0 \le \Delta\psi < 2\pi\nu,
# $$
# with $x(s) = G(s; s_0)\,\theta$.

# %%
u_s = sp.simplify(M_s * u_plus)
G_expected = sp.sqrt(beta * beta0) / (2 * sp.sin(sp.pi * nu)) * sp.cos(Dpsi - sp.pi * nu)
G_derived = u_s[0] / theta


def numeric_zero(expr: sp.Expr, symbols: list[sp.Symbol], n_trials: int = 20, tol: float = 1.0e-10) -> bool:
    """Return True if expr vanishes at n_trials random points (symbols are drawn in physical ranges)."""
    rng = np.random.default_rng(0)
    for _ in range(n_trials):
        values = {
            s: (rng.uniform(0.5, 5.0) if s.is_positive else rng.uniform(-1.5, 1.5)) for s in symbols
        }
        values[nu] = rng.uniform(0.1, 0.9) + rng.integers(0, 5)
        if abs(complex(expr.subs(values).evalf())) > tol:
            return False
    return True


all_symbols = [beta0, alpha0, beta, alpha, Dpsi, nu, theta]
assert numeric_zero(G_derived - G_expected, all_symbols)
display(sp.Eq(sp.Symbol("G(s;s_0)"), G_expected))

# Slope of the closed orbit: G' = dG/ds with d(Dpsi)/ds = 1/beta and beta' = -2 alpha.
# Closed form: G' = -sqrt(beta0/beta) / (2 sin(pi nu)) * [alpha cos(Dpsi - pi nu) + sin(Dpsi - pi nu)]
Gp_expected = -sp.sqrt(beta0 / beta) / (2 * sp.sin(sp.pi * nu)) * (
    alpha * sp.cos(Dpsi - sp.pi * nu) + sp.sin(Dpsi - sp.pi * nu)
)
assert numeric_zero(u_s[1] / theta - Gp_expected, all_symbols)
display(sp.Eq(sp.Symbol("G'(s;s_0)"), Gp_expected))

# The same slope from differentiation of G: dG/ds with beta(s), psi(s) as functions of s.
s_var = sp.Symbol("s", real=True)
beta_f = sp.Function("beta")(s_var)
psi_f = sp.Function("psi")(s_var)
G_of_s = sp.sqrt(beta_f * beta0) / (2 * sp.sin(sp.pi * nu)) * sp.cos(psi_f - sp.Symbol("psi_0") - sp.pi * nu)
dG = sp.diff(G_of_s, s_var).subs({sp.Derivative(psi_f, s_var): 1 / beta_f, sp.Derivative(beta_f, s_var): -2 * alpha})
dG = dG.subs({beta_f: beta, psi_f - sp.Symbol("psi_0"): Dpsi})
dG = dG.subs(psi_f, Dpsi + sp.Symbol("psi_0"))
assert numeric_zero(dG - Gp_expected, all_symbols + [sp.Symbol("psi_0", real=True)])

# %% [markdown]
# ## 4. The whole ring: $s$ upstream of $s_0$
#
# For $s$ upstream of $s_0$ in the ring, the particle passes $s_0$ first and reaches $s$ after the phase advance
# $\Delta\psi_\downarrow = 2\pi\nu - |\Delta\psi|$, where $|\Delta\psi| = \psi(s_0) - \psi(s)$. Because
# $\cos(\Delta\psi_\downarrow - \pi\nu) = \cos(\pi\nu - |\Delta\psi|) = \cos(|\Delta\psi| - \pi\nu)$, the same formula holds,
# $$
# G(s; s_0) = \frac{\sqrt{\beta(s)\beta(s_0)}}{2\sin\pi\nu}\cos\bigl(|\psi(s) - \psi(s_0)| - \pi\nu\bigr),
# \qquad |\psi(s) - \psi(s_0)| \le 2\pi\nu,
# $$
# which is symmetric in $s \leftrightarrow s_0$.

# %%
Dabs = sp.Symbol(r"|\Delta\psi|", positive=True)
G_down = G_expected.subs(Dpsi, mu - Dabs)
G_abs = sp.sqrt(beta * beta0) / (2 * sp.sin(sp.pi * nu)) * sp.cos(Dabs - sp.pi * nu)
assert numeric_zero(G_down - G_abs, [beta0, beta, Dabs, nu])
display(sp.Eq(sp.Symbol("G"), G_abs))

# Jump of the slope at s0: s -> s0 from above (Dpsi -> 0) minus from below (Dpsi -> 2 pi nu), alpha -> alpha0
jump = sp.simplify(
    (Gp_expected.subs({Dpsi: 0, alpha: alpha0, beta: beta0})) - (Gp_expected.subs({Dpsi: mu, alpha: alpha0, beta: beta0}))
)
assert sp.simplify(jump + 1) == 0 or sp.simplify(jump - 1) == 0
display(sp.Eq(sp.Symbol(r"G'(s_0^+) - G'(s_0^-)"), -jump))
# Continuity of G at s0
cont = sp.simplify(G_expected.subs({Dpsi: 0, beta: beta0}) - G_expected.subs({Dpsi: mu, beta: beta0}))
assert cont == 0

# %% [markdown]
# ## 5. Properties
#
# - Maximum over $s$: $G_\mathrm{max} = \sqrt{\beta\beta_0}/(2\sin\pi\nu)$ at $|\Delta\psi| = \pi\nu$ (the point of
#   half-turn phase advance from the kick); at the kick itself $G(s_0; s_0) = \beta_0\cot(\pi\nu)/2$.
# - $G \to \infty$ as $\nu \to$ integer (integer resonance); $\sin\pi\nu$ changes sign at each integer.
# - The sign of $G$ for $0 < \nu < 1$: positive at $|\Delta\psi| = \pi\nu$.
# - Response matrix: with a corrector at $s_j$ and a BPM at $s_i$, $R_{ij} = G(s_i; s_j)$, symmetric for the same
#   set of positions.

# %%
G_at_kick = sp.simplify(G_abs.subs({Dabs: 0, beta: beta0}))
display(sp.Eq(sp.Symbol("G(s_0;s_0)"), sp.simplify(G_at_kick)))
assert sp.simplify(G_at_kick - beta0 * sp.cot(sp.pi * nu) / 2) == 0
# Closed forms agree with x_+ of Sec. 2
assert sp.simplify(G_at_kick * theta - x_plus) == 0

# %% [markdown]
# ## 6. Numerical check with a thin-lens FODO ring
#
# A ring of `N_CELLS` FODO cells, each with a focusing and a defocusing thin quadrupole and two drifts. The Twiss
# parameters are propagated from the periodic solution with the Courant-Snyder matrices, and the phase advance of each
# step is obtained from $\tan\Delta\psi = R_{12}/(\beta_0 R_{11} - \alpha_0 R_{12})$. The COD for a kick at an element
# boundary is solved directly from $(\mathbf{I} - \mathbf{M}_j)^{-1}(0, \theta)^\mathsf{T}$ with the product of the
# element matrices (no Twiss parameters), and then propagated. It is compared with the closed form.

# %%
N_CELLS = 8
DRIFT_LENGTH = 2.0  # [m]
FOCAL_LENGTH = 3.0  # [m]
N_SUB = 20  # sub-steps per drift to sample the orbit inside drifts
KICK_ANGLE = 1.0e-4  # [rad]
TOL_CLOSED_FORM = 1.0e-9


def drift(length: float) -> np.ndarray:
    """Return the 2x2 transfer matrix of a drift space."""
    return np.array([[1.0, length], [0.0, 1.0]])


def thin_quad(focal: float) -> np.ndarray:
    """Return the 2x2 matrix of a thin quadrupole with focal length focal (negative = defocusing)."""
    return np.array([[1.0, 0.0], [-1.0 / focal, 1.0]])


def build_ring(focal: float, sign: float = 1.0) -> list[np.ndarray]:
    """Return the list of element matrices of the ring (sub-stepped drifts). sign = -1 gives the other plane."""
    step = drift(DRIFT_LENGTH / N_SUB)
    cell = [thin_quad(sign * focal)] + [step] * N_SUB + [thin_quad(-sign * focal)] + [step] * N_SUB
    return cell * N_CELLS


def one_turn(elements: list[np.ndarray], start: int) -> np.ndarray:
    """Return the one-turn matrix that starts at element index start."""
    m = np.eye(2)
    for k in range(len(elements)):
        m = elements[(start + k) % len(elements)] @ m
    return m


def twiss_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    """Return (beta, alpha, fractional nu) of a stable 2x2 one-turn matrix with det = 1."""
    cos_mu = 0.5 * np.trace(m)
    assert abs(cos_mu) < 1.0, "unstable ring"
    sin_mu = np.sign(m[0, 1]) * np.sqrt(1.0 - cos_mu**2)
    beta_val = m[0, 1] / sin_mu
    alpha_val = (m[0, 0] - m[1, 1]) / (2.0 * sin_mu)
    mu_val = np.arctan2(sin_mu, cos_mu) % (2.0 * np.pi)  # fractional tune; the integer part comes from psi
    return beta_val, alpha_val, mu_val / (2.0 * np.pi)


def propagate_twiss(elements: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return beta, alpha, psi at the n+1 boundaries (index 0 = start of the ring, psi(0) = 0)."""
    b, a, nu_val = twiss_from_matrix(one_turn(elements, 0))
    betas, alphas, psis = [b], [a], [0.0]
    for m in elements:
        r11, r12 = m[0, 0], m[0, 1]
        dpsi = np.arctan2(r12, b * r11 - a * r12)
        if dpsi < 0.0:
            dpsi += np.pi
        b_new = ((r11 * b - r12 * a) ** 2 + r12**2) / b
        a_new = -((r11 * b - r12 * a) * (m[1, 0] * b - m[1, 1] * a) + r12 * m[1, 1]) / b
        b, a = b_new, a_new
        betas.append(b)
        alphas.append(a)
        psis.append(psis[-1] + dpsi)
    return np.array(betas), np.array(alphas), np.array(psis)


def direct_cod(elements: list[np.ndarray], kick_index: int, theta_val: float) -> np.ndarray:
    """Return x at the n+1 boundaries for a thin kick placed at boundary kick_index, from (I - M)^-1 directly."""
    n = len(elements)
    m0 = one_turn(elements, kick_index)
    u = np.linalg.solve(np.eye(2) - m0, np.array([0.0, theta_val]))
    xs = np.empty(n)
    # Boundary k is the entrance of element k (boundary n is boundary 0). Start just after the kick at kick_index.
    xs[kick_index] = u[0]
    for step in range(n):
        idx = (kick_index + step) % n
        u = elements[idx] @ u
        xs[(idx + 1) % n] = u[0]
    xs = np.append(xs, xs[0])
    return xs


def closed_form_cod(
    betas: np.ndarray, psis: np.ndarray, nu_val: float, kick_index: int, theta_val: float
) -> np.ndarray:
    """Return x at the n+1 boundaries from the closed-form Green function."""
    dpsi_abs = np.abs(psis - psis[kick_index])
    g = (
        np.sqrt(betas * betas[kick_index])
        / (2.0 * np.sin(np.pi * nu_val))
        * np.cos(dpsi_abs - np.pi * nu_val)
    )
    return g * theta_val


ring_x = build_ring(FOCAL_LENGTH, +1.0)
ring_y = build_ring(FOCAL_LENGTH, -1.0)
n_elem = len(ring_x)
print(f"elements={n_elem}")

for label, ring in (("x", ring_x), ("y", ring_y)):
    betas, alphas, psis = propagate_twiss(ring)
    _, _, nu_ring = twiss_from_matrix(one_turn(ring, 0))
    print(f"plane={label} nu={nu_ring:.6f} psi_total/(2 pi)={psis[-1] / (2.0 * np.pi):.6f}")
    # Phase advance of one turn from the propagation agrees with 2 pi nu (periodicity of the Twiss parameters)
    assert abs(psis[-1] - 2.0 * np.pi * nu_ring) < 1.0e-9
    assert abs(betas[-1] - betas[0]) < 1.0e-9
    # Kick positions: the start of the ring, in the middle of a drift, and at the other quadrupole
    for kick_index in (0, N_SUB // 2 + 1, N_SUB + 1, n_elem // 2 + 3):
        x_direct = direct_cod(ring, kick_index, KICK_ANGLE)
        x_closed = closed_form_cod(betas, psis, nu_ring, kick_index, KICK_ANGLE)
        err = np.max(np.abs(x_direct - x_closed)) / np.max(np.abs(x_direct))
        print(f"  kick_index={kick_index:3d} max|x|={np.max(np.abs(x_direct)):.4e} m  relative error={err:.2e}")
        assert err < TOL_CLOSED_FORM

# %% [markdown]
# ### Symmetry, slope jump, and tune dependence

# %%
betas, alphas, psis = propagate_twiss(ring_x)
_, _, nu_x = twiss_from_matrix(one_turn(ring_x, 0))

# Symmetry G(s_i; s_j) = G(s_j; s_i) and the response matrix R_ij = G(s_i; s_j) at all boundaries
idx = np.arange(n_elem)
dpsi_matrix = np.abs(psis[idx][:, None] - psis[idx][None, :])
G_matrix = (
    np.sqrt(np.outer(betas[idx], betas[idx])) / (2.0 * np.sin(np.pi * nu_x)) * np.cos(dpsi_matrix - np.pi * nu_x)
)
assert np.allclose(G_matrix, G_matrix.T)
# Compare one column of the direct solution with the corresponding column of G_matrix
for col in (3, 40, 200):
    x_direct = direct_cod(ring_x, col, 1.0)
    assert np.allclose(x_direct[:n_elem], G_matrix[:, col], rtol=1.0e-9, atol=1.0e-9)
print("response matrix symmetric and equal to the direct solution")

# Maximum of G at |Dpsi| = pi nu: sqrt(beta beta0) / (2 sin(pi nu))
j = 0
g_col = G_matrix[:, j]
bound = np.sqrt(betas[idx] * betas[j]) / (2.0 * np.sin(np.pi * nu_x))
assert np.all(g_col <= bound + 1.0e-9)
print(f"max G/bound over ring = {np.max(g_col / bound):.6f}")

# Dependence on the tune: scan the focal length and compare max|x| direct vs 1/(2 sin(pi nu)) scaling
print("focal [m]   nu        max|x| direct   max|x| closed form")
for focal in (2.6, 3.0, 4.0, 6.0):
    ring = build_ring(focal, +1.0)
    b, a, p = propagate_twiss(ring)
    _, _, nu_val = twiss_from_matrix(one_turn(ring, 0))
    xd = direct_cod(ring, 0, KICK_ANGLE)
    xc = closed_form_cod(b, p, nu_val, 0, KICK_ANGLE)
    print(f"{focal:8.2f}  {nu_val:8.5f}  {np.max(np.abs(xd)):.6e}  {np.max(np.abs(xc)):.6e}")
    assert np.allclose(xd, xc, rtol=1.0e-8, atol=1.0e-12)

# Slope jump at the kick: x' just after minus just before equals theta
kick_index = 7
m0 = one_turn(ring_x, kick_index)
u_after = np.linalg.solve(np.eye(2) - m0, np.array([0.0, KICK_ANGLE]))
u_before = u_after - np.array([0.0, KICK_ANGLE])
assert np.allclose(m0 @ u_after, u_before)  # one full turn from just after the kick returns to just before it
print("closed-orbit condition satisfied: M u_+ = u_+ - kick")

# Superposition of two kicks at different places
x_a = direct_cod(ring_x, 5, 1.0e-4)
x_b = direct_cod(ring_x, 100, -2.0e-4)
x_sum = closed_form_cod(betas, psis, nu_x, 5, 1.0e-4) + closed_form_cod(betas, psis, nu_x, 100, -2.0e-4)
assert np.allclose(x_a + x_b, x_sum, rtol=1.0e-8, atol=1.0e-12)
print("superposition verified")

# %% [markdown]
# ## Summary
#
# $$
# G(s; s_0) = \frac{\sqrt{\beta(s)\beta(s_0)}}{2\sin\pi\nu}\cos\bigl(|\psi(s) - \psi(s_0)| - \pi\nu\bigr), \qquad
# x(s) = G(s; s_0)\,\theta,
# $$
# and for several kicks $x(s) = \sum_j G(s; s_j)\,\theta_j$. The slope is
# $G'(s; s_0) = -\sqrt{\beta_0/\beta}\,[\alpha\cos(\Delta\psi - \pi\nu) + \sin(\Delta\psi - \pi\nu)]/(2\sin\pi\nu)$ for $s$
# downstream of $s_0$. Not covered: dispersion and RF, x-y coupling, gradient errors.

# %%
# Verify that the summary formula is the one derived above.
G_summary = sp.sqrt(beta * beta0) / (2 * sp.sin(sp.pi * nu)) * sp.cos(Dabs - sp.pi * nu)
assert sp.simplify(G_summary - G_abs) == 0
display(sp.Eq(sp.Symbol("G"), G_summary))

# %% [markdown]
# This notebook is licensed under GPL-3.0-or-later; its narrative text is licensed under CC BY 4.0.
# See [LICENSING.md](../../LICENSING.md).
