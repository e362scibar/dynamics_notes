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
# - File: `topics/thin_quadrupole_perturbation/thin_quadrupole_perturbation.py`
# - Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
# - SPDX-License-Identifier: GPL-3.0-or-later
# - Licensed under GPL-3.0-or-later; see LICENSE. Provided WITHOUT ANY WARRANTY.

# %% [markdown]
# # Green functions of the tune shift and the beta-function change caused by a thin quadrupole magnet
#
# Memo 2026-016
#
# A thin quadrupole magnet of integrated strength $K = k\,l$ at one place $s_0$ of a storage ring changes the
# betatron tune by $\Delta\nu$ and the beta function by $\Delta\beta(s)$ around the whole ring. To first order in
# $K$ both are proportional to $K$, $\Delta\nu = G_\nu K$ and $\Delta\beta(s)/\beta(s) = G_\beta(s;s_0)\,K$. This memo
# derives $G_\nu$ and $G_\beta$ in closed form with the beta function, the betatron phase advance, and the betatron tune,
# together with the exact closed forms for one thin quadrupole.
#
# Scope:
# - Transverse motion only, x-y uncoupled; the horizontal plane is written out. $K > 0$ focuses in $x$; the vertical
#   plane has the same form with $K \to -K$ and $\beta_y$, $\psi_y$, $\nu_y$.
# - Static magnetic field (no RF), thin quadrupole $\mathbf{Q} = \begin{pmatrix}1 & 0\\ -K & 1\end{pmatrix}$, the
#   limit $l \to 0$ with $K = kl$ fixed of the quadrupole of [2026-002]. Notation of Twiss parameters and phase advance
#   as in [2026-014]; the same construction as the COD Green function of [2026-015].
# - The result is standard (see [lee2019] and [wiedemann2015]; the page-level content of those references was not
#   re-checked while writing this memo).
# - Not treated: second order in $K$ for several quadrupoles, changes of the phase advance and of $\alpha$,
#   coupling, finite length.

# %%
import numpy as np
import sympy as sp
from IPython.display import display

beta0 = sp.Symbol("beta_0", positive=True)
alpha0 = sp.Symbol("alpha_0", real=True)
beta = sp.Symbol("beta", positive=True)
alpha = sp.Symbol("alpha", real=True)
Dpsi = sp.Symbol(r"\Delta\psi", real=True)  # psi(s) - psi(s0) downstream of s0, 0 <= Dpsi < mu
nu = sp.Symbol("nu", positive=True)
K = sp.Symbol("K", real=True)
eps = sp.Symbol(r"\varepsilon", real=True)  # eps = K beta0 / 2
mu = 2 * sp.pi * nu


def cs_matrix(b0, a0, b1, a1, dpsi):
    """Return the Courant-Snyder transfer matrix from (b0, a0) to (b1, a1) with phase advance dpsi."""
    c, s = sp.cos(dpsi), sp.sin(dpsi)
    return sp.Matrix(
        [
            [sp.sqrt(b1 / b0) * (c + a0 * s), sp.sqrt(b1 * b0) * s],
            [((a0 - a1) * c - (1 + a1 * a0) * s) / sp.sqrt(b1 * b0), sp.sqrt(b0 / b1) * (c - a1 * s)],
        ]
    )


def numeric_zero(expr: sp.Expr, symbols: list, n_trials: int = 20, tol: float = 1.0e-10) -> bool:
    """Return True if expr vanishes at n_trials random points (positive symbols in (0.5, 5), others in (-1.5, 1.5))."""
    rng = np.random.default_rng(1)
    for _ in range(n_trials):
        values = {s: (rng.uniform(0.5, 5.0) if s.is_positive else rng.uniform(-1.5, 1.5)) for s in symbols}
        if abs(complex(expr.subs(values).evalf())) > tol:
            return False
    return True


# %% [markdown]
# ## 1. Perturbed one-turn matrix and the exact tune
#
# Let $\mathbf{M}_0 = \mathbf{I}\cos\mu + \mathbf{J}_0\sin\mu$ ($\mu = 2\pi\nu$) be the one-turn matrix that starts at $s_0$,
# just before the quadrupole. With the quadrupole inserted, the one turn is $\mathbf{M}_0' = \mathbf{M}_0\mathbf{Q}$. Its
# $(1,2)$ element is unchanged, $M'_{0,12} = M_{0,12} = \beta_0\sin\mu$, and
# $$
# \operatorname{tr}\mathbf{M}_0' = 2\cos\mu - K\beta_0\sin\mu
# \quad\Rightarrow\quad
# \cos 2\pi(\nu + \Delta\nu) = \cos 2\pi\nu - \frac{K\beta_0}{2}\sin 2\pi\nu .
# $$

# %%
gamma0 = (1 + alpha0**2) / beta0
J0 = sp.Matrix([[alpha0, beta0], [-gamma0, -alpha0]])
M0 = sp.eye(2) * sp.cos(mu) + J0 * sp.sin(mu)
Q = sp.Matrix([[1, 0], [-K, 1]])
M0p = (M0 * Q).applyfunc(sp.simplify)
display(sp.Eq(sp.Symbol(r"\mathbf{M}_0'"), M0p))
assert sp.simplify(M0p[0, 1] - beta0 * sp.sin(mu)) == 0  # (1,2) element unchanged
assert sp.simplify(M0p.det() - 1) == 0
cos_mu_new = sp.simplify(M0p.trace() / 2)
assert sp.simplify(cos_mu_new - (sp.cos(mu) - K * beta0 / 2 * sp.sin(mu))) == 0
display(sp.Eq(sp.cos(sp.Symbol(r"\mu'")), sp.cos(mu) - K * beta0 / 2 * sp.sin(mu)))

# %% [markdown]
# ## 2. Tune shift Green function
#
# Expanding with $\mu' = \mu + \Delta\mu$: $-\sin\mu\,\Delta\mu + \dots = -\varepsilon\sin\mu$, $\varepsilon = K\beta_0/2$, so
# $\Delta\mu = \varepsilon + O(\varepsilon^2)$, that is
# $$
# \Delta\nu = G_\nu K, \qquad G_\nu = \frac{\beta(s_0)}{4\pi}.
# $$
# The next order is computed below.

# %%
mu_s = sp.Symbol(r"\mu", positive=True)
# Implicit expansion of cos(mu + D) = cos(mu) - eps sin(mu) with D = d1 eps + d2 eps^2 + d3 eps^3 (0 < mu < pi)
d1, d2, d3 = sp.symbols("d1 d2 d3")
D = d1 * eps + d2 * eps**2 + d3 * eps**3
lhs = sp.series(sp.cos(mu_s + D), eps, 0, 4).removeO()
rhs = sp.cos(mu_s) - eps * sp.sin(mu_s)
eqs = sp.Poly(sp.expand(lhs - rhs), eps).all_coeffs()[::-1]
sol = sp.solve(eqs[1:4], [d1, d2, d3], dict=True)[0]
series = sol[d1] * eps + sol[d2] * eps**2 + sol[d3] * eps**3
display(sp.Eq(sp.Symbol(r"\Delta\mu"), sp.simplify(series)))
assert sp.simplify(sol[d1] - 1) == 0
assert sp.simplify(sol[d2] + sp.cot(mu_s) / 2) == 0  # Delta mu = eps - eps^2 cot(mu) / 2 + .
# numerical check against the exact arccos for a small eps
for mu_v in (0.7, 1.9, 2.8):
    for e in (1.0e-3, -1.0e-3):
        exact = float(sp.acos(sp.cos(mu_v) - e * sp.sin(mu_v))) - mu_v
        approx = float(series.subs({mu_s: mu_v, eps: e}))
        assert abs(exact - approx) < 1.0e-9
G_nu = beta0 / (4 * sp.pi)
display(sp.Eq(sp.Symbol(r"G_\nu"), G_nu))
assert sp.simplify(G_nu * K - eps.subs(eps, K * beta0 / 2) / (2 * sp.pi)) == 0  # Delta nu = Delta mu / (2 pi) = eps/(2 pi)

# %% [markdown]
# ## 3. Beta function: exact closed form for one thin quadrupole
#
# The perturbed Twiss parameters at $s_0^-$ follow from $\mathbf{M}_0'$:
# $\beta_0' = M'_{0,12}/\sin\mu' = \beta_0\sin\mu/\sin\mu'$ and
# $\alpha_0' = (M'_{0,11} - M'_{0,22})/(2\sin\mu') = (\alpha_0 - K\beta_0/2)\sin\mu/\sin\mu'$.
# Just after the quadrupole $\beta$ is unchanged and $\alpha_+ = \alpha_0' + K\beta_0'$. For $s$ downstream of $s_0$
# (within the turn that starts after the quadrupole), with the unperturbed transfer matrix
# $\mathbf{R} = \mathbf{M}(s_0 \to s)$ of the Courant-Snyder form, $\beta'(s) = R_{11}^2\beta_+ - 2R_{11}R_{12}\alpha_+ +
# R_{12}^2\gamma_+$. Upstream positions use the phase advance $\mu - |\Delta\psi|$.

# %%
sin_new = sp.sqrt(1 - cos_mu_new**2)  # positive branch for 0 < mu' < pi; sign fixed numerically below
sinmu = sp.sin(mu)
beta0p = beta0 * sinmu / sin_new
alpha0p = (alpha0 - K * beta0 / 2) * sinmu / sin_new
alpha_plus = alpha0p + K * beta0p
gamma_plus = (1 + alpha_plus**2) / beta0p
R = cs_matrix(beta0, alpha0, beta, alpha, Dpsi)
beta_exact = R[0, 0] ** 2 * beta0p - 2 * R[0, 0] * R[0, 1] * alpha_plus + R[0, 1] ** 2 * gamma_plus
f_beta_exact = sp.lambdify((beta0, alpha0, beta, alpha, Dpsi, nu, K), beta_exact, "numpy")
print("exact beta'(s) lambdified")

# %% [markdown]
# ## 4. Beta-function Green function (first order)
#
# The first order in $K$ of $\Delta\beta/\beta$ is
# $$
# G_\beta(s;s_0) = -\frac{\beta(s_0)}{2\sin 2\pi\nu}\cos\bigl(2|\psi(s) - \psi(s_0)| - 2\pi\nu\bigr), \qquad
# \frac{\Delta\beta(s)}{\beta(s)} = G_\beta(s;s_0)\,K .
# $$
# Equivalently, $b = \Delta\beta/\beta$ obeys $b'' + 4b = -2\beta_0 K\,\delta(\psi - \psi_0)$ with the derivatives in
# $\psi$ and the period $\mu$ (derived below by checking the jump and the periodicity).

# %%
G_beta = -beta0 / (2 * sp.sin(mu)) * sp.cos(2 * Dpsi - mu)
# Derivative of the exact beta'(s) with respect to K at K = 0, divided by beta(s), against G_beta. For any (beta, alpha) at s
# the Courant-Snyder matrix maps (beta0, alpha0) to (beta, alpha), so beta is the unperturbed beta at s.
rng = np.random.default_rng(2)
H_STEP = 1.0e-6
for _ in range(10):
    b0v, a0v = rng.uniform(1.0, 5.0), rng.uniform(-1.0, 1.0)
    b1v, a1v = rng.uniform(1.0, 5.0), rng.uniform(-1.0, 1.0)
    nuv = rng.uniform(0.1, 0.45)
    dpsi = rng.uniform(0.0, 1.0) * 2.0 * np.pi * nuv
    be_p = f_beta_exact(b0v, a0v, b1v, a1v, dpsi, nuv, H_STEP)
    be_m = f_beta_exact(b0v, a0v, b1v, a1v, dpsi, nuv, -H_STEP)
    deriv = (be_p - be_m) / (2.0 * H_STEP) / b1v
    expected = float(G_beta.subs({beta0: b0v, nu: nuv, Dpsi: dpsi}))
    assert abs(deriv - expected) < 1.0e-6, (deriv, expected)
print("first-order derivative of the exact beta'(s) equals G_beta at random points")
display(sp.Eq(sp.Symbol(r"G_\beta"), G_beta))

# Jump of db/dpsi at s0 and periodicity: b(Dpsi) = G_beta K as a function of Dpsi on [0, mu]
b_fun = G_beta * K
db = sp.diff(b_fun, Dpsi)
jump = sp.simplify(db.subs(Dpsi, 0) - db.subs(Dpsi, mu))
assert sp.simplify(jump + 2 * beta0 * K) == 0
assert sp.simplify(sp.diff(b_fun, Dpsi, 2) + 4 * b_fun) == 0  # homogeneous equation away from s0
assert sp.simplify(b_fun.subs(Dpsi, 0) - b_fun.subs(Dpsi, mu)) == 0  # continuity
display(sp.Eq(sp.Symbol(r"b'(0^+) - b'(\mu^-)"), jump))
display(sp.Eq(sp.Symbol(r"G_\beta(s_0;s_0)"), sp.simplify(G_beta.subs(Dpsi, 0))))

# %% [markdown]
# For $s$ upstream of $s_0$: with $\Delta\psi_\downarrow = \mu - |\Delta\psi|$,
# $\cos(2\Delta\psi_\downarrow - \mu) = \cos(\mu - 2|\Delta\psi|) = \cos(2|\Delta\psi| - \mu)$, so a single expression with
# $|\psi(s) - \psi(s_0)|$ covers the ring.

# %% [markdown]
# ## 5. Numerical check with a thin-lens FODO ring
#
# Same ring and routines as in [2026-015]. A thin quadrupole of strength $K$ (in $x$; $-K$ in $y$) is inserted at a
# boundary of the element list; the new tune and the new beta function are obtained from the one-turn matrix of the whole
# ring, with no use of the closed forms.

# %%
N_CELLS = 8
DRIFT_LENGTH = 2.0
FOCAL_LENGTH = 3.0
N_SUB = 20
INSERT_INDEX = 7
K_SMALL = 1.0e-4
TOL_EXACT = 1.0e-9


def drift(length: float) -> np.ndarray:
    """Return the 2x2 transfer matrix of a drift space."""
    return np.array([[1.0, length], [0.0, 1.0]])


def thin_quad(strength: float) -> np.ndarray:
    """Return the 2x2 matrix of a thin quadrupole of integrated strength K (K > 0 focusing)."""
    return np.array([[1.0, 0.0], [-strength, 1.0]])


def build_ring(focal: float, sign: float = 1.0) -> list:
    """Return the list of element matrices of the FODO ring. sign = -1 gives the other plane."""
    step = drift(DRIFT_LENGTH / N_SUB)
    cell = [thin_quad(sign / focal)] + [step] * N_SUB + [thin_quad(-sign / focal)] + [step] * N_SUB
    return cell * N_CELLS


def one_turn(elements: list, start: int = 0) -> np.ndarray:
    """Return the one-turn matrix that starts at element index start."""
    m = np.eye(2)
    for k in range(len(elements)):
        m = elements[(start + k) % len(elements)] @ m
    return m


def propagate_twiss(elements: list):
    """Return beta, alpha, psi at the n+1 boundaries; psi(0) = 0 and psi accumulates the element phase advances."""
    m0 = one_turn(elements)
    cos_mu = 0.5 * np.trace(m0)
    assert abs(cos_mu) < 1.0, "unstable ring"
    sin_mu = np.sign(m0[0, 1]) * np.sqrt(1.0 - cos_mu**2)
    b, a = m0[0, 1] / sin_mu, (m0[0, 0] - m0[1, 1]) / (2.0 * sin_mu)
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


def with_quad(elements: list, index: int, strength: float) -> list:
    """Return a copy of the element list with a thin quadrupole inserted before element index."""
    return elements[:index] + [thin_quad(strength)] + elements[index:]


def tune_of(elements: list) -> float:
    """Return the total betatron tune from the accumulated phase advance."""
    return propagate_twiss(elements)[2][-1] / (2.0 * np.pi)


def map_boundaries(n_elem: int, index: int) -> np.ndarray:
    """Return, for each original boundary 0..n_elem, the boundary index in the ring with a quadrupole inserted at index."""
    k = np.arange(n_elem + 1)
    return np.where(k <= index, k, k + 1)


def green_beta(betas0: np.ndarray, psis: np.ndarray, nu_val: float, index: int) -> np.ndarray:
    """Return G_beta(s_k; s_index) at all boundaries from the closed form."""
    dpsi_abs = np.abs(psis - psis[index])
    return -betas0[index] * np.cos(2.0 * dpsi_abs - 2.0 * np.pi * nu_val) / (2.0 * np.sin(2.0 * np.pi * nu_val))


def exact_beta(betas0, alphas0, psis, nu_val, index, strength) -> np.ndarray:
    """Return the exact perturbed beta at all original boundaries from the closed forms of Sec. 3."""
    mu_val = 2.0 * np.pi * nu_val
    b0, a0 = betas0[index], alphas0[index]
    cos_new = np.cos(mu_val) - 0.5 * strength * b0 * np.sin(mu_val)
    sin_new = np.sign(np.sin(mu_val)) * np.sqrt(1.0 - cos_new**2)
    b0p = b0 * np.sin(mu_val) / sin_new
    a0p = (a0 - 0.5 * strength * b0) * np.sin(mu_val) / sin_new
    a_plus = a0p + strength * b0p
    g_plus = (1.0 + a_plus**2) / b0p
    out = np.empty(len(psis))
    for k in range(len(psis)):
        d = psis[k] - psis[index]
        if d < 0.0:
            d += mu_val
        r = np.array(cs_matrix(b0, a0, betas0[k], alphas0[k], d).evalf().tolist(), dtype=float)
        out[k] = r[0, 0] ** 2 * b0p - 2.0 * r[0, 0] * r[0, 1] * a_plus + r[0, 1] ** 2 * g_plus
    return out


ring_x = build_ring(FOCAL_LENGTH, +1.0)
ring_y = build_ring(FOCAL_LENGTH, -1.0)
n_elem = len(ring_x)
idx_map = map_boundaries(n_elem, INSERT_INDEX)

for label, ring, sign in (("x", ring_x, +1.0), ("y", ring_y, -1.0)):
    b0s, a0s, psis = propagate_twiss(ring)
    nu_val = psis[-1] / (2.0 * np.pi)
    strength = sign * K_SMALL
    ring_new = with_quad(ring, INSERT_INDEX, strength)
    nu_new = tune_of(ring_new)
    dnu = nu_new - nu_val
    dnu_first = sign * b0s[INSERT_INDEX] * K_SMALL / (4.0 * np.pi)  # y: K -> -K
    print(f"plane={label} nu={nu_val:.6f} dnu={dnu:.6e} first-order={dnu_first:.6e} rel diff={(dnu - dnu_first) / dnu:.2e}")
    assert abs(dnu - dnu_first) / abs(dnu) < 5.0e-3 * abs(strength * b0s[INSERT_INDEX]) / K_SMALL + 1.0e-3
    # exact tune formula: cos(2 pi nu') = cos(2 pi nu) - (K beta0/2) sin(2 pi nu)
    mu_val = 2.0 * np.pi * nu_val
    cos_new = np.cos(mu_val) - 0.5 * strength * b0s[INSERT_INDEX] * np.sin(mu_val)
    assert abs(np.cos(2.0 * np.pi * nu_new) - cos_new) < TOL_EXACT
    # beta function
    b_new = propagate_twiss(ring_new)[0][idx_map]
    rel_change = (b_new - b0s) / b0s
    g = green_beta(b0s, psis, nu_val, INSERT_INDEX) * strength
    err1 = np.max(np.abs(rel_change - g)) / np.max(np.abs(rel_change))
    exact = exact_beta(b0s, a0s, psis, nu_val, INSERT_INDEX, strength)
    err_exact = np.max(np.abs(exact - b_new)) / np.max(np.abs(b_new))
    print(f"   max|dbeta/beta|={np.max(np.abs(rel_change)):.3e} first-order error={err1:.2e} exact-form error={err_exact:.2e}")
    assert err_exact < TOL_EXACT

# %% [markdown]
# ### First order is first order: scaling with $K$; superposition; breakdown near a half-integer tune

# %%
b0s, a0s, psis = propagate_twiss(ring_x)
nu_x = psis[-1] / (2.0 * np.pi)
print("K          rel. error of first-order dnu    rel. error of first-order dbeta/beta")
prev = None
for strength in (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5):
    ring_new = with_quad(ring_x, INSERT_INDEX, strength)
    dnu = tune_of(ring_new) - nu_x
    e_nu = abs(dnu - b0s[INSERT_INDEX] * strength / (4.0 * np.pi)) / abs(dnu)
    bn = propagate_twiss(ring_new)[0][idx_map]
    rc = (bn - b0s) / b0s
    e_b = np.max(np.abs(rc - green_beta(b0s, psis, nu_x, INSERT_INDEX) * strength)) / np.max(np.abs(rc))
    print(f"{strength:8.0e}   {e_nu:.3e}                      {e_b:.3e}")
    if prev is not None:
        assert e_nu < prev[0] and e_b < prev[1]  # errors shrink with K
    prev = (e_nu, e_b)

# Superposition of two small quadrupoles at different places
k1, k2, i1, i2 = 1.0e-5, -2.0e-5, 5, 100
ring_two = with_quad(with_quad(ring_x, i2, k2), i1, k1)
dnu_two = tune_of(ring_two) - nu_x
dnu_sum = (b0s[i1] * k1 + b0s[i2] * k2) / (4.0 * np.pi)
assert abs(dnu_two - dnu_sum) / abs(dnu_sum) < 1.0e-3
print(f"superposition of the tune shift: {dnu_two:.6e} vs {dnu_sum:.6e}")

# Breakdown close to the half-integer: scan the focal length
print("focal [m]  nu      2 nu     rel. error of first-order dbeta/beta at K=1e-3")
for focal in (3.0, 3.5, 4.0, 5.0, 6.0):
    ring = build_ring(focal, +1.0)
    bb, aa, pp = propagate_twiss(ring)
    nuv = pp[-1] / (2.0 * np.pi)
    strength = 1.0e-3
    bn = propagate_twiss(with_quad(ring, INSERT_INDEX, strength))[0][idx_map]
    rc = (bn - bb) / bb
    e_b = np.max(np.abs(rc - green_beta(bb, pp, nuv, INSERT_INDEX) * strength)) / np.max(np.abs(rc))
    print(f"{focal:8.2f}  {nuv:7.4f}  {2 * nuv:7.4f}  {e_b:.3e}")

# %% [markdown]
# ## Summary
#
# $$
# \Delta\nu = \frac{\beta(s_0)}{4\pi}K, \qquad
# \frac{\Delta\beta(s)}{\beta(s)} = -\frac{\beta(s_0)\,K}{2\sin 2\pi\nu}\cos\bigl(2|\psi(s) - \psi(s_0)| - 2\pi\nu\bigr),
# $$
# for $K>0$ focusing in $x$ (and $K \to -K$ in $y$). The exact closed forms are
# $\cos 2\pi(\nu + \Delta\nu) = \cos 2\pi\nu - \tfrac{1}{2}K\beta_0\sin 2\pi\nu$ and $\beta_0' = \beta_0\sin 2\pi\nu/\sin 2\pi(\nu+\Delta\nu)$.

# %% [markdown]
# This notebook is licensed under GPL-3.0-or-later; its narrative text is licensed under CC BY 4.0.
# See [LICENSING.md](../../LICENSING.md).
