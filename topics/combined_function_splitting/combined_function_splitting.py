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
# - File: `topics/combined_function_splitting/combined_function_splitting.py`
# - Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
# - SPDX-License-Identifier: GPL-3.0-or-later
# - Licensed under GPL-3.0-or-later; see LICENSE. Provided WITHOUT ANY WARRANTY.

# %% [markdown]
# # Symplectic perturbative solution for the combined-function magnet
#
# Memo 2026-011
#
# [2026-010] solved the EOM of $H_2 + H_3$ exactly for the sector bend ($k = 0$) and the quadrupole ($h = 0$). For
# the combined-function magnet ($h \ne 0$, $k \ne 0$) $y$ is no longer cyclic, $p_y$ is not conserved, and no closed
# form is known. This memo treats the quadrupole term as a perturbation of the exact bend:
#
# $$
# H_2 + H_3 = H_B + k\,H_Q, \qquad H_Q = \tfrac{1}{2}(x^2 - y^2),
# $$
#
# where $H_B$ is the $k = 0$ Hamiltonian. The flow of $H_B$ is the exact elliptic solution of [2026-010], and the flow
# of $k\,H_Q$ is an exact kick, $p_x \to p_x - k x s$, $p_y \to p_y + k y s$ for a step $s$. Composing the two flows
# gives a map that is exactly symplectic for any number of slices, and whose error against the exact flow of
# $H_2 + H_3$ is controlled by the number of slices $n$ and the order of the composition.
#
# Scope: the assumptions of [2026-010]; $h \ne 0$, $k \ne 0$ (either sign), $1 - \delta > 0$.

# %%
import numpy as np
import sympy as sp
from IPython.display import display
from scipy.integrate import solve_ivp
from scipy.special import ellipe, ellipeinc, ellipj, ellipk, ellipkinc

h, k, gamma0 = sp.symbols("h k gamma_0", positive=True)
x_, px, y_, py, z_s, d, E = sp.symbols("x p_x y p_y z delta E", real=True)

GAMMA0_NUM = 2.3
H_NUM = 0.2
LENGTH_NUM = 1.5
K_VALUES = (0.8, -0.8)
AMPLITUDE = 5.0e-2
ENTRANCE_DIRECTION = np.array([1.0, -0.7, 0.5, 0.3, 0.2, 0.8])
ODE_RTOL = 1.0e-13
ODE_ATOL = 1.0e-17
SLICE_COUNTS = (1, 2, 4, 8, 16)
ORDER_TOLERANCE = 0.25  # relative tolerance on the measured convergence ratios
SYMPLECTIC_TOLERANCE = 1.0e-8
K_ZERO_TOLERANCE = 1.0e-13
FD_STEP = 1.0e-3
FD_WEIGHTS = (1.0 / 12.0, -2.0 / 3.0, 2.0 / 3.0, -1.0 / 12.0)
YOSHIDA_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
YOSHIDA_W0 = -(2.0 ** (1.0 / 3.0)) * YOSHIDA_W1

# %% [markdown]
# ## 1. Hamiltonian and exact flow of the bend part
#
# The definitions and the exact bend flow are those of [2026-010, Secs. 1 and 4]; the code is repeated here so that
# the notebook is self-contained.

# %%
p_sq = px**2 + py**2
H2 = p_sq / 2 + h**2 * x_**2 / 2 - h * x_ * d + d**2 / (2 * gamma0**2)
H3 = (h * x_ - d) * (p_sq / 2 + d**2 / (2 * gamma0**2))
H_BEND = sp.expand(H2 + H3)  # k = 0
a_fac = 1 + h * x_ - d
z_rate = sp.expand(sp.diff(H_BEND, d))
W_check = -h * x_ + d / gamma0**2 + h * x_ * d / gamma0**2 - 3 * d**2 / (2 * gamma0**2)
display(sp.Eq(sp.Symbol("z'"), z_rate))
assert sp.simplify(z_rate - (-p_sq / 2 + W_check)) == 0
assert sp.simplify(sp.diff(H_BEND, px) - a_fac * px) == 0

# %%
V_expr = sp.expand(H_BEND.subs({px: 0, py: 0}))
Q_expr = sp.expand(2 * (E - V_expr) - a_fac * py**2)
Q_COEFFS = sp.lambdify([h, gamma0, E, py, d], sp.Poly(Q_expr, x_).all_coeffs(), "numpy")
quo, rem = sp.div(sp.expand(E - V_expr), a_fac, x_)
ALPHA_COEFFS = sp.lambdify([h, gamma0, E, d], [*sp.Poly(quo, x_).all_coeffs(), rem], "numpy")
W_COEFFS = sp.lambdify([h, gamma0, d], sp.Poly(W_check, x_).all_coeffs(), "numpy")
H_FUNC = sp.lambdify([x_, px, y_, py, d, h, gamma0], H_BEND, "numpy")
display(sp.Eq(sp.Symbol("Q(x)"), Q_expr))
display(sp.Eq(sp.Symbol("E-V"), sp.Eq(a_fac * quo + rem, E - V_expr)))


def jacobi_epsilon(u: float, m: float) -> float:
    """Jacobi epsilon function E(am(u|m)|m), valid for any real u by reduction with the period 2K."""
    period_count = np.round(u / (2.0 * ellipk(m)))
    reduced = u - 2.0 * period_count * ellipk(m)
    phi = ellipj(reduced, m)[3]
    return ellipeinc(phi, m) + 2.0 * period_count * ellipe(m)


def integral_d(u: float, m: float) -> float:
    """Antiderivative D(u) = (eps(u) - m sn cn / dn) / (1 - m) of 1 / dn^2 type integrals."""
    sn, cn, dn, _ = ellipj(u, m)
    return (jacobi_epsilon(u, m) - m * sn * cn / dn) / (1.0 - m)


def exact_bend(u: np.ndarray, length: float, hval: float, gamma: float) -> np.ndarray:
    """Exact flow of H_2 + H_3 through a sector dipole magnet (k = 0) with Jacobi elliptic functions."""
    x0, p0, y0, q0, z0, dl = u
    energy = H_FUNC(x0, p0, y0, q0, dl, hval, gamma)
    q2, q1, q0c = Q_COEFFS(hval, gamma, energy, q0, dl)
    root_disc = np.sqrt(q1**2 - 4.0 * q2 * q0c)
    r2, r3 = sorted([(-q1 + root_disc) / (2.0 * q2), (-q1 - root_disc) / (2.0 * q2)])
    r1 = (dl - 1.0) / hval
    m = (r3 - r2) / (r3 - r1)
    kap = 0.5 * np.sqrt(hval**3 * (r3 - r1))
    s0 = np.clip((r3 - x0) / (r3 - r2), 0.0, 1.0)
    u_start = ellipkinc(np.arcsin(np.sqrt(s0)), m)
    if (1.0 + hval * x0 - dl) * p0 > 0.0:
        u_start = -u_start
    u_end = kap * length + u_start
    sn, cn, dn, _ = ellipj(u_end, m)
    x_end = r3 - (r3 - r2) * sn**2
    a_end = 1.0 + hval * x_end - dl
    p_end = -2.0 * (r3 - r2) * kap * sn * cn * dn / a_end

    def s_fun(uu: float) -> float:
        return (uu - jacobi_epsilon(uu, m)) / m

    int_x = r3 * length - (r3 - r2) / kap * (s_fun(u_end) - s_fun(u_start))
    y_end = y0 + q0 * ((1.0 - dl) * length + hval * int_x)
    a1, a0, rem0 = ALPHA_COEFFS(hval, gamma, energy, dl)
    w1, w0 = W_COEFFS(hval, gamma, dl)
    int_inv_a = (integral_d(u_end, m) - integral_d(u_start, m)) / (hval * (r3 - r1) * kap)
    z_end = z0 + (w1 - a1) * int_x + (w0 - a0) * length - rem0 * int_inv_a
    return np.array([x_end, p_end, y_end, q0, z_end, dl])

# %% [markdown]
# ## 2. Exact flow of the quadrupole part and composition
#
# $H_Q = (x^2 - y^2)/2$ depends on $x$ and $y$ only, so $x$, $y$, $z$, $\delta$ are constant and
# $p_x' = -kx$, $p_y' = +ky$ over a step $s$. The second-order (Strang) composition of $n$ slices of length
# $\ell = L/n$ is $\prod [K(\ell/2)\,B(\ell)\,K(\ell/2)]$ with $K$ the kick and $B$ the exact bend flow. The
# fourth-order composition of Yoshida applies the Strang step with the lengths $w_1\ell, w_0\ell, w_1\ell$,
# $w_1 = 1/(2 - 2^{1/3})$, $w_0 = -2^{1/3}w_1$. A negative length $w_0\ell$ is allowed because the bend flow is
# exact for any real length.

# %%
def kick(u: np.ndarray, kval: float, step: float) -> np.ndarray:
    """Exact flow of k (x^2 - y^2) / 2 for a step of the independent variable."""
    x0, p0, y0, q0, z0, dl = u
    return np.array([x0, p0 - kval * x0 * step, y0, q0 + kval * y0 * step, z0, dl])


def strang(u: np.ndarray, length: float, kval: float) -> np.ndarray:
    """One second-order step: half kick, exact bend, half kick."""
    u = kick(u, kval, 0.5 * length)
    u = exact_bend(u, length, H_NUM, GAMMA0_NUM)
    return kick(u, kval, 0.5 * length)


def composed_map(u: np.ndarray, length: float, kval: float, n_slices: int, order: int) -> np.ndarray:
    """Symplectic map of the combined-function magnet from n slices of order 2 or 4."""
    ell = length / n_slices
    steps = (ell,) if order == 2 else (YOSHIDA_W1 * ell, YOSHIDA_W0 * ell, YOSHIDA_W1 * ell)
    for _ in range(n_slices):
        for step in steps:
            u = strang(u, step, kval)
    return u

# %% [markdown]
# ## 3. Convergence against direct integration of the EOM of $H_2 + H_3$
#
# The reference is the numerical integration of the EOM of $H_B + kH_Q$. The error should fall as $n^{-2}$ for the
# Strang composition and as $n^{-4}$ for the Yoshida composition once $n$ is large enough (the checked ratios use
# the two largest $n$). At $k = 0$ the
# map is the exact bend flow for any $n$.

# %%
H_FULL = H_BEND + k * (x_**2 - y_**2) / 2
RHS_FULL = sp.lambdify(
    [x_, px, y_, py, z_s, d, h, k, gamma0],
    [sp.diff(H_FULL, px), -sp.diff(H_FULL, x_), sp.diff(H_FULL, py), -sp.diff(H_FULL, y_), sp.diff(H_FULL, d),
     -sp.diff(H_FULL, z_s)],
    "numpy",
)


def reference(u: np.ndarray, kval: float) -> np.ndarray:
    """Direct integration of the EOM of H_2 + H_3 with the quadrupole term."""
    sol = solve_ivp(lambda t, w: RHS_FULL(*w, H_NUM, kval, GAMMA0_NUM), (0.0, LENGTH_NUM), u, rtol=ODE_RTOL,
                    atol=ODE_ATOL, method="DOP853")
    return sol.y[:, -1]


u_in = AMPLITUDE * ENTRANCE_DIRECTION
for kval in K_VALUES:
    ref = reference(u_in, kval)
    for order in (2, 4):
        errs = [np.max(np.abs(composed_map(u_in, LENGTH_NUM, kval, n, order) - ref)) for n in SLICE_COUNTS]
        print(f"k={kval:+.1f} order {order}: " + ", ".join(f"{e:.1e}" for e in errs))
        ratios = [errs[i - 1] / errs[i] for i in (-2, -1)]  # asymptotic regime: the two largest n
        expected = 2.0 ** order
        for ratio in ratios:
            assert abs(ratio - expected) < expected * ORDER_TOLERANCE
        assert errs[-1] < errs[0]

assert np.max(np.abs(composed_map(u_in, LENGTH_NUM, 0.0, 3, 2) - exact_bend(u_in, LENGTH_NUM, H_NUM, GAMMA0_NUM))) \
    < K_ZERO_TOLERANCE

# %% [markdown]
# ## 4. Symplecticity
#
# Every factor is an exact symplectic flow, so the composed map is symplectic for any $n$, even when it is far from
# the exact flow. The Jacobian is evaluated by a five-point finite difference (noise floor $\sim 10^{-12}$).

# %%
J_MAT = np.zeros((6, 6))
for i in range(3):
    J_MAT[2 * i, 2 * i + 1] = 1.0
    J_MAT[2 * i + 1, 2 * i] = -1.0


def jacobian(func, u: np.ndarray) -> np.ndarray:
    """Five-point finite-difference Jacobian of a map."""
    jac = np.zeros((6, 6))
    for j in range(6):
        for weight, shift in zip(FD_WEIGHTS, (-2.0, -1.0, 1.0, 2.0)):
            u_shift = u.copy()
            u_shift[j] += shift * FD_STEP
            jac[:, j] += weight * func(u_shift)
    return jac / FD_STEP


for kval in K_VALUES:
    for n_slices, order in ((1, 2), (4, 2), (2, 4)):
        jac = jacobian(lambda u: composed_map(u, LENGTH_NUM, kval, n_slices, order), u_in)
        defect = np.max(np.abs(jac.T @ J_MAT @ jac - J_MAT))
        print(f"k={kval:+.1f} n={n_slices} order {order}: symplectic defect {defect:.1e}")
        assert defect < SYMPLECTIC_TOLERANCE

# %% [markdown]
# ## 5. Exact Hamiltonian: the exact bend map of [2026-013] in the splitting
#
# The exact Hamiltonian of [2026-001, Sec. 10] with $\grave{k} = 0$ is
# $H = H_B^\mathrm{exact} + kH_Q$, with $H_B^\mathrm{exact} = -(1 + hx)\sqrt{P^2 - p_x^2 - p_y^2} + \delta
# + h(x + hx^2/2)$ and the same $H_Q = (x^2 - y^2)/2$. $H_Q$ again depends on $x$ and $y$ only, so the kick is the
# same, and the flow of $H_B^\mathrm{exact}$ is the closed-form map of [2026-013]. Replacing the elliptic bend by
# this map in the Strang and Yoshida compositions gives a symplectic map of the exact Hamiltonian.

# %%
BETA0_NUM = float(np.sqrt(1.0 - 1.0 / GAMMA0_NUM**2))
EXACT_STEP_ORDERS = (2, 4)


def exact_bend_2026_013(u: np.ndarray, length: float, hval: float) -> np.ndarray:
    """Closed-form flow of the exact sector-bend Hamiltonian ([2026-013], k = 0)."""
    x0, px0, y0, py0, z0, dl = u
    p_tot = np.sqrt(1.0 + 2.0 * dl + BETA0_NUM**2 * dl**2)
    theta = hval * length
    q = np.sqrt(p_tot**2 - py0**2)
    r0 = np.sqrt(q**2 - px0**2)
    a0 = 1.0 + hval * x0 - r0
    px_l = px0 * np.cos(theta) - a0 * np.sin(theta)
    r_l = np.sqrt(q**2 - px_l**2)
    x_l = (a0 * np.cos(theta) + px0 * np.sin(theta) + r_l - 1.0) / hval
    ang = np.arcsin(px_l / q) - np.arcsin(px0 / q)
    y_l = y0 + py0 * (length - ang / hval)
    z_l = z0 - BETA0_NUM**2 * dl * length + (1.0 + BETA0_NUM**2 * dl) * ang / hval
    return np.array([x_l, px_l, y_l, py0, z_l, dl])


def strang_exact(u: np.ndarray, length: float, kval: float) -> np.ndarray:
    """Second-order step with the exact bend map: half kick, exact bend, half kick."""
    u = kick(u, kval, 0.5 * length)
    u = exact_bend_2026_013(u, length, H_NUM)
    return kick(u, kval, 0.5 * length)


def composed_map_exact(u: np.ndarray, length: float, kval: float, n_slices: int, order: int) -> np.ndarray:
    """Symplectic map of the exact Hamiltonian from n slices of order 2 or 4."""
    ell = length / n_slices
    steps = (ell,) if order == 2 else (YOSHIDA_W1 * ell, YOSHIDA_W0 * ell, YOSHIDA_W1 * ell)
    for _ in range(n_slices):
        for step in steps:
            u = strang_exact(u, step, kval)
    return u


def rhs_exact(s: float, w: np.ndarray, kval: float) -> list:
    """Right-hand side of the EOM of the exact Hamiltonian with the quadrupole term (grave k = 0)."""
    xx, pxx, yy, pyy, _, dl = w
    p_tot2 = 1.0 + 2.0 * dl + BETA0_NUM**2 * dl**2
    r = np.sqrt(p_tot2 - pxx**2 - pyy**2)
    u_f = 1.0 + H_NUM * xx
    return [u_f * pxx / r, H_NUM * (r - u_f) - kval * xx, u_f * pyy / r, kval * yy,
            1.0 - (1.0 + BETA0_NUM**2 * dl) * u_f / r, 0.0]


def reference_exact(u: np.ndarray, kval: float) -> np.ndarray:
    """Direct integration of the EOM of the exact Hamiltonian."""
    sol = solve_ivp(rhs_exact, (0.0, LENGTH_NUM), u, args=(kval,), rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    return sol.y[:, -1]


# the closed-form bend map agrees with its own EOM at k = 0
BEND_EXACT_TOLERANCE = 1.0e-12
assert np.max(np.abs(exact_bend_2026_013(u_in, LENGTH_NUM, H_NUM) - reference_exact(u_in, 0.0))) < BEND_EXACT_TOLERANCE

for kval in K_VALUES:
    ref_exact = reference_exact(u_in, kval)
    for order in EXACT_STEP_ORDERS:
        errs = [np.max(np.abs(composed_map_exact(u_in, LENGTH_NUM, kval, n, order) - ref_exact))
                for n in SLICE_COUNTS]
        print(f"exact H, k={kval:+.1f} order {order}: " + ", ".join(f"{e:.1e}" for e in errs))
        for i in (-2, -1):
            ratio = errs[i - 1] / errs[i]
            assert abs(ratio - 2.0**order) < 2.0**order * ORDER_TOLERANCE
    # truncation error of the H_2 + H_3 map against the exact Hamiltonian
    trunc = np.max(np.abs(composed_map(u_in, LENGTH_NUM, kval, SLICE_COUNTS[-1], 4) - ref_exact))
    print(f"k={kval:+.1f}: H_2 + H_3 composition vs exact-H integration: {trunc:.1e}")

assert np.max(np.abs(composed_map_exact(u_in, LENGTH_NUM, 0.0, 3, 2) - exact_bend_2026_013(u_in, LENGTH_NUM, H_NUM))) \
    < K_ZERO_TOLERANCE

for kval in K_VALUES:
    for n_slices, order in ((1, 2), (2, 4)):
        jac = jacobian(lambda u: composed_map_exact(u, LENGTH_NUM, kval, n_slices, order), u_in)
        defect = np.max(np.abs(jac.T @ J_MAT @ jac - J_MAT))
        print(f"exact H, k={kval:+.1f} n={n_slices} order {order}: symplectic defect {defect:.1e}")
        assert defect < SYMPLECTIC_TOLERANCE

# %% [markdown]
# ## 6. Summary and open points
#
# 1. For $h \ne 0$ and $k \ne 0$ no closed form is known; $y$ is not cyclic and $p_y$ is not conserved.
# 2. Splitting $H_2 + H_3 = H_B + kH_Q$ gives two exactly solvable flows (elliptic bend, quadrupole kick).
# 3. Their composition is exactly symplectic for any number of slices; the error against direct integration falls
#    as $n^{-2}$ (Strang) and $n^{-4}$ (Yoshida), and vanishes at $k = 0$.
# 4. The same splitting works for the exact Hamiltonian: replace the elliptic bend flow by the closed-form map of
#    [2026-013]; the kick is unchanged (Sec. 5).
# 5. Open points: the cost of the elliptic bend flow per slice, an error estimate in terms of $k$ and $L$, and an
#    analytic first-order-in-$k$ generator.

# %% [markdown]
# ## License
#
# The narrative text in this notebook is licensed under
# [CC BY 4.0](../../LICENSES/CC-BY-4.0.txt). Code is licensed under GPL-3.0-or-later.
# See [LICENSING.md](../../LICENSING.md).
