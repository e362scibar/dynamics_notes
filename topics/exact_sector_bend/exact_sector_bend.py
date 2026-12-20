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
# - File: `topics/exact_sector_bend/exact_sector_bend.py`
# - Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
# - SPDX-License-Identifier: GPL-3.0-or-later
# - Licensed under GPL-3.0-or-later; see LICENSE. Provided WITHOUT ANY WARRANTY.

# %% [markdown]
# # Exact transfer map of a sector dipole magnet
#
# Memo 2026-013
#
# In a static field $\delta$ is a constant of motion, and in a sector dipole magnet ($h$ constant, $k = \grave{k} = 0$)
# $p_y$ is a constant of motion too. The equations of motion of the exact Hamiltonian of [2026-001, Sec. 10] can then
# be integrated in closed form. This notebook derives the exact map and checks it
# - symbolically against the exact equations of motion,
# - numerically against an ODE integration at large amplitudes,
# - for symplecticity, and in the limits $h \to 0$ (drift space) and small amplitude (Jacobian),
# - in a numerically stable form for small $\theta = hL$.

# %% [markdown]
# ## 1. Setup

# %%
import numpy as np
import sympy as sp
from IPython.display import display
from scipy.integrate import solve_ivp

x, px, y, py, z, d = sp.symbols("x p_x y p_y z delta", real=True)
h, L, beta0 = sp.symbols("h L beta_0", positive=True)

P2 = 1 + 2 * d + beta0**2 * d**2
U = 1 + h * x
R = sp.sqrt(P2 - px**2 - py**2)
H = -U * R + d + h * (x + h * x**2 / 2)  # exact Hamiltonian, k = 0, ks = 0

ODE_RTOL = 1.0e-13
ODE_ATOL = 1.0e-15
SPOT_TOL = 1.0e-12
HIGH_PRECISION_DIGITS = 40
HIGH_PRECISION_TOL = 1.0e-30
BETA0_NUM = 0.9


def assert_zero(expr: sp.Expr, tol: float = SPOT_TOL, point: dict | None = None) -> None:
    """Assert that expr vanishes, symbolically or at a random rational point."""
    if sp.simplify(expr) == 0:
        return
    assert point is not None, f"not simplified to zero: {expr}"
    assert abs(sp.N(expr.subs(point), 20)) < tol, f"nonzero at spot point: {sp.N(expr.subs(point), 20)}"


# %% [markdown]
# ## 2. Equations of motion and the two constants

# %%
eom = {
    "x": sp.diff(H, px),
    "px": -sp.diff(H, x),
    "y": sp.diff(H, py),
    "py": -sp.diff(H, y),
    "z": sp.diff(H, d),
}
Rs = sp.Symbol("R", positive=True)  # R = sqrt(P^2 - px^2 - py^2)
expected = {
    "x": U * px / R,
    "px": h * (R - U),
    "y": U * py / R,
    "py": sp.Integer(0),
    "z": 1 - (1 + beta0**2 * d) * U / R,
}
for name, value in eom.items():
    assert_zero(value - expected[name])
    print(name, "' =", sp.simplify(value))

# %% [markdown]
# $a \equiv 1 + hx - R$ obeys $a' = h p_x$ and $p_x' = -h a$, so $(a, p_x)$ rotates at exactly the frequency $h$.

# %%
a = U - R
a_prime = sp.diff(a, x) * eom["x"] + sp.diff(a, px) * eom["px"] + sp.diff(a, py) * eom["py"]
assert_zero(a_prime - h * px)
assert_zero(eom["px"] + h * a)
print("a' = h px and px' = -h a: verified")

# %% [markdown]
# ## 3. Closed-form map
#
# $\theta = hL$, $q = \sqrt{P^2 - p_y^2}$, $R_0 = \sqrt{q^2 - p_{x0}^2}$, $a_0 = 1 + hx_0 - R_0$.


# %%
def exact_map(u0: np.ndarray, h_num: float, dlt: float, length: float) -> np.ndarray:
    """Exact map of a sector dipole magnet for u = (x, px, y, py, z)."""
    x0, px0, y0, py0, z0 = u0
    p_tot = np.sqrt(1.0 + 2.0 * dlt + BETA0_NUM**2 * dlt**2)
    theta = h_num * length
    q = np.sqrt(p_tot**2 - py0**2)
    r0 = np.sqrt(q**2 - px0**2)
    a0 = 1.0 + h_num * x0 - r0
    px_l = px0 * np.cos(theta) - a0 * np.sin(theta)
    r_l = np.sqrt(q**2 - px_l**2)
    x_l = (a0 * np.cos(theta) + px0 * np.sin(theta) + r_l - 1.0) / h_num
    ang = np.arcsin(px_l / q) - np.arcsin(px0 / q)
    y_l = y0 + py0 * (length - ang / h_num)
    z_l = z0 - BETA0_NUM**2 * dlt * length + (1.0 + BETA0_NUM**2 * dlt) * ang / h_num
    return np.array([x_l, px_l, y_l, py0, z_l])


def rhs(s: float, u: np.ndarray, h_num: float, dlt: float) -> list:
    """Right-hand side of the exact equations of motion."""
    xx, pxx, _, pyy, _ = u
    p_tot2 = 1.0 + 2.0 * dlt + BETA0_NUM**2 * dlt**2
    r = np.sqrt(p_tot2 - pxx**2 - pyy**2)
    u_f = 1.0 + h_num * xx
    return [u_f * pxx / r, h_num * (r - u_f), u_f * pyy / r, 0.0, 1.0 - (1.0 + BETA0_NUM**2 * dlt) * u_f / r]


def integrate(u0: np.ndarray, h_num: float, dlt: float, length: float) -> np.ndarray:
    """Integrate the exact equations of motion numerically."""
    sol = solve_ivp(rhs, (0.0, length), u0, args=(h_num, dlt), method="DOP853", rtol=ODE_RTOL, atol=ODE_ATOL)
    return sol.y[:, -1]


CASES = (
    # h, L, delta, u0 = (x, px, y, py, z)
    (1.0, 1.5, 0.02, (0.02, 0.05, 0.01, 0.03, 0.0)),
    (0.2, 5.0, -0.03, (-0.01, 0.02, 0.02, -0.04, 0.001)),
    (0.5, 3.0, 0.05, (0.1, -0.15, -0.05, 0.12, 0.0)),  # large amplitude
    (0.1, 0.3, 0.0, (0.0, 0.0, 0.0, 0.0, 0.0)),
)
MAP_ODE_TOL = 1.0e-12
for h_n, L_n, dl_n, u_n in CASES:
    u_n = np.array(u_n)
    err = np.max(np.abs(exact_map(u_n, h_n, dl_n, L_n) - integrate(u_n, h_n, dl_n, L_n)))
    print(f"h={h_n} L={L_n} delta={dl_n}: max|map - ODE| = {err:.2e}")
    assert err < MAP_ODE_TOL

# %% [markdown]
# ## 4. Symbolic check: the closed form satisfies the equations of motion
#
# Differentiate the closed form with respect to $L$ and compare with the right-hand side evaluated at the map output,
# at a random rational point, with high precision.

# %%
x0, px0, y0, py0, z0 = sp.symbols("x_0 p_x0 y_0 p_y0 z_0", real=True)
P_s = sp.sqrt(P2)
th = h * L
q_s = sp.sqrt(P2 - py0**2)
R0_s = sp.sqrt(q_s**2 - px0**2)
a0_s = 1 + h * x0 - R0_s
pxL_s = px0 * sp.cos(th) - a0_s * sp.sin(th)
RL_s = sp.sqrt(q_s**2 - pxL_s**2)
xL_s = (a0_s * sp.cos(th) + px0 * sp.sin(th) + RL_s - 1) / h
ang_s = sp.asin(pxL_s / q_s) - sp.asin(px0 / q_s)
yL_s = y0 + py0 * (L - ang_s / h)
zL_s = z0 - beta0**2 * d * L + (1 + beta0**2 * d) * ang_s / h
POINT = {
    h: sp.Rational(7, 5), beta0: sp.Rational(9, 10), d: sp.Rational(1, 50), L: sp.Rational(3, 4),
    x0: sp.Rational(1, 50), px0: sp.Rational(1, 20), y0: sp.Rational(1, 100), py0: sp.Rational(3, 100), z0: 0,
}
out = {x: xL_s, px: pxL_s, y: yL_s, py: py0, z: zL_s}
for name, var in (("x", x), ("px", px), ("y", y), ("py", py), ("z", z)):
    lhs = sp.diff(out[var], L)
    rhs_val = eom[name].subs(out, simultaneous=True)
    diff_val = sp.N((lhs - rhs_val).subs(POINT), HIGH_PRECISION_DIGITS)
    print(f"d{name}/dL - rhs: {diff_val}")
    assert abs(diff_val) < HIGH_PRECISION_TOL
# identity at L = 0
for name, var, expr in (("x", x, xL_s), ("px", px, pxL_s), ("y", y, yL_s), ("z", z, zL_s)):
    base = {x: x0, px: px0, y: y0, z: z0}[var]
    assert abs(sp.N((expr - base).subs({**POINT, L: 0}), HIGH_PRECISION_DIGITS)) < HIGH_PRECISION_TOL
print("identity at L = 0: verified")

# %% [markdown]
# ## 5. Symplecticity
#
# The map is a flow of $H$, so the $6 \times 6$ Jacobian with respect to $(x, p_x, y, p_y, z, \delta)$ satisfies
# $J^\mathsf{T}\Omega J = \Omega$.

# %%
vars6 = [x0, px0, y0, py0, z0, d]
out6 = [xL_s, pxL_s, yL_s, py0, zL_s, d]
J = sp.Matrix(out6).jacobian(vars6)
J_num = J.subs(POINT).evalf(HIGH_PRECISION_DIGITS)
OMEGA = sp.zeros(6, 6)
for i in range(0, 6, 2):
    OMEGA[i, i + 1] = 1
    OMEGA[i + 1, i] = -1
resid = (J_num.T * OMEGA * J_num - OMEGA).applyfunc(abs)
print("max |J^T Omega J - Omega| =", max(resid))
assert max(resid) < HIGH_PRECISION_TOL

# %% [markdown]
# ## 6. Limits
#
# Drift limit $h \to 0$ and the Jacobian at the origin.

# %%
drift = {x: x0 + L * px0 / R0_s, px: px0}
assert abs(sp.N((xL_s - drift[x]).subs({**POINT, h: sp.Rational(1, 10**9)}), 20)) < 1.0e-8
print("h -> 0: x_L -> x0 + L px0 / R0")

origin = {x0: 0, px0: 0, y0: 0, py0: 0, z0: 0}
J0 = J.subs(origin).subs(d, 0).applyfunc(sp.simplify)
display(J0)
s_, c_ = sp.sin(th), sp.cos(th)
EXPECTED_J0 = sp.Matrix([
    [c_, s_ / h, 0, 0, 0, (1 - c_) / h],
    [-h * s_, c_, 0, 0, 0, s_],
    [0, 0, 1, L, 0, 0],
    [0, 0, 0, 1, 0, 0],
    [-s_, -(1 - c_) / h, 0, 0, 1, (1 - beta0**2) * L - (th - s_) / h],
    [0, 0, 0, 0, 0, 1],
])
assert (J0 - EXPECTED_J0).applyfunc(sp.simplify) == sp.zeros(6, 6)
print("Jacobian at origin, delta = 0: equals the dipole matrix of 2026-002")

# %% [markdown]
# Independent check of that matrix by finite differences of the ODE integration.

# %%
FD_STEP = 1.0e-6
FD_TOL = 1.0e-7
h_n, L_n = 0.7, 1.3
base_state = np.zeros(5)
J_fd = np.zeros((5, 5))
for j in range(5):
    du = np.zeros(5)
    du[j] = FD_STEP
    J_fd[:, j] = (integrate(base_state + du, h_n, 0.0, L_n) - integrate(base_state - du, h_n, 0.0, L_n)) / (2 * FD_STEP)
J0_num = np.array(J0.subs({h: h_n, L: L_n, beta0: BETA0_NUM}).evalf().tolist(), dtype=float)[:5, :5]
print("max |J_fd - J0| =", np.max(np.abs(J_fd - J0_num)))
assert np.max(np.abs(J_fd - J0_num)) < FD_TOL

# %% [markdown]
# ### Jacobian at the origin for a fixed $\delta \ne 0$
#
# Compare $\partial x_L/\partial x_0$ with the cosine of Memo 2026-012, $\cos(\theta/\sqrt{P})$.

# %%
P_sym = sp.Symbol("P", positive=True)
dxdx = sp.diff(xL_s, x0).subs({x0: 0, px0: 0, py0: 0, y0: 0})
dxdx_closed = sp.cos(th) + (P_sym - 1) * sp.sin(th) ** 2 / sp.sqrt(P_sym**2 - (P_sym - 1) ** 2 * sp.sin(th) ** 2)
assert_zero((dxdx - dxdx_closed.subs(P_sym, P_s)), point=POINT)
print("d x_L / d x_0 at the origin = cos(theta) + (P - 1) sin^2(theta) / sqrt(P^2 - (P - 1)^2 sin^2(theta))")
DELTA_SMALL = 1.0e-3
exact_val = float(dxdx.subs({h: 1.0, L: 1.0, beta0: BETA0_NUM, d: DELTA_SMALL}))
p_small = np.sqrt(1 + 2 * DELTA_SMALL + BETA0_NUM**2 * DELTA_SMALL**2)
print(f"exact {exact_val:.8f}  cos(theta) {np.cos(1.0):.8f}  cos(theta/sqrt(P)) {np.cos(1.0 / np.sqrt(p_small)):.8f}")

# %% [markdown]
# ## 7. Numerically stable form for small $\theta$
#
# $x_L - x_0 = [-a_0(1 - \cos\theta) + p_{x0}\sin\theta + (p_{x0}^2 - p_{xL}^2)/(R_0 + R_L)]/h$ and
# $\sin\theta/h = L\,\mathrm{sinc}\,\theta$, $(1 - \cos\theta)/h = hL^2\,\mathrm{sinc}^2(\theta/2)/2$.
# The angle difference uses $\mathrm{atan2}$ with the factored numerator.


# %%
def stable_map(u0: np.ndarray, h_num: float, dlt: float, length: float) -> np.ndarray:
    """Exact map written without cancellation for small theta = h L."""
    x0_, px0_, y0_, py0_, z0_ = u0
    p_tot = np.sqrt(1.0 + 2.0 * dlt + BETA0_NUM**2 * dlt**2)
    theta = h_num * length
    q = np.sqrt(p_tot**2 - py0_**2)
    r0 = np.sqrt(q**2 - px0_**2)
    a0 = 1.0 + h_num * x0_ - r0
    s_over_h = length * np.sinc(theta / np.pi)
    omc_over_h = 0.5 * h_num * length**2 * np.sinc(theta / (2.0 * np.pi)) ** 2
    d_px_over_h = -(px0_ * omc_over_h + a0 * s_over_h)  # (px_L - px0) / h
    px_l = px0_ + h_num * d_px_over_h
    r_l = np.sqrt(q**2 - px_l**2)
    dx = -a0 * omc_over_h + px0_ * s_over_h - d_px_over_h * (px0_ + px_l) / (r0 + r_l)
    num = h_num * d_px_over_h * (r0 + px0_ * (px_l + px0_) / (r0 + r_l))
    ang_over_h = np.arctan2(num, r_l * r0 + px_l * px0_) / h_num
    y_l = y0_ + py0_ * (length - ang_over_h)
    z_l = z0_ - BETA0_NUM**2 * dlt * length + (1.0 + BETA0_NUM**2 * dlt) * ang_over_h
    return np.array([x0_ + dx, px_l, y_l, py0_, z_l])


STABLE_TOL = 1.0e-13
for h_n, L_n, dl_n, u_n in CASES:
    u_n = np.array(u_n)
    err = np.max(np.abs(stable_map(u_n, h_n, dl_n, L_n) - exact_map(u_n, h_n, dl_n, L_n)))
    print(f"h={h_n}: max|stable - exact| = {err:.2e}")
    assert err < STABLE_TOL

TINY_H = 1.0e-9
u_t = np.array(CASES[0][3])
ref = integrate(u_t, TINY_H, CASES[0][2], CASES[0][1])
err_stable = np.max(np.abs(stable_map(u_t, TINY_H, CASES[0][2], CASES[0][1]) - ref))
err_plain = np.max(np.abs(exact_map(u_t, TINY_H, CASES[0][2], CASES[0][1]) - ref))
print(f"h = {TINY_H}: stable {err_stable:.2e}, plain {err_plain:.2e}")
assert err_stable < STABLE_TOL

# %% [markdown]
# ## 8. Equilibrium orbit and domain
#
# For $k = 0$ the point $x_\mathrm{eq} = (P - 1)/h$, $p_x = 0$, $p_y = 0$ is a fixed point of the map.

# %%
P_num = np.sqrt(1.0 + 2.0 * 0.03 + BETA0_NUM**2 * 0.03**2)
h_n = 0.8
u_eq = np.array([(P_num - 1.0) / h_n, 0.0, 0.0, 0.0, 0.0])
res = exact_map(u_eq, h_n, 0.03, 2.0) - u_eq
print("equilibrium orbit: x, px, y, py change =", res[:4])
assert np.max(np.abs(res[:4])) < STABLE_TOL
