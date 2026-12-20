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
# - File: `topics/fixed_delta_linear_map/fixed_delta_linear_map.py`
# - Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
# - SPDX-License-Identifier: GPL-3.0-or-later
# - Licensed under GPL-3.0-or-later; see LICENSE. Provided WITHOUT ANY WARRANTY.

# %% [markdown]
# # Equations of motion and transfer matrices linearized in the transverse variables at a fixed momentum deviation
#
# Memo 2026-012
#
# The linearization of [2026-001, Sec. 12] and [2026-002] expands the Hamiltonian in all deviations
# $(x, p_x, y, p_y, \delta)$ together. In a static magnetic field $\delta$ is a constant of motion, so it can be
# treated as a parameter instead. This memo expands the Hamiltonian only in the transverse variables
# $(x, p_x, y, p_y)$ and keeps the dependence on $\delta$ exactly. With
# $P = \sqrt{1 + 2\delta + \beta_0^2\delta^2}$ the square root is expanded as
# $P\sqrt{1 - (p_x^2 + p_y^2)/P^2}$.
#
# Scope:
# - Static magnetic fields only (no RF), so $\delta' = 0$. Hard-edge elements with constant $h$ and $k$.
# - No sextupole and no octupole. The skew term $\grave{k}\,xy$ is part of the Hamiltonian of Sec. 2; closed forms are
#   given for $\grave{k} = 0$ and for the skew quadrupole magnet ($h = k = 0$, Sec. 8). The steering kick and the
#   offset of a quadrupole magnet appear only in Secs. 9 and 10. The sector dipole magnet has perpendicular end faces.
# - The equations are linear in $(x, p_x, y, p_y)$ and exact in $\delta$. Terms of second order in the transverse
#   variables are dropped, including the quadratic path-length terms of $z'$.
# - Conventions of [2026-001]: $z = s - \beta_0 c\,t$ and $\delta = (E - E_0)/(\beta_0 c P_0)$.
#
# Every result is verified with sympy, against the matrices of [2026-002] at first order in $\delta$, and
# numerically against the exact (nonlinear) EOM.

# %%
import numpy as np
import sympy as sp
from IPython.display import display
from scipy.integrate import solve_ivp

# Symbols. L is the running length inside an element: the map takes the entrance vector to the vector at distance L.
L = sp.Symbol("L", positive=True)
h = sp.Symbol("h", positive=True)
k = sp.Symbol("k", real=True)
ks = sp.Symbol("ks", real=True)  # normalized skew gradient (k-grave)
g = sp.Symbol("g", positive=True)  # g = sqrt(k) for a focusing quadrupole
beta0 = sp.Symbol("beta_0", positive=True)
P = sp.Symbol("P", positive=True)  # p / P_0, treated as an independent symbol until P(delta) is substituted
x_, px, y_, py, z_s, d = sp.symbols("x p_x y p_y z delta", real=True)
x0, px0, y0, py0, z0 = sp.symbols("x_0 p_{x0} y_0 p_{y0} z_0", real=True)
state = [x_, px, y_, py, z_s, d]
entrance = [x0, px0, y0, py0, z0, d]

# Numerical constants used by the checks below.
BETA0_NUM = 0.9
DELTAS = (1.0e-3, 1.0e-2, 3.0e-2)  # fixed momentum deviations of the numerical checks
AMPLITUDES = (1.0e-6, 1.0e-3)  # amplitudes of the transverse entrance vector
DIRECTION = np.array([1.0, -0.7, 0.5, 0.3])  # generic direction of the transverse entrance vector
ODE_RTOL = 1.0e-12
ODE_ATOL = 1.0e-15
RANDOM_POINT = {h: sp.Rational(7, 5), k: sp.Rational(-3, 4), beta0: sp.Rational(9, 10), d: sp.Rational(1, 50),
                x_: sp.Rational(1, 3), px: sp.Rational(-1, 5), y_: sp.Rational(1, 4), py: sp.Rational(1, 7)}
SPOT_TOL = 1.0e-12

P_of_d = sp.sqrt(1 + 2 * d + beta0**2 * d**2)  # P(delta) = p / P_0
P_delta = (1 + beta0**2 * d) / P_of_d  # dP/d(delta)


def assert_zero(expr: sp.Expr, point: dict = None) -> None:
    """Assert that expr vanishes: symbolically if simplify can show it, otherwise at a fixed rational point."""
    if sp.simplify(expr) == 0:
        return
    values = RANDOM_POINT if point is None else point
    assert abs(sp.N(expr.subs(values))) < SPOT_TOL, expr


# %% [markdown]
# ## 2. Hamiltonian at a fixed momentum deviation
#
# The exact Hamiltonian of [2026-001, Sec. 10] without the skew quadrupole term is
#
# $$
# H = -(1+hx)\sqrt{P^2 - p_x^2 - p_y^2} + \delta + h\big(x + \tfrac{1}{2} h x^2\big) + \tfrac{1}{2} k\,(x^2 - y^2)
#     + \grave{k}\,xy,
# \qquad P^2 = 1 + 2\delta + \beta_0^2\delta^2 .
# $$
#
# Since $\delta$ is constant, $P$ is a constant of motion too. Write the square root as
# $P\sqrt{1 - (p_x^2 + p_y^2)/P^2}$ and expand in the transverse variables with $\delta$ held exactly. Scaling
# $(x, p_x, y, p_y) \to \epsilon\,(x, p_x, y, p_y)$ and expanding in $\epsilon$:
#
# $$
# H = H^{(0)} + H^{(1)} + H^{(2)} + \cdots, \qquad
# H^{(0)} = -P + \delta, \quad H^{(1)} = h\,(1 - P)\,x, \quad
# H^{(2)} = \frac{p_x^2 + p_y^2}{2P} + \frac{(h^2+k)\,x^2}{2} - \frac{k\,y^2}{2} + \grave{k}\,xy .
# $$
#
# Unlike the expansion of [2026-001, Sec. 12], the linear term $H^{(1)}$ does not vanish for $\delta \neq 0$.

# %%
R_P = sp.sqrt(P**2 - px**2 - py**2)
H_P = -(1 + h * x_) * R_P + d + h * (x_ + h * x_**2 / 2) + k * (x_**2 - y_**2) / 2 + ks * x_ * y_
eps = sp.Symbol("epsilon", positive=True)
H_scaled = H_P.subs({x_: eps * x_, px: eps * px, y_: eps * y_, py: eps * py}, simultaneous=True)
H_series = sp.expand(sp.series(H_scaled, eps, 0, 3).removeO())
H0, H1, H2 = (H_series.coeff(eps, order) for order in range(3))
H0_text = -P + d
H1_text = h * (1 - P) * x_
H2_text = (px**2 + py**2) / (2 * P) + (h**2 + k) * x_**2 / 2 - k * y_**2 / 2 + ks * x_ * y_
display(sp.Eq(sp.Symbol("H^{(0)}"), H0))
display(sp.Eq(sp.Symbol("H^{(1)}"), H1))
display(sp.Eq(sp.Symbol("H^{(2)}"), H2))
assert sp.simplify(H0 - H0_text) == 0
assert sp.simplify(H1 - H1_text) == 0
assert sp.simplify(H2 - H2_text) == 0

# P(delta) at first and second order in delta: P = 1 + delta - delta^2 / (2 gamma_0^2) + ...
P_series = sp.series(P_of_d, d, 0, 3).removeO()
display(sp.Eq(sp.Symbol("P"), P_series))
assert sp.simplify(P_series - (1 + d - (1 - beta0**2) * d**2 / 2)) == 0
# P dP/d(delta) = 1 + beta_0^2 delta.
assert sp.simplify(P_of_d * P_delta - (1 + beta0**2 * d)) == 0

# The truncated Hamiltonian H_T, with P = P(delta) substituted so that d/d(delta) can be taken.
H_T_P = H0_text + H1_text + H2_text
H_T = H_T_P.subs(P, P_of_d)

# %% [markdown]
# ## 3. Equations of motion
#
# Hamilton's equations of $H_T$ with $s$ as the independent variable are
#
# $$
# x' = \frac{p_x}{P}, \quad p_x' = -(h^2+k)\,x - \grave{k}\,y + h\,(P - 1), \quad
# y' = \frac{p_y}{P}, \quad p_y' = k\,y - \grave{k}\,x, \quad \delta' = 0,
# $$
#
# $$
# z' = \frac{\partial H_T}{\partial\delta} = 1 - P_\delta\,(1 + hx) - \frac{P_\delta}{2P^2}\,(p_x^2 + p_y^2),
# \qquad P_\delta = \frac{dP}{d\delta} = \frac{1 + \beta_0^2\delta}{P}.
# $$
#
# The last term of $z'$ is of second order in the transverse variables. It is dropped in the linear map (it is
# the usual path-length change due to the slope, see Sec. 12), so that
# $z' = (1 - P_\delta) - h\,P_\delta\,x$ is linear in $x$.
#
# These are the first-order Taylor expansion in $(x, p_x, y, p_y)$ of the exact EOM at fixed $\delta$.

# %%
eom_T = {
    "x'": sp.diff(H_T_P, px),
    "px'": -sp.diff(H_T_P, x_),
    "y'": sp.diff(H_T_P, py),
    "py'": -sp.diff(H_T_P, y_),
}
eom_T_text = {
    "x'": px / P,
    "px'": -(h**2 + k) * x_ - ks * y_ + h * (P - 1),
    "y'": py / P,
    "py'": k * y_ - ks * x_,
}
for name, expr in eom_T.items():
    display(sp.Eq(sp.Symbol(name), expr))
    assert sp.simplify(expr - eom_T_text[name]) == 0

z_prime_full = sp.diff(H_T, d)  # z' of the truncated Hamiltonian, including the quadratic term
z_prime_text = 1 - P_delta * (1 + h * x_) - P_delta / (2 * P_of_d**2) * (px**2 + py**2)
display(sp.Eq(sp.Symbol("z'"), z_prime_text))
assert_zero(z_prime_full - z_prime_text)

# Exact EOM of [2026-001]: Taylor expansion in the transverse variables at fixed delta.
H_exact = H_P.subs(P, P_of_d)
rhs_exact = [sp.diff(H_exact, px), -sp.diff(H_exact, x_), sp.diff(H_exact, py), -sp.diff(H_exact, y_),
             sp.diff(H_exact, d), -sp.diff(H_exact, z_s)]
eom_T_with_P = [eom_T_text[name].subs(P, P_of_d) for name in ("x'", "px'", "y'", "py'")]
z_linear = (1 - P_delta) - h * P_delta * x_
for index, expr in enumerate(eom_T_with_P):
    scaled = rhs_exact[index].subs({x_: eps * x_, px: eps * px, y_: eps * y_, py: eps * py}, simultaneous=True)
    taylor = sp.series(scaled, eps, 0, 2).removeO().subs(eps, 1)
    assert_zero(taylor - expr)
scaled_z = rhs_exact[4].subs({x_: eps * x_, px: eps * px, y_: eps * y_, py: eps * py}, simultaneous=True)
taylor_z = sp.series(scaled_z, eps, 0, 2).removeO().subs(eps, 1)
assert_zero(taylor_z - z_linear)

# %% [markdown]
# At first order in $\delta$ the equations reduce to the linearized EOM of [2026-001, Sec. 12]: with
# $P - 1 = \delta + \mathcal{O}(\delta^2)$ and $1 - P_\delta = \delta/\gamma_0^2 + \mathcal{O}(\delta^2)$, the Jacobian
# of the right-hand sides at the origin (including the $\delta$ column) is the matrix $\mathbf{A}$ of
# [2026-002, Sec. 2].

# %%
rhs_new = [eom_T_text["x'"], eom_T_text["px'"], eom_T_text["y'"], eom_T_text["py'"], z_linear, sp.Integer(0)]
rhs_new = [sp.sympify(expr).subs(P, P_of_d) for expr in rhs_new]
origin = {x_: 0, px: 0, y_: 0, py: 0, z_s: 0, d: 0}
A_new = sp.Matrix(rhs_new).jacobian(state).subs(origin).applyfunc(sp.simplify)
A_std = sp.Matrix([
    [0, 1, 0, 0, 0, 0],
    [-(h**2 + k), 0, -ks, 0, 0, h],
    [0, 0, 0, 1, 0, 0],
    [-ks, 0, k, 0, 0, 0],
    [-h, 0, 0, 0, 0, 1 - beta0**2],  # 1 / gamma_0^2 = 1 - beta_0^2
    [0, 0, 0, 0, 0, 0],
])
display(A_new)
assert sp.simplify(A_new - A_std) == sp.zeros(6, 6)

# %% [markdown]
# ## 4. General solution for an element with constant $h$ and $k$
#
# With $\Omega^2 = h^2 + k > 0$ define
#
# $$
# \omega = \sqrt{\Omega^2/P}, \qquad x_c = \frac{h\,(P-1)}{\Omega^2} .
# $$
#
# Then $x'' = (-\Omega^2 x + h(P-1))/P$ becomes $x'' + \omega^2 (x - x_c) = 0$, and the solution is
#
# $$
# x(L) = x_c + \cos(\omega L)\,(x_0 - x_c) + \frac{\sin(\omega L)}{P\omega}\,p_{x0}, \qquad
# p_x(L) = -P\omega\,\sin(\omega L)\,(x_0 - x_c) + \cos(\omega L)\,p_{x0}.
# $$
#
# Integrating $z' = (1 - P_\delta) - h P_\delta\,x$:
#
# $$
# z(L) = z_0 + \big(1 - P_\delta - hP_\delta x_c\big) L
#        - h P_\delta\Big[(x_0 - x_c)\frac{\sin\omega L}{\omega} + p_{x0}\,\frac{1 - \cos\omega L}{P\omega^2}\Big].
# $$
#
# The vertical plane has $y'' = k\,y/P$.

# %%
Om2 = sp.Symbol("Omega2", positive=True)  # Omega^2 = h^2 + k
omega = sp.sqrt(Om2 / P)
x_c = h * (P - 1) / Om2
x_L = x_c + sp.cos(omega * L) * (x0 - x_c) + sp.sin(omega * L) / (P * omega) * px0
px_L = -P * omega * sp.sin(omega * L) * (x0 - x_c) + sp.cos(omega * L) * px0
P_dl = sp.Symbol("P_delta", positive=True)  # dP/d(delta) as an independent symbol
z_L = (z0 + (1 - P_dl - h * P_dl * x_c) * L
       - h * P_dl * ((x0 - x_c) * sp.sin(omega * L) / omega + px0 * (1 - sp.cos(omega * L)) / (P * omega**2)))
display(sp.Eq(sp.Symbol("x(L)"), x_L))
display(sp.Eq(sp.Symbol("p_x(L)"), px_L))
display(sp.Eq(sp.Symbol("z(L)"), z_L))

# The solution satisfies the EOM (with k = Omega^2 - h^2) and the initial conditions.
k_of_Om = Om2 - h**2
assert sp.simplify(sp.diff(x_L, L) - px_L / P) == 0
assert sp.simplify(sp.diff(px_L, L) - (-(Om2) * x_L + h * (P - 1))) == 0
assert sp.simplify(sp.diff(z_L, L) - ((1 - P_dl) - h * P_dl * x_L)) == 0
assert sp.simplify(x_L.subs(L, 0) - x0) == 0
assert sp.simplify(px_L.subs(L, 0) - px0) == 0
assert sp.simplify(z_L.subs(L, 0) - z0) == 0

# The 2x2 block is symplectic for every P (determinant one).
M_xx = sp.Matrix([[sp.cos(omega * L), sp.sin(omega * L) / (P * omega)],
                  [-P * omega * sp.sin(omega * L), sp.cos(omega * L)]])
assert sp.simplify(M_xx.det() - 1) == 0

# %% [markdown]
# ## 5. Drift space
#
# $h = k = 0$: $x(L) = x_0 + L\,p_{x0}/P$, $y(L) = y_0 + L\,p_{y0}/P$, $z(L) = z_0 + L\,(1 - P_\delta)$.

# %%
x_drift = x0 + L * px0 / P
y_drift = y0 + L * py0 / P
z_drift = z0 + L * (1 - P_delta)
# EOM check: x'' = 0 with x' = p_x / P, z' = 1 - P_delta.
assert sp.diff(x_drift, L) == px0 / P
assert sp.diff(z_drift, L) == 1 - P_delta

# %% [markdown]
# ## 6. Sector dipole magnet
#
# $k = 0$, $\Omega^2 = h^2$: $\omega = h/\sqrt{P}$, $x_c = (P-1)/h$, $P\omega = h\sqrt{P}$, $P\omega^2 = h^2$. With
# $\varphi = \omega L = hL/\sqrt{P}$,
#
# $$
# \begin{aligned}
# x(L) &= \cos\varphi\,x_0 + \frac{\sin\varphi}{h\sqrt{P}}\,p_{x0} + \frac{(P-1)(1 - \cos\varphi)}{h}, \\
# p_x(L) &= -h\sqrt{P}\sin\varphi\,x_0 + \cos\varphi\,p_{x0} + \sqrt{P}\,(P-1)\sin\varphi, \\
# z(L) &= z_0 - P_\delta\sqrt{P}\sin\varphi\,x_0 - \frac{P_\delta(1 - \cos\varphi)}{h}\,p_{x0}
#         - \beta_0^2\delta\,L + \frac{P_\delta\sqrt{P}\,(P-1)\sin\varphi}{h}.
# \end{aligned}
# $$
#
# The vertical plane is $y(L) = y_0 + L\,p_{y0}/P$.

# %%
phi = h * L / sp.sqrt(P)
x_bend = (sp.cos(phi) * x0 + sp.sin(phi) / (h * sp.sqrt(P)) * px0 + (P - 1) * (1 - sp.cos(phi)) / h)
px_bend = -h * sp.sqrt(P) * sp.sin(phi) * x0 + sp.cos(phi) * px0 + sp.sqrt(P) * (P - 1) * sp.sin(phi)
z_bend = (z0 - P_dl * sp.sqrt(P) * sp.sin(phi) * x0 - P_dl * (1 - sp.cos(phi)) / h * px0
          - (P * P_dl - 1) * L + P_dl * sp.sqrt(P) * (P - 1) * sp.sin(phi) / h)
# P * P_delta - 1 = beta_0^2 delta, so the last two pieces of z are the terms written above.
general_at_bend = {Om2: h**2}
assert sp.simplify(x_L.subs(general_at_bend) - x_bend) == 0
assert sp.simplify(px_L.subs(general_at_bend) - px_bend) == 0
assert sp.simplify(z_L.subs(general_at_bend) - z_bend) == 0

# %% [markdown]
# ### Expansion about the equilibrium orbit
#
# For $\grave{k} = 0$ the point $p_x = 0$, $x = x_\mathrm{eq} = h(P-1)/(h^2+k)$ is an exact fixed point of the EOM
# (there $R = P$ and $p_x' = -h(1 + h x_\mathrm{eq}) + hP - k x_\mathrm{eq} = 0$). Put $x = x_\mathrm{eq} + \xi$. With
# $f = 1 + h x_\mathrm{eq}$ the second-order Hamiltonian is
#
# $$
# H = H^{(0)} + \frac{f}{2P}\,(p_x^2 + p_y^2) + \frac{(h^2+k)\,\xi^2}{2} - \frac{k\,y^2}{2} + \cdots,
# $$
#
# with no linear term. For the sector dipole magnet ($k = 0$), $f = P$, $H^{(0)} = -1 - \beta_0^2\delta^2/2$, and
#
# $$
# H_\xi = -1 - \frac{\beta_0^2\delta^2}{2} + \frac{p_x^2 + p_y^2}{2} + \frac{h^2\xi^2}{2} .
# $$
#
# Since $x_\mathrm{eq}$ depends on $\delta$, the translation is canonical together with $\tilde{z} = z - (P_\delta/h)\,p_x$
# (generating function $F_2 = (x - x_\mathrm{eq}(\tilde\delta))\,\tilde{p}_x + z\tilde\delta$). The EOM are
# $\xi' = p_x$, $p_x' = -h^2\xi$, $y' = p_y$, $p_y' = 0$, $\tilde{z}' = -\beta_0^2\delta$, and for the original $z$,
# $z' = \tilde{z}' + (P_\delta/h)\,p_x' = -\beta_0^2\delta - hP_\delta\,\xi$.

# %%
xi = sp.Symbol("xi", real=True)
x_eq = h * (P - 1) / (h**2 + k)
f_eq = 1 + h * x_eq
H_xi_P = H_P.subs(ks, 0).subs(x_, x_eq + xi)
H_xi_scaled = H_xi_P.subs({xi: eps * xi, px: eps * px, y_: eps * y_, py: eps * py}, simultaneous=True)
H_xi_series = sp.expand(sp.series(H_xi_scaled, eps, 0, 3).removeO())
assert sp.simplify(H_xi_series.coeff(eps, 1)) == 0  # x_eq is an equilibrium: no linear term
H_xi_2 = f_eq * (px**2 + py**2) / (2 * P) + (h**2 + k) * xi**2 / 2 - k * y_**2 / 2
assert sp.simplify(H_xi_series.coeff(eps, 2) - H_xi_2) == 0
display(sp.Eq(sp.Symbol("H_xi^{(2)}"), H_xi_2))

# Sector dipole magnet (k = 0): f = P, the coefficient of p^2 is 1/2, and H^(0) = -1 - beta_0^2 delta^2 / 2.
H_xi_bend = H_xi_series.subs(k, 0)
H0_bend = sp.simplify(H_xi_bend.coeff(eps, 0).subs(P, P_of_d))
display(sp.Eq(sp.Symbol("H_xi^{(0)}"), H0_bend))
assert sp.simplify(H0_bend + 1 + beta0**2 * d**2 / 2) == 0
assert sp.simplify(H_xi_bend.coeff(eps, 2) - ((px**2 + py**2) / 2 + h**2 * xi**2 / 2)) == 0
x_eq_bend = (P - 1) / h
assert sp.simplify(x_eq.subs(k, 0) - x_eq_bend) == 0
# Exact fixed point: px = 0 and x = x_eq give x' = 0 and px' = 0 in the exact EOM of [2026-001].
exact_at_eq = [expr.subs({x_: x_eq_bend, px: 0, y_: 0, py: 0, k: 0, ks: 0}).subs(P, P_of_d) for expr in rhs_exact[:4]]
assert [sp.simplify(e) for e in exact_at_eq] == [0, 0, 0, 0]

# EOM of H_xi, z-tilde, and the original z.
eom_xi = [sp.diff(H_xi_bend.coeff(eps, 2), px), -sp.diff(H_xi_bend.coeff(eps, 2), xi),
          sp.diff(H_xi_bend.coeff(eps, 2), py), -sp.diff(H_xi_bend.coeff(eps, 2), y_)]
assert [sp.simplify(a - b) for a, b in zip(eom_xi, [px, -h**2 * xi, py, 0])] == [0, 0, 0, 0]
z_tilde_prime = sp.diff(H0_bend, d)
assert sp.simplify(z_tilde_prime + beta0**2 * d) == 0
x_eq_delta = sp.diff(x_eq_bend.subs(P, P_of_d), d)  # d x_eq / d delta = P_delta / h
assert sp.simplify(x_eq_delta - P_delta / h) == 0
z_prime_from_xi = z_tilde_prime + x_eq_delta * (-h**2 * xi)
# It agrees with the linear z' of the fixed-delta expansion, z' = (1 - P_delta) - h P_delta x, at x = x_eq + xi.
assert_zero(z_prime_from_xi - z_linear.subs(x_, x_eq_bend.subs(P, P_of_d) + xi).subs(h, h))

# Solution about the equilibrium orbit.
theta_s = h * L
x_beq = x_eq_bend + sp.cos(theta_s) * (x0 - x_eq_bend) + sp.sin(theta_s) / h * px0
px_beq = -h * sp.sin(theta_s) * (x0 - x_eq_bend) + sp.cos(theta_s) * px0
y_beq = y0 + L * py0
z_beq = z0 - beta0**2 * d * L + P_delta / h * (px_beq - px0)
assert sp.simplify(sp.diff(x_beq, L) - px_beq) == 0
assert sp.simplify(sp.diff(px_beq, L) + h**2 * (x_beq - x_eq_bend)) == 0
assert sp.simplify(sp.diff(z_beq, L) - (-beta0**2 * d - h * P_delta * (x_beq - x_eq_bend))) == 0
assert x_beq.subs(L, 0) == x0 and sp.simplify(px_beq.subs(L, 0) - px0) == 0
# Explicit form of the z row: z(L) = z0 - P_delta sin(theta) xi0 - P_delta (1 - cos theta) / h p_x0 - beta_0^2 delta L.
z_beq_text = (z0 - P_delta * sp.sin(theta_s) * (x0 - x_eq_bend) - P_delta * (1 - sp.cos(theta_s)) / h * px0
              - beta0**2 * d * L)
assert sp.simplify(z_beq - z_beq_text) == 0
M_xi = sp.Matrix([[sp.cos(theta_s), sp.sin(theta_s) / h], [-h * sp.sin(theta_s), sp.cos(theta_s)]])
assert sp.simplify(M_xi.det() - 1) == 0
display(sp.Matrix([x_beq, px_beq, z_beq]))

# %% [markdown]
# ## 7. Quadrupole magnet
#
# $h = 0$, $k = g^2 > 0$: no dispersive term ($x_c = 0$), $\omega_x = g/\sqrt{P}$, $P\omega_x = g\sqrt{P}$. The
# vertical plane has $y'' = g^2 y/P$ with the same $\omega$ and hyperbolic functions. $z(L) = z_0 + L\,(1 - P_\delta)$.

# %%
omega_q = g / sp.sqrt(P)
x_quad = sp.cos(omega_q * L) * x0 + sp.sin(omega_q * L) / (g * sp.sqrt(P)) * px0
px_quad = -g * sp.sqrt(P) * sp.sin(omega_q * L) * x0 + sp.cos(omega_q * L) * px0
y_quad = sp.cosh(omega_q * L) * y0 + sp.sinh(omega_q * L) / (g * sp.sqrt(P)) * py0
py_quad = g * sp.sqrt(P) * sp.sinh(omega_q * L) * y0 + sp.cosh(omega_q * L) * py0
z_quad = z0 + L * (1 - P_delta)
assert sp.simplify(sp.diff(x_quad, L) - px_quad / P) == 0
assert sp.simplify(sp.diff(px_quad, L) + g**2 * x_quad) == 0
assert sp.simplify(sp.diff(y_quad, L) - py_quad / P) == 0
assert sp.simplify(sp.diff(py_quad, L) - g**2 * y_quad) == 0
# General solution at h = 0, Omega^2 = g^2.
assert sp.simplify(x_L.subs({h: 0}).subs(Om2, g**2) - x_quad) == 0

# %% [markdown]
# ## 8. Skew quadrupole magnet
#
# $h = k = 0$ and $\grave{k} \neq 0$. The potential term $\grave{k}\,xy$ is quadratic in the transverse variables
# and does not depend on $P$, so $H^{(2)}$ gains $\grave{k}\,xy$ and $H^{(0)}$, $H^{(1)}$ are unchanged:
#
# $$
# x' = \frac{p_x}{P}, \quad p_x' = -\grave{k}\,y, \quad y' = \frac{p_y}{P}, \quad p_y' = -\grave{k}\,x, \quad
# z' = 1 - P_\delta .
# $$
#
# The sum and the difference decouple, $(x \pm y)'' = \mp(\grave{k}/P)\,(x \pm y)$. For $\grave{k} = g^2 > 0$ with
# $\omega = g/\sqrt{P}$, the sum follows the focusing block $\mathbf{T}$ and the difference the defocusing block
# $\mathbf{H}$,
#
# $$
# \mathbf{T} = \begin{pmatrix} \cos\omega L & \dfrac{\sin\omega L}{g\sqrt{P}} \\ -g\sqrt{P}\sin\omega L & \cos\omega L
# \end{pmatrix}, \qquad
# \mathbf{H} = \begin{pmatrix} \cosh\omega L & \dfrac{\sinh\omega L}{g\sqrt{P}} \\ g\sqrt{P}\sinh\omega L & \cosh\omega L
# \end{pmatrix},
# $$
#
# and $\mathbf{M}_T = \begin{pmatrix} (\mathbf{T}+\mathbf{H})/2 & (\mathbf{T}-\mathbf{H})/2 \\
# (\mathbf{T}-\mathbf{H})/2 & (\mathbf{T}+\mathbf{H})/2 \end{pmatrix}$ in the order $(x, p_x, y, p_y)$.

# %%
g_s = sp.Symbol("g_s", positive=True)  # ks = g_s^2 > 0
H_skew_P = H_P.subs({h: 0, k: 0})  # contains the term ks * x * y
H_skew_scaled = H_skew_P.subs({x_: eps * x_, px: eps * px, y_: eps * y_, py: eps * py}, simultaneous=True)
H_skew_series = sp.expand(sp.series(H_skew_scaled, eps, 0, 3).removeO())
assert sp.simplify(H_skew_series.coeff(eps, 0) - H0_text) == 0
assert sp.simplify(H_skew_series.coeff(eps, 1)) == 0
assert sp.simplify(H_skew_series.coeff(eps, 2) - ((px**2 + py**2) / (2 * P) + ks * x_ * y_)) == 0
H_skew_T = H_skew_series.coeff(eps, 0) + H_skew_series.coeff(eps, 2)
eom_skew = [sp.diff(H_skew_T, px), -sp.diff(H_skew_T, x_), sp.diff(H_skew_T, py), -sp.diff(H_skew_T, y_)]
display(sp.Matrix(eom_skew))
assert [sp.simplify(a - b) for a, b in zip(eom_skew, [px / P, -ks * y_, py / P, -ks * x_])] == [0, 0, 0, 0]


def trig_block_P(w: sp.Expr, strength: sp.Expr) -> sp.Matrix:
    """Focusing 2x2 block in (x, p_x) with the strength divided by P: x'' + (strength / P) x = 0."""
    return sp.Matrix([[sp.cos(w * L), sp.sin(w * L) / (strength * sp.sqrt(P))],
                      [-strength * sp.sqrt(P) * sp.sin(w * L), sp.cos(w * L)]])


def hyp_block_P(w: sp.Expr, strength: sp.Expr) -> sp.Matrix:
    """Defocusing 2x2 block in (x, p_x) with the strength divided by P: x'' - (strength / P) x = 0."""
    return sp.Matrix([[sp.cosh(w * L), sp.sinh(w * L) / (strength * sp.sqrt(P))],
                      [strength * sp.sqrt(P) * sp.sinh(w * L), sp.cosh(w * L)]])


omega_skew = g_s / sp.sqrt(P)
T_blk = trig_block_P(omega_skew, g_s)
H_blk = hyp_block_P(omega_skew, g_s)
M_skew_T = sp.Matrix(sp.BlockMatrix([[(T_blk + H_blk) / 2, (T_blk - H_blk) / 2],
                                     [(T_blk - H_blk) / 2, (T_blk + H_blk) / 2]]).as_explicit())
A_skew_P = sp.Matrix([[0, 1 / P, 0, 0], [0, 0, -g_s**2, 0], [0, 0, 0, 1 / P], [-g_s**2, 0, 0, 0]])
J2 = sp.Matrix([[0, 1], [-1, 0]])
J4 = sp.diag(J2, J2)
assert (sp.diff(M_skew_T, L) - A_skew_P * M_skew_T).applyfunc(sp.simplify) == sp.zeros(4, 4)
assert M_skew_T.subs(L, 0) == sp.eye(4)
assert (M_skew_T.T * J4 * M_skew_T - J4).applyfunc(sp.simplify) == sp.zeros(4, 4)
display(M_skew_T)

# %% [markdown]
# ## 9. Steering magnet
#
# A straight element ($h = k = 0$) with a uniform field. With the kick angles $\theta_x$, $\theta_y$ of
# [2026-002, Sec. 8], defined as the changes of the canonical momenta $p_x$, $p_y$ over the element of length $L$, the
# potential is $-(\theta_x x + \theta_y y)/L$ and it only enters $H^{(1)}$:
#
# $$
# H^{(1)} = -\frac{\theta_x\,x + \theta_y\,y}{L}, \qquad
# x' = \frac{p_x}{P}, \quad p_x' = \frac{\theta_x}{L}, \quad y' = \frac{p_y}{P}, \quad p_y' = \frac{\theta_y}{L},
# \quad z' = 1 - P_\delta .
# $$
#
# The EOM have constant coefficients, so there is no further approximation. The kick of the canonical momentum does not
# depend on $\delta$, and the kick of the angle is $\Delta x' = \theta_x/P$. The solution is
#
# $$
# x(L) = x_0 + \frac{L}{P}\,p_{x0} + \frac{\theta_x L}{2P}, \quad p_x(L) = p_{x0} + \theta_x, \quad
# z(L) = z_0 + L\,(1 - P_\delta),
# $$
#
# and the same for $y$: a drift of length $L/2$, a kick $(\Delta p_x, \Delta p_y) = (\theta_x, \theta_y)$, and a drift of
# length $L/2$.

# %%
thx, thy = sp.symbols("theta_x theta_y", real=True)
s_run = sp.Symbol("s", positive=True)  # running length inside the element; L is the element length
H_steer_P = H_P.subs({h: 0, k: 0, ks: 0}) - (thx * x_ + thy * y_) / L
H_steer_scaled = H_steer_P.subs({x_: eps * x_, px: eps * px, y_: eps * y_, py: eps * py}, simultaneous=True)
H_steer_series = sp.expand(sp.series(H_steer_scaled, eps, 0, 3).removeO())
assert sp.simplify(H_steer_series.coeff(eps, 1) + (thx * x_ + thy * y_) / L) == 0
assert sp.simplify(H_steer_series.coeff(eps, 2) - (px**2 + py**2) / (2 * P)) == 0
H_steer_T = sum(H_steer_series.coeff(eps, order) for order in range(3))
eom_steer = [sp.diff(H_steer_T, px), -sp.diff(H_steer_T, x_), sp.diff(H_steer_T, py), -sp.diff(H_steer_T, y_)]
assert [sp.simplify(a - b) for a, b in zip(eom_steer, [px / P, thx / L, py / P, thy / L])] == [0, 0, 0, 0]

x_steer_s = x0 + s_run * px0 / P + thx * s_run**2 / (2 * P * L)
px_steer_s = px0 + thx * s_run / L
y_steer_s = y0 + s_run * py0 / P + thy * s_run**2 / (2 * P * L)
py_steer_s = py0 + thy * s_run / L
assert sp.simplify(sp.diff(x_steer_s, s_run) - px_steer_s / P) == 0
assert sp.simplify(sp.diff(y_steer_s, s_run) - py_steer_s / P) == 0
assert sp.simplify(sp.diff(px_steer_s, s_run) - thx / L) == 0
assert sp.simplify(sp.diff(py_steer_s, s_run) - thy / L) == 0
x_steer, px_steer, y_steer, py_steer = (e.subs(s_run, L) for e in (x_steer_s, px_steer_s, y_steer_s, py_steer_s))
z_steer = z0 + L * (1 - P_delta)
# Drift L/2, kick, drift L/2 gives the same map.
x_composed = x0 + (L / 2) * px0 / P + (L / 2) * (px0 + thx) / P
assert sp.simplify(x_composed - x_steer) == 0

# %% [markdown]
# ## 10. Offset quadrupole magnet
#
# A quadrupole magnet ($h = 0$, $k = g^2 > 0$) whose center is displaced by $(\Delta_x, \Delta_y)$ has the potential
# $\tfrac{1}{2}k\,[(x - \Delta_x)^2 - (y - \Delta_y)^2]$. Up to a constant it adds the linear term
# $H^{(1)} = -k\,(\Delta_x x - \Delta_y y)$, and the EOM are those of the quadrupole magnet in the shifted variables
# $(x - \Delta_x,\ y - \Delta_y)$:
#
# $$
# x' = \frac{p_x}{P}, \quad p_x' = -k\,(x - \Delta_x), \quad y' = \frac{p_y}{P}, \quad p_y' = k\,(y - \Delta_y),
# \quad z' = 1 - P_\delta .
# $$
#
# With $\omega = g/\sqrt{P}$ the solution is the quadrupole map applied to $\mathbf{u}_T - \mathbf{c}$,
# $\mathbf{c} = (\Delta_x, 0, \Delta_y, 0)^\mathsf{T}$, plus $\mathbf{c}$:
# $\mathbf{u}_T(L) = \mathbf{M}_T\,\mathbf{u}_T(0) + (\mathbf{I} - \mathbf{M}_T)\,\mathbf{c}$.

# %%
dlx, dly = sp.symbols("Delta_x Delta_y", real=True)
H_off_P = -R_P + d + k * ((x_ - dlx)**2 - (y_ - dly)**2) / 2
H_off_scaled = H_off_P.subs({x_: eps * x_, px: eps * px, y_: eps * y_, py: eps * py}, simultaneous=True)
H_off_series = sp.expand(sp.series(H_off_scaled, eps, 0, 3).removeO())
assert sp.simplify(H_off_series.coeff(eps, 0) - (-P + d + k * (dlx**2 - dly**2) / 2)) == 0
assert sp.simplify(H_off_series.coeff(eps, 1) + k * (dlx * x_ - dly * y_)) == 0
assert sp.simplify(H_off_series.coeff(eps, 2) - ((px**2 + py**2) / (2 * P) + k * (x_**2 - y_**2) / 2)) == 0
H_off_T = H_off_series.coeff(eps, 0) + H_off_series.coeff(eps, 1) + H_off_series.coeff(eps, 2)
eom_off = [sp.diff(H_off_T, px), -sp.diff(H_off_T, x_), sp.diff(H_off_T, py), -sp.diff(H_off_T, y_)]
eom_off_text = [px / P, -k * (x_ - dlx), py / P, k * (y_ - dly)]
assert [sp.simplify(a - b) for a, b in zip(eom_off, eom_off_text)] == [0, 0, 0, 0]

M_off_T = sp.diag(trig_block_P(g / sp.sqrt(P), g), hyp_block_P(g / sp.sqrt(P), g))  # (x, p_x) and (y, p_y) blocks
c_vec = sp.Matrix([dlx, 0, dly, 0])
u_T0_off = sp.Matrix([x0, px0, y0, py0])
off_T = M_off_T * u_T0_off + (sp.eye(4) - M_off_T) * c_vec
x_off, px_off, y_off, py_off = off_T
# EOM check on the closed form (running length L): x' = p_x / P, p_x' = -g^2 (x - Delta_x), and so on.
assert sp.simplify(sp.diff(x_off, L) - px_off / P) == 0
assert sp.simplify(sp.diff(px_off, L) + g**2 * (x_off - dlx)) == 0
assert sp.simplify(sp.diff(y_off, L) - py_off / P) == 0
assert sp.simplify(sp.diff(py_off, L) - g**2 * (y_off - dly)) == 0
assert off_T.subs(L, 0) == u_T0_off
z_off = z0 + L * (1 - P_delta)
display(sp.simplify((sp.eye(4) - M_off_T) * c_vec))

# %% [markdown]
# ## 11. Reduction to the matrices of Memo 2026-002 at first order in $\delta$
#
# The Jacobian of the map at the origin with respect to $(x_0, p_{x0}, y_0, p_{y0}, z_0, \delta)$ must reproduce the
# standard transfer matrices of [2026-002]. The $\delta$ column comes from the $\delta$ dependence of the
# inhomogeneous terms.

# %%
def substitute_P(expr: sp.Expr) -> sp.Expr:
    """Replace the symbols P and P_delta by their expressions in delta."""
    return sp.sympify(expr).subs({P: P_of_d, P_dl: P_delta})


def jacobian_at_origin(outputs: list) -> sp.Matrix:
    """Jacobian of (x, p_x, y, p_y, z, delta) at the origin of the entrance variables."""
    out = [substitute_P(expr) for expr in outputs] + [d]
    jac = sp.Matrix(out).jacobian(entrance).subs({x0: 0, px0: 0, y0: 0, py0: 0, z0: 0, d: 0})
    return jac.applyfunc(sp.simplify)


theta = h * L
rho = 1 / h
gamma_inv2 = 1 - beta0**2
M_std_drift = sp.Matrix([
    [1, L, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, L, 0, 0], [0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, L * gamma_inv2], [0, 0, 0, 0, 0, 1]])
R56_bend = L * gamma_inv2 - rho * (theta - sp.sin(theta))
M_std_bend = sp.Matrix([
    [sp.cos(theta), rho * sp.sin(theta), 0, 0, 0, rho * (1 - sp.cos(theta))],
    [-sp.sin(theta) / rho, sp.cos(theta), 0, 0, 0, sp.sin(theta)],
    [0, 0, 1, L, 0, 0], [0, 0, 0, 1, 0, 0],
    [-sp.sin(theta), -rho * (1 - sp.cos(theta)), 0, 0, 1, R56_bend], [0, 0, 0, 0, 0, 1]])
M_std_quad = sp.Matrix([
    [sp.cos(g * L), sp.sin(g * L) / g, 0, 0, 0, 0], [-g * sp.sin(g * L), sp.cos(g * L), 0, 0, 0, 0],
    [0, 0, sp.cosh(g * L), sp.sinh(g * L) / g, 0, 0], [0, 0, g * sp.sinh(g * L), sp.cosh(g * L), 0, 0],
    [0, 0, 0, 0, 1, L * gamma_inv2], [0, 0, 0, 0, 0, 1]])

J_drift = jacobian_at_origin([x_drift, px0, y_drift, py0, z_drift])
J_bend = jacobian_at_origin([x_bend, px_bend, y_drift, py0, z_bend])
J_quad = jacobian_at_origin([x_quad, px_quad, y_quad, py_quad, z_quad])
# Skew quadrupole magnet: the matrix of [2026-002, Sec. 7] built from the standard blocks T and H.
T_std = sp.Matrix([[sp.cos(g_s * L), sp.sin(g_s * L) / g_s], [-g_s * sp.sin(g_s * L), sp.cos(g_s * L)]])
H_std = sp.Matrix([[sp.cosh(g_s * L), sp.sinh(g_s * L) / g_s], [g_s * sp.sinh(g_s * L), sp.cosh(g_s * L)]])
M_std_skew = sp.diag(sp.Matrix(sp.BlockMatrix([[(T_std + H_std) / 2, (T_std - H_std) / 2],
                                               [(T_std - H_std) / 2, (T_std + H_std) / 2]]).as_explicit()),
                     sp.Matrix([[1, L * gamma_inv2], [0, 1]]))
u_T0 = sp.Matrix([x0, px0, y0, py0])
skew_out = list(M_skew_T * u_T0) + [z0 + L * (1 - P_delta)]
J_skew = jacobian_at_origin(skew_out)
for name, jac, std in (("drift", J_drift, M_std_drift), ("bend", J_bend, M_std_bend), ("quad", J_quad, M_std_quad),
                       ("skew", J_skew, M_std_skew)):
    difference = (jac - std).applyfunc(lambda e: sp.simplify(sp.expand_trig(e)))
    assert difference == sp.zeros(6, 6), (name, difference)
    print(f"{name:5s}: Jacobian at the origin equals the matrix of Memo 2026-002")

# Offset quadrupole magnet: at delta = 0 the map is M_quad u + (I - M_quad) c of [2026-002, Sec. 9]. The delta column
# of the origin does not vanish, because the shift (I - M_T) c depends on delta through omega and P.
std_quad_T = sp.diag(trig_block_P(g, g).subs(P, 1), hyp_block_P(g, g).subs(P, 1))
off_outputs = [x_off, px_off, y_off, py_off, z_off]
off_at_zero = sp.Matrix([substitute_P(e) for e in off_outputs]).subs(d, 0)
off_std = sp.Matrix(list(std_quad_T * u_T0_off + (sp.eye(4) - std_quad_T) * c_vec) + [z0])
assert (off_at_zero - off_std).applyfunc(lambda e: sp.simplify(sp.expand_trig(e))) == sp.zeros(5, 1)
off_d_column = sp.Matrix([sp.diff(substitute_P(e), d) for e in off_outputs]).subs(
    {d: 0, x0: 0, px0: 0, y0: 0, py0: 0, z0: 0}).applyfunc(sp.simplify)
display(off_d_column.T)
assert sp.simplify(off_d_column[0] + dlx * g * L * sp.sin(g * L) / 2) == 0
assert sp.simplify(off_d_column[1] - dlx * g * (sp.sin(g * L) - g * L * sp.cos(g * L)) / 2) == 0

# Steering magnet: at delta = 0 the map is M_drift u + m of [2026-002, Sec. 8]. The delta column differs: the angle
# kick is theta / P, so dx/d(delta) = -theta_x L / 2 and dp_x/d(delta) = 0 at the origin.
steer_out = [x_steer, px_steer, y_steer, py_steer, z_steer]
m_std = sp.Matrix([thx * L / 2, thx, thy * L / 2, thy, 0, 0])
steer_at_zero = sp.Matrix([substitute_P(e) for e in steer_out] + [d]).subs(d, 0)
assert (steer_at_zero - (M_std_drift * sp.Matrix([x0, px0, y0, py0, z0, 0]) + m_std)).applyfunc(sp.simplify) == sp.zeros(6, 1)
steer_d_column = sp.Matrix([sp.diff(substitute_P(e), d) for e in steer_out]).subs(d, 0).applyfunc(sp.simplify)
display(steer_d_column.T)
expected_column = sp.Matrix([-L * (px0 + thx / 2), 0, -L * (py0 + thy / 2), 0, L * gamma_inv2])
assert (steer_d_column - expected_column).applyfunc(sp.simplify) == sp.zeros(5, 1)

# %% [markdown]
# ## 12. Comparison with the exact EOM
#
# For a fixed $\delta$ and a small transverse entrance vector of amplitude $a$, integrate the exact EOM numerically
# and compare it with (a) the maps of this memo and (b) the standard linear map of [2026-002] at the same $\delta$.
# Expected behavior:
# - drift and quadrupole: the error of (a) is of third order in $a$ and independent of $\delta$, whereas (b) has
#   an error proportional to $\delta\,a$;
# - sector dipole: the dispersive orbit is displaced by $x_c \sim \delta$, and the dropped cubic term
#   $h\,x\,(p_x^2 + p_y^2)/(2P)$ gives an error of order $\delta^2$ that remains for $a \to 0$.

# %%
exact_func = sp.lambdify([*state, h, k, ks, beta0], rhs_exact, "numpy")


def integrate_exact(u_start: np.ndarray, h_num: float, k_num: float, length: float) -> np.ndarray:
    """Integrate the exact EOM (all six variables) over `length`."""
    def rhs(_s: float, u: np.ndarray) -> list:
        return exact_func(*u, h_num, k_num, 0.0, BETA0_NUM)

    sol = solve_ivp(rhs, (0.0, length), u_start, rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    return sol.y[:, -1]


def standard_map(u_start: np.ndarray, M_std: sp.Matrix, params: dict) -> np.ndarray:
    """Apply the standard matrix of Memo 2026-002 (linear in all six variables)."""
    return np.array(M_std.subs(params).evalf(), dtype=float) @ u_start


def new_map(outputs: list, params: dict, u_start: np.ndarray) -> np.ndarray:
    """Evaluate the closed-form map of this memo (x, p_x, y, p_y, z) at the entrance vector."""
    values = {**params, x0: u_start[0], px0: u_start[1], y0: u_start[2], py0: u_start[3], z0: u_start[4],
              d: u_start[5]}
    return np.array([float(sp.N(substitute_P(expr).subs(values))) for expr in outputs])


cases = {
    "drift": dict(h=0.0, k=0.0, length=2.0, outputs=[x_drift, px0, y_drift, py0, z_drift], M_std=M_std_drift),
    "quad": dict(h=0.0, k=2.0, length=0.5, outputs=[x_quad, px_quad, y_quad, py_quad, z_quad], M_std=M_std_quad),
    "bend": dict(h=1.0, k=0.0, length=0.5, outputs=[x_bend, px_bend, y_drift, py0, z_bend], M_std=M_std_bend),
}
errors = {}
for name, case in cases.items():
    params = {beta0: BETA0_NUM, L: case["length"]}
    if name == "bend":
        params[h] = case["h"]
    if name == "quad":
        params[g] = np.sqrt(case["k"])
    for delta in DELTAS:
        for amplitude in AMPLITUDES:
            u_start = np.r_[amplitude * DIRECTION, 0.0, delta]
            exact = integrate_exact(u_start, case["h"], case["k"], case["length"])
            ours = new_map(case["outputs"], params, u_start)
            std = standard_map(u_start, case["M_std"], params)
            err_new = np.max(np.abs(exact[:4] - ours[:4]))
            err_std = np.max(np.abs(exact[:4] - std[:4]))
            errors[(name, delta, amplitude)] = (err_new, err_std)
            print(f"{name:5s} delta={delta:.0e} a={amplitude:.0e}  |exact - new| = {err_new:.2e}"
                  f"  |exact - standard| = {err_std:.2e}")

# %%
# Drift and quadrupole: third order in the amplitude, independent of delta; much better than the standard map.
CUBIC_TOL = 1.0e-8
IMPROVEMENT = 100.0
IMPROVEMENT_EL = 20.0  # smaller factor for the skew quadrupole and steering magnets
for name in ("drift", "quad"):
    for delta in DELTAS:
        err_new, err_std = errors[(name, delta, AMPLITUDES[1])]
        assert err_new < CUBIC_TOL, (name, delta, err_new)
        assert err_std > IMPROVEMENT * err_new, (name, delta, err_new, err_std)
# Sector dipole: the error for a -> 0 is of order delta^2 and smaller than that of the standard map.
for delta in DELTAS:
    err_new, err_std = errors[("bend", delta, AMPLITUDES[0])]
    assert err_new < err_std, (delta, err_new, err_std)
ratio = errors[("bend", DELTAS[2], AMPLITUDES[0])][0] / errors[("bend", DELTAS[1], AMPLITUDES[0])][0]
expected_ratio = (DELTAS[2] / DELTAS[1]) ** 2
print(f"bend error ratio for delta {DELTAS[2]:.0e} / {DELTAS[1]:.0e}: {ratio:.2f} (delta^2 scaling: {expected_ratio:.1f})")
assert 0.6 * expected_ratio < ratio < 1.4 * expected_ratio

# %% [markdown]
# ### Origin of the $\delta^2$ error of the sector dipole magnet
#
# Add the cubic term $h\,x\,(p_x^2 + p_y^2)/(2P)$ of the expansion of $H$ to $H_T$. It comes from the metric factor
# $1 + hx$ and is of second order in the transverse variables, but along the dispersive orbit
# ($x \sim \delta$, $p_x \sim \delta$) it contributes at order $\delta^2$ to the transverse motion.

# %%
H_cubic_P = H_T_P.subs(ks, 0) + h * x_ * (px**2 + py**2) / (2 * P)
rhs_cubic = [sp.diff(H_cubic_P, px), -sp.diff(H_cubic_P, x_), sp.diff(H_cubic_P, py), -sp.diff(H_cubic_P, y_)]
cubic_func = sp.lambdify([x_, px, y_, py, P, h, k], rhs_cubic, "numpy")
P_func = sp.lambdify([d, beta0], P_of_d, "numpy")


def integrate_cubic(u_start: np.ndarray, delta: float, h_num: float, length: float) -> np.ndarray:
    """Integrate the EOM of H_T plus the cubic metric term for a sector dipole magnet (k = 0)."""
    p_num = float(P_func(delta, BETA0_NUM))

    def rhs(_s: float, u: np.ndarray) -> list:
        return cubic_func(*u, p_num, h_num, 0.0)

    sol = solve_ivp(rhs, (0.0, length), u_start, rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    return sol.y[:, -1]


errors_cubic = {}
for delta in DELTAS:
    u_start = np.r_[AMPLITUDES[0] * DIRECTION, 0.0, delta]
    exact = integrate_exact(u_start, cases["bend"]["h"], 0.0, cases["bend"]["length"])
    cubic = integrate_cubic(u_start[:4], delta, cases["bend"]["h"], cases["bend"]["length"])
    errors_cubic[delta] = np.max(np.abs(exact[:4] - cubic))
    print(f"bend delta={delta:.0e} a={AMPLITUDES[0]:.0e}  |exact - (H_T + cubic term)| = {errors_cubic[delta]:.2e}"
          f"  (without the term: {errors[('bend', delta, AMPLITUDES[0])][0]:.2e})")
    assert errors_cubic[delta] < 0.02 * errors[("bend", delta, AMPLITUDES[0])][0]
ratio_cubic = errors_cubic[DELTAS[2]] / errors_cubic[DELTAS[1]]
expected_cubic = (DELTAS[2] / DELTAS[1]) ** 3
print(f"error ratio with the cubic term: {ratio_cubic:.1f} (delta^3 scaling: {expected_cubic:.1f})")
assert 0.5 * expected_cubic < ratio_cubic < 1.5 * expected_cubic

# %% [markdown]
# ### Sector dipole magnet: expansion about the equilibrium orbit
#
# The map of the equilibrium-orbit expansion is compared with the exact EOM (a) for an entrance vector close to the
# equilibrium orbit, $(x_0, p_{x0}) = (x_\mathrm{eq}, 0) + a\,(\ldots)$, and (b) for an entrance vector on the reference
# orbit, $a\,(\ldots)$, which is the situation at the entrance of a bend. In (a) the error is of second order in $a$ and
# independent of $\delta$. In (b) the distance to the equilibrium orbit is $x_\mathrm{eq} \approx \delta/h$, so the second-order
# terms in $\xi$ give an error of order $\delta^2$ again.

# %%
bend_outputs_eq = [x_beq, px_beq, y_beq, py0, z_beq]
errors_eq = {}
for delta in DELTAS:
    x_eq_num = float(sp.N(((P_of_d - 1) / h).subs({d: delta, beta0: BETA0_NUM, h: cases["bend"]["h"]})))
    for label, offset_vec in (("equilibrium", np.array([x_eq_num, 0.0, 0.0, 0.0])), ("reference", np.zeros(4))):
        for amplitude in AMPLITUDES:
            u_start = np.r_[offset_vec + amplitude * DIRECTION, 0.0, delta]
            exact = integrate_exact(u_start, cases["bend"]["h"], 0.0, cases["bend"]["length"])
            params_b = {beta0: BETA0_NUM, L: cases["bend"]["length"], h: cases["bend"]["h"]}
            ours_eq = new_map(bend_outputs_eq, params_b, u_start)
            ours_origin = new_map(cases["bend"]["outputs"], params_b, u_start)
            err_eq = np.max(np.abs(exact[:4] - ours_eq[:4]))
            err_origin = np.max(np.abs(exact[:4] - ours_origin[:4]))
            errors_eq[(label, delta, amplitude)] = (err_eq, err_origin)
            print(f"start near {label:11s} delta={delta:.0e} a={amplitude:.0e}  equilibrium-orbit map {err_eq:.2e}"
                  f"  origin map {err_origin:.2e}")
NEAR_EQ_TOL = 1.0e-11
for delta in DELTAS:
    assert errors_eq[("equilibrium", delta, AMPLITUDES[0])][0] < NEAR_EQ_TOL
    ratio_a = errors_eq[("equilibrium", delta, AMPLITUDES[1])][0] / errors_eq[("equilibrium", delta, AMPLITUDES[0])][0]
    assert 0.1 * (AMPLITUDES[1] / AMPLITUDES[0]) ** 2 < ratio_a < 10 * (AMPLITUDES[1] / AMPLITUDES[0]) ** 2
ref_ratio = errors_eq[("reference", DELTAS[2], AMPLITUDES[0])][0] / errors_eq[("reference", DELTAS[1], AMPLITUDES[0])][0]
print(f"reference-orbit start: error ratio delta 3e-2 / 1e-2 = {ref_ratio:.1f} (delta^2 scaling: 9.0)")
assert 6.0 < ref_ratio < 12.0

# %% [markdown]
# ### Skew quadrupole and steering magnets
#
# Same comparison for the skew quadrupole magnet ($\grave{k} = 2$, $L = 0.5$) and the steering magnet
# ($L = 0.5$, $\theta_x = 10^{-3}$, $\theta_y = -5\times 10^{-4}$) at $a = 10^{-3}$. The reference for the steering
# magnet is the standard map $\mathbf{M}_\mathrm{drift}\,\mathbf{u} + \mathbf{m}$ of [2026-002, Sec. 8].

# %%
SKEW_NUM = 2.0
L_ELEMENT = 0.5
THETA_X_NUM = 1.0e-3
THETA_Y_NUM = -5.0e-4
OFFSET_X_NUM = 2.0e-3
OFFSET_Y_NUM = -1.0e-3
K_OFFSET_NUM = 2.0
AMPLITUDE_EL = AMPLITUDES[1]

H_skew_exact = H_skew_P.subs(P, P_of_d)
rhs_skew = [sp.diff(H_skew_exact, px), -sp.diff(H_skew_exact, x_), sp.diff(H_skew_exact, py),
            -sp.diff(H_skew_exact, y_), sp.diff(H_skew_exact, d), -sp.diff(H_skew_exact, z_s)]
skew_exact_func = sp.lambdify([*state, ks, beta0], rhs_skew, "numpy")
H_off_exact = H_off_P.subs(P, P_of_d)
rhs_off = [sp.diff(H_off_exact, px), -sp.diff(H_off_exact, x_), sp.diff(H_off_exact, py),
           -sp.diff(H_off_exact, y_), sp.diff(H_off_exact, d), -sp.diff(H_off_exact, z_s)]
off_exact_func = sp.lambdify([*state, k, dlx, dly, beta0], rhs_off, "numpy")
H_steer_exact = H_steer_P.subs(P, P_of_d)
rhs_steer = [sp.diff(H_steer_exact, px), -sp.diff(H_steer_exact, x_), sp.diff(H_steer_exact, py),
             -sp.diff(H_steer_exact, y_), sp.diff(H_steer_exact, d), -sp.diff(H_steer_exact, z_s)]
steer_exact_func = sp.lambdify([*state, thx, thy, L, beta0], rhs_steer, "numpy")


def integrate_with(func, args: tuple, u_start: np.ndarray, length: float) -> np.ndarray:
    """Integrate a lambdified exact EOM func(*u, *args) over `length`."""
    sol = solve_ivp(lambda _s, u: func(*u, *args), (0.0, length), u_start, rtol=ODE_RTOL, atol=ODE_ATOL,
                    method="DOP853")
    return sol.y[:, -1]


m_std_num = sp.Matrix([thx * L / 2, thx, thy * L / 2, thy, 0, 0])
skew_outputs = list(M_skew_T * u_T0) + [z0 + L * (1 - P_delta)]
steer_outputs = [x_steer, px_steer, y_steer, py_steer, z_steer]
c_vec_6 = sp.Matrix([dlx, 0, dly, 0, 0, 0])
quad_params_off = {g: np.sqrt(K_OFFSET_NUM), beta0: BETA0_NUM, L: L_ELEMENT, dlx: OFFSET_X_NUM, dly: OFFSET_Y_NUM}
element_checks = {
    "skew": dict(func=skew_exact_func, args=(SKEW_NUM, BETA0_NUM), outputs=skew_outputs,
                 params={g_s: np.sqrt(SKEW_NUM), beta0: BETA0_NUM, L: L_ELEMENT}, M_std=M_std_skew, offset=None),
    "offq": dict(func=off_exact_func, args=(K_OFFSET_NUM, OFFSET_X_NUM, OFFSET_Y_NUM, BETA0_NUM),
                 outputs=off_outputs, params=quad_params_off, M_std=M_std_quad,
                 offset=(sp.eye(6) - M_std_quad) * c_vec_6),
    "steer": dict(func=steer_exact_func, args=(THETA_X_NUM, THETA_Y_NUM, L_ELEMENT, BETA0_NUM),
                  outputs=steer_outputs, params={thx: THETA_X_NUM, thy: THETA_Y_NUM, beta0: BETA0_NUM, L: L_ELEMENT},
                  M_std=M_std_drift, offset=m_std_num),
}
for name, check in element_checks.items():
    for delta in DELTAS:
        u_start = np.r_[AMPLITUDE_EL * DIRECTION, 0.0, delta]
        exact = integrate_with(check["func"], check["args"], u_start, L_ELEMENT)
        ours = new_map(check["outputs"], check["params"], u_start)
        std = standard_map(u_start, check["M_std"], check["params"])
        if check["offset"] is not None:
            std = std + np.array(check["offset"].subs(check["params"]).evalf(), dtype=float).flatten()
        err_new = np.max(np.abs(exact[:4] - ours[:4]))
        err_std = np.max(np.abs(exact[:4] - std[:4]))
        errors[(name, delta, AMPLITUDE_EL)] = (err_new, err_std)
        print(f"{name:5s} delta={delta:.0e} a={AMPLITUDE_EL:.0e}  |exact - new| = {err_new:.2e}"
              f"  |exact - standard| = {err_std:.2e}")
        assert err_new < CUBIC_TOL, (name, delta, err_new)
        assert err_std > IMPROVEMENT_EL * err_new, (name, delta, err_new, err_std)

# %% [markdown]
# ### Path length: the dropped quadratic term
#
# The drift is exactly solvable. With $R_0 = \sqrt{P^2 - p_{x0}^2 - p_{y0}^2}$ the exact result of
# [2026-001, Sec. 11] is $z(L) = z_0 + L\,(1 - (1 + \beta_0^2\delta)/R_0)$. Expanding in the transverse momenta,
#
# $$
# z(L) = z_0 + L\Big[1 - P_\delta - \frac{P_\delta}{2P^2}\,(p_{x0}^2 + p_{y0}^2)\Big] + \mathcal{O}(p^4),
# $$
#
# so the linear map drops exactly the quadratic term, and keeping it restores the exact result up to fourth order.

# %%
px_s, py_s = sp.symbols("p_xs p_ys", real=True)
R0 = sp.sqrt(P_of_d**2 - px_s**2 - py_s**2)
z_drift_exact = L * (1 - (1 + beta0**2 * d) / R0)
z_drift_quad = L * (1 - P_delta - P_delta / (2 * P_of_d**2) * (px_s**2 + py_s**2))
series_exact = sp.series(z_drift_exact.subs({px_s: eps * px_s, py_s: eps * py_s}, simultaneous=True), eps, 0, 4).removeO()
assert_zero(series_exact.subs(eps, 1) - z_drift_quad, {L: 1, beta0: sp.Rational(9, 10), d: sp.Rational(1, 50),
                                                        px_s: sp.Rational(1, 3), py_s: sp.Rational(-1, 5)})
amplitude = AMPLITUDES[1]
delta = DELTAS[1]
u_start = np.r_[amplitude * DIRECTION, 0.0, delta]
exact = integrate_exact(u_start, 0.0, 0.0, cases["drift"]["length"])
z_lin = new_map(cases["drift"]["outputs"], {h: 1, beta0: BETA0_NUM, L: cases["drift"]["length"]}, u_start)[4]
p2 = u_start[1] ** 2 + u_start[3] ** 2
z_with_quad = z_lin - cases["drift"]["length"] * float(sp.N(P_delta.subs({beta0: BETA0_NUM, d: delta}))) \
    / (2 * float(sp.N(P_of_d.subs({beta0: BETA0_NUM, d: delta}))) ** 2) * p2
print(f"drift z: |exact - linear| = {abs(exact[4] - z_lin):.2e}, |exact - linear + quadratic| = {abs(exact[4] - z_with_quad):.2e}")
assert abs(exact[4] - z_with_quad) < 1.0e-3 * abs(exact[4] - z_lin)

# %% [markdown]
# ## 13. Summary
#
# 1. Treating $\delta$ as a parameter, $H^{(1)} = h\,(1 - P)\,x$ does not vanish and gives the inhomogeneous term
#    $h\,(P - 1)$ of $p_x'$. All equations are linear in $(x, p_x, y, p_y)$ and exact in $\delta$.
# 2. The focusing strengths are divided by $P$: $\omega^2 = (h^2 + k)/P$, and the angle $x' = p_x/P$.
# 3. Drift and quadrupole are exact in $\delta$ to first order in the transverse variables. The sector dipole magnet has
#    an error of order $\delta^2$ because the dispersive orbit is not small compared with the dropped terms.
# 4. At first order in $\delta$ the Jacobian at the origin reproduces the matrices of Memo 2026-002.
# 5. The quadratic path-length term of $z'$ is dropped. It is of second order in the transverse variables.
# 6. The skew quadrupole magnet is the quadrupole magnet rotated by $45^\circ$ with the strength divided by $P$. The
#    steering magnet is a drift of $L/2$, a kick $\Delta p = \theta$ independent of $\delta$, and a drift of $L/2$,
#    with the angle kick $\theta/P$. Both are exact to first order in the transverse variables for any $\delta$.
