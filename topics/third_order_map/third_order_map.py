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
# - File: `topics/third_order_map/third_order_map.py`
# - Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
# - SPDX-License-Identifier: GPL-3.0-or-later
# - Licensed under GPL-3.0-or-later; see LICENSE. Provided WITHOUT ANY WARRANTY.

# %% [markdown]
# # Third-order transfer maps of a drift space, a sector dipole magnet, and a quadrupole magnet
#
# Memo 2026-007
#
# This memo derives the third-order transfer map ($U_{ijkl}$) of the three basic elements of [2026-002] from the
# equations of motion (EOM) expanded to third order in [2026-006]. The linear part is the transfer matrix of
# [2026-002] and the second-order part is the map of [2026-004]. The main question is the one left open in
# [2026-004, Sec. 7]: does the third-order part cancel the symplectic defect of the map truncated at second order?
#
# Scope:
# - Same assumptions and conventions as [2026-004]: static magnetic fields only, $\grave{k} = 0$, no sextupole or octupole, constant $h$ and $k$ in
#   each element, hard-edge model, sector dipole magnet with perpendicular end faces, canonical momenta normalized by
#   $P_0$, and no quadrupole curvature corrections.
# - Phase-space vector $\mathbf{u} = (x, p_x, y, p_y, z, \delta)^\mathsf{T}$.
#
# Every result is verified with sympy and numerically against the exact EOM.

# %%
import numpy as np
import sympy as sp
from IPython.display import display
from scipy.integrate import solve_ivp

L, s, ell = sp.symbols("L s l", positive=True)  # element length, integration variable, running length of w_2(l)
h = sp.Symbol("h", positive=True)
g = sp.Symbol("g", positive=True)  # g = sqrt(|k|) of a quadrupole
gamma0 = sp.Symbol("gamma_0", positive=True)
k_sym = sp.Symbol("k", real=True)
x_, px, y_, py, z_s, d = sp.symbols("x p_x y p_y z delta", real=True)
state = [x_, px, y_, py, z_s, d]
x0, px0, y0, py0, z0, d0 = sp.symbols("x_0 p_{x0} y_0 p_{y0} z_0 delta_0", real=True)
u0 = sp.Matrix([x0, px0, y0, py0, z0, d0])  # entrance vector
N_STATE = 6

# Numerical constants of the checks.
BETA0_NUM = 0.9
GAMMA0_NUM = float(1.0 / np.sqrt(1.0 - BETA0_NUM**2))
AMPLITUDE = 2.0e-3
ENTRANCE_DIRECTION = np.array([1.0, -0.7, 0.5, 0.3, 0.2, 0.8])  # generic direction of the entrance vector
ODE_RTOL = 1.0e-12
ODE_ATOL = 1.0e-16
RATIO_TOLERANCE = 0.15  # relative tolerance on the expected error ratios 4, 8, and 16
RESIDUAL_TOLERANCE = 1.0e-9
N_RANDOM_POINTS = 5
RNG_SEED = 20261203
RANDOM_LOW, RANDOM_HIGH = 0.2, 1.5  # range of the random positive parameters of the algebraic checks
RANDOM_U_SCALE = 1.0  # scale of the random entrance vector in the algebraic checks
LIMIT_SMALL, LIMIT_SMALLER = 1.0e-4, 1.0e-5  # small parameters of the numerical limits
LIMIT_RATIO = 0.2  # the error at the smaller parameter must drop below this fraction of the larger one

# %% [markdown]
# ## 2. Third-order solution of the equations of motion
#
# [2026-006] gives the EOM through third order, $\mathbf{u}' = \mathbf{A}\mathbf{u} + \mathbf{f}_2(\mathbf{u})
# + \mathbf{f}_3(\mathbf{u})$, where $\mathbf{f}_n$ is homogeneous of degree $n$ and follows from $H_{n+1}$:
#
# $$
# \mathbf{f}_n = \Big(\frac{\partial H_{n+1}}{\partial p_x},\ -\frac{\partial H_{n+1}}{\partial x},\
# \frac{\partial H_{n+1}}{\partial p_y},\ -\frac{\partial H_{n+1}}{\partial y},\
# \frac{\partial H_{n+1}}{\partial \delta},\ -\frac{\partial H_{n+1}}{\partial z}\Big).
# $$
#
# Write the solution as $\mathbf{u}(L) = \mathbf{M}(L)\,\mathbf{u}_0 + \mathbf{w}_2(L) + \mathbf{w}_3(L)$, with
# $\mathbf{w}_n$ homogeneous of degree $n$ in $\mathbf{u}_0$. The second-order part $\mathbf{w}_2$ is that of
# [2026-004, Sec. 2]. Insert the solution into the EOM and keep the terms of degree three. Expanding $\mathbf{f}_2$
# around the first-order solution, $\mathbf{f}_2(\mathbf{M}\mathbf{u}_0 + \mathbf{w}_2) = \mathbf{f}_2(\mathbf{M}\mathbf{u}_0)
# + D\mathbf{f}_2(\mathbf{M}\mathbf{u}_0)\,\mathbf{w}_2 + \dots$, gives
#
# $$
# \mathbf{w}_3' = \mathbf{A}\,\mathbf{w}_3 + D\mathbf{f}_2\big(\mathbf{M}(s)\,\mathbf{u}_0\big)\,\mathbf{w}_2(s)
# + \mathbf{f}_3\big(\mathbf{M}(s)\,\mathbf{u}_0\big), \qquad \mathbf{w}_3(0) = 0 .
# $$
#
# By Duhamel's formula,
#
# $$
# \mathbf{w}_3(L) = \int_0^L \mathbf{M}(L - s)\Big[D\mathbf{f}_2\big(\mathbf{M}(s)\mathbf{u}_0\big)\,\mathbf{w}_2(s)
# + \mathbf{f}_3\big(\mathbf{M}(s)\mathbf{u}_0\big)\Big]\,ds .
# $$
#
# The new ingredient with respect to [2026-004] is the first term in the bracket: the second-order deviation
# $\mathbf{w}_2(s)$ at the running length $s$ is carried by the derivative of $\mathbf{f}_2$. The third-order transfer
# map is defined by
#
# $$
# u_i(L) = \sum_j R_{ij}u_{0j} + \sum_{j \le k} T_{ijk}\,u_{0j}u_{0k} + \sum_{j \le k \le l} U_{ijkl}\,u_{0j}u_{0k}u_{0l},
# $$
#
# so that $U_{ijkl}$ is the coefficient of the monomial $u_{0j}u_{0k}u_{0l}$ in $w_{3,i}$.

# %%
p_sq = px**2 + py**2
H3 = (h * x_ - d) * (p_sq / 2 + d**2 / (2 * gamma0**2))
H4 = (p_sq + d**2 / gamma0**2) * (p_sq + (4 + 1 / gamma0**2) * d**2 - 4 * h * x_ * d) / 8


def hamilton_rhs(hamiltonian: sp.Expr) -> sp.Matrix:
    """Right-hand sides of Hamilton's equations for the pairs (x, p_x), (y, p_y), (z, delta)."""
    return sp.Matrix([sp.diff(hamiltonian, px), -sp.diff(hamiltonian, x_), sp.diff(hamiltonian, py),
                      -sp.diff(hamiltonian, y_), sp.diff(hamiltonian, d), -sp.diff(hamiltonian, z_s)])


f2_state = hamilton_rhs(H3)
f3_state = hamilton_rhs(H4)
Df2_state = f2_state.jacobian(state)
display(sp.Eq(sp.Symbol("f_3"), f3_state))

display(sp.Eq(sp.Symbol(r"w_3'"), sp.Symbol(r"A w_3 + Df_2(M u_0)\,w_2 + f_3(M u_0)")))
display(sp.Eq(sp.Symbol(r"w_3(L)"),
              sp.Integral(sp.Symbol(r"M(L-s)\,[Df_2(M(s) u_0)\,w_2(s) + f_3(M(s) u_0)]"), (s, 0, L))))


def integrate_monomials(integrand: sp.Matrix, length) -> sp.Matrix:
    """Integrate each monomial of u0 in a vector integrand over s in (0, length)."""
    result = sp.zeros(N_STATE, 1)
    for i in range(N_STATE):
        expanded = sp.expand(sp.expand(integrand[i]).rewrite(sp.exp))
        poly = sp.Poly(expanded, *u0)
        for monomial, coeff in poly.terms():
            integral = sp.integrate(sp.expand(coeff), (s, 0, length))
            integral = sp.simplify(sp.expand(integral).rewrite(sp.cos))
            result[i] += integral * sp.prod([u**p for u, p in zip(u0, monomial)])
    return result


def second_order_part(M_of, h_value, length) -> sp.Matrix:
    """Second-order part w_2(length) of [2026-004, Sec. 2] from Duhamel's formula."""
    f2_h = f2_state.subs(h, h_value)
    f2_s = f2_h.subs(dict(zip(state, M_of(s) * u0)), simultaneous=True)
    return integrate_monomials(M_of(length - s) * f2_s, length)


def third_order_part(M_of, h_value) -> tuple:
    """Return (w_2(l), w_3(L)): the second-order part as a function of l and the third-order part at L."""
    w2_of_l = second_order_part(M_of, h_value, ell)
    sub = dict(zip(state, M_of(s) * u0))
    df2_s = Df2_state.subs(h, h_value).subs(sub, simultaneous=True)
    f3_s = f3_state.subs(h, h_value).subs(sub, simultaneous=True)
    integrand = M_of(L - s) * (df2_s * w2_of_l.subs(ell, s) + f3_s)
    return w2_of_l, integrate_monomials(integrand, L)


def tensor_elements(w: sp.Matrix) -> dict:
    """Coefficients (1-based indices, ascending) of the monomials of the components w_i."""
    elements = {}
    for i in range(N_STATE):
        poly = sp.Poly(sp.expand(w[i]), *u0)
        for monomial, coeff in poly.terms():
            if coeff == 0:
                continue
            indices = tuple(j + 1 for j, power in enumerate(monomial) for _ in range(power))
            elements[(i + 1, *indices)] = coeff
    return elements


# %% [markdown]
# Linear transfer matrices of [2026-002] as functions of the running length (the same closed forms as
# [2026-004, Sec. 2]).

# %%
def M_drift(t):
    """Drift space, [2026-002, Sec. 4]."""
    return sp.Matrix([[1, t, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, t, 0, 0], [0, 0, 0, 1, 0, 0],
                      [0, 0, 0, 0, 1, t / gamma0**2], [0, 0, 0, 0, 0, 1]])


def M_bend(t):
    """Sector dipole magnet (k = 0), [2026-002, Sec. 5]."""
    th, rho = h * t, 1 / h
    return sp.Matrix([
        [sp.cos(th), rho * sp.sin(th), 0, 0, 0, rho * (1 - sp.cos(th))],
        [-sp.sin(th) / rho, sp.cos(th), 0, 0, 0, sp.sin(th)],
        [0, 0, 1, t, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [-sp.sin(th), -rho * (1 - sp.cos(th)), 0, 0, 1, t / gamma0**2 - rho * (th - sp.sin(th))],
        [0, 0, 0, 0, 0, 1],
    ])


def M_quad_focusing(t):
    """Quadrupole with k = g^2 > 0, [2026-002, Sec. 6]."""
    x_block = sp.Matrix([[sp.cos(g * t), sp.sin(g * t) / g], [-g * sp.sin(g * t), sp.cos(g * t)]])
    y_block = sp.Matrix([[sp.cosh(g * t), sp.sinh(g * t) / g], [g * sp.sinh(g * t), sp.cosh(g * t)]])
    return sp.diag(x_block, y_block, sp.Matrix([[1, t / gamma0**2], [0, 1]]))


def M_quad_defocusing(t):
    """Quadrupole with k = -g^2 < 0: the planes are exchanged."""
    x_block = sp.Matrix([[sp.cosh(g * t), sp.sinh(g * t) / g], [g * sp.sinh(g * t), sp.cosh(g * t)]])
    y_block = sp.Matrix([[sp.cos(g * t), sp.sin(g * t) / g], [-g * sp.sin(g * t), sp.cos(g * t)]])
    return sp.diag(x_block, y_block, sp.Matrix([[1, t / gamma0**2], [0, 1]]))


ELEMENTS = {
    # name: (M(l), h, k)
    "drift": (M_drift, 0, 0),
    "bend": (M_bend, h, 0),
    "quad k>0": (M_quad_focusing, 0, g**2),
    "quad k<0": (M_quad_defocusing, 0, -(g**2)),
}

# %% [markdown]
# ## 3. Drift space
#
# With $h = 0$ the first-order solution has constant $p_x$, $p_y$, $\delta$, and $\mathbf{f}_2$ depends only on
# these. Their second-order parts $\mathbf{w}_2$ vanish, so $D\mathbf{f}_2\,\mathbf{w}_2$ has no contribution and
# $\mathbf{w}_3 = L\,\mathbf{f}_3(\mathbf{u}_0)$ with $h = 0$:
#
# $$
# \begin{aligned}
# w_{3,1} &= L\,p_{x0}\Big[\frac{p_{x0}^2 + p_{y0}^2}{2} + \Big(1 + \frac{1}{2\gamma_0^2}\Big)\delta_0^2\Big], \qquad
# w_{3,3} = L\,p_{y0}\Big[\frac{p_{x0}^2 + p_{y0}^2}{2} + \Big(1 + \frac{1}{2\gamma_0^2}\Big)\delta_0^2\Big], \\
# w_{3,5} &= L\Big(1 + \frac{1}{2\gamma_0^2}\Big)\delta_0\,(p_{x0}^2 + p_{y0}^2)
#   + L\Big(\frac{2}{\gamma_0^2} + \frac{1}{2\gamma_0^4}\Big)\delta_0^3, \qquad
# w_{3,2} = w_{3,4} = w_{3,6} = 0 .
# \end{aligned}
# $$
#
# The first terms are the expansion of the exact drift $x(L) = x_0 + L\,p_{x0}/\sqrt{(1 + \delta_0)^2 - p_{x0}^2 -
# p_{y0}^2 - \dots}$ to third order.

# %%
w2_drift, w3_drift = third_order_part(M_drift, 0)
radial0 = (px0**2 + py0**2) / 2 + (1 + 1 / (2 * gamma0**2)) * d0**2
w3_drift_expected = sp.Matrix([
    L * px0 * radial0, 0, L * py0 * radial0, 0,
    L * (1 + 1 / (2 * gamma0**2)) * d0 * (px0**2 + py0**2) + L * (2 / gamma0**2 + 1 / (2 * gamma0**4)) * d0**3,
    0,
])
display(sp.Eq(sp.Symbol("w_{3,drift}"), w3_drift_expected))
assert sp.simplify(w3_drift - w3_drift_expected) == sp.zeros(N_STATE, 1)

# %% [markdown]
# ## 4. Sector dipole magnet
#
# For $h \neq 0$ and $k = 0$ the integrand of Duhamel's formula is a polynomial in $\sin hs$, $\cos hs$,
# $\sin h(L - s)$, and $\cos h(L - s)$, and in $s$ through $\mathbf{M}_{56}$, so the integrals are elementary. The full
# closed forms are lengthy, and the notebook displays them row by row below. Two rows are short. The vertical
# momentum has no third-order term, and the horizontal momentum has the single product
#
# $$
# w_{3,2} = \frac{\sin\theta}{2}\,\delta_0\Big(p_{x0}^2 + p_{y0}^2 + \frac{\delta_0^2}{\gamma_0^2}\Big),
# \qquad w_{3,4} = 0, \qquad \theta = hL .
# $$

# %%
w2_bend, w3_bend = third_order_part(M_bend, h)
for i, row in enumerate(w3_bend):
    display(sp.Eq(sp.Symbol(rf"w_{{3,{i + 1}}}^{{bend}}"), row))

theta_bend = h * L
w3_bend_px = sp.sin(theta_bend) / 2 * d0 * (px0**2 + py0**2 + d0**2 / gamma0**2)
display(sp.Eq(sp.Symbol(r"w_{3,2}^{bend}"), w3_bend_px))
assert sp.simplify(w3_bend[1] - w3_bend_px) == 0
assert sp.simplify(w3_bend[3]) == 0

# %% [markdown]
# ## 5. Quadrupole magnet
#
# With $h = 0$ and $k = g^2 > 0$, let $\varphi = gL$. The terms of $\mathbf{f}_2$ that remain are $x' \ni -\delta
# p_x$, $y' \ni -\delta p_y$, and those of $z'$, but the third-order terms are no longer only chromatic: the term
# $p_x(p_x^2 + p_y^2)/2$ of $\mathbf{f}_3$ acts on the betatron oscillation and produces terms such as $x_0^3$ and
# $x_0 y_0^2$ with $\sin 3\varphi$ and $\cosh 2\varphi$. For $k = -g^2 < 0$ the equations of the two planes are
# exchanged, so $\mathbf{w}_{3,k<0}(\mathbf{u}_0) = \mathbf{P}\,\mathbf{w}_{3,k>0}(\mathbf{P}\mathbf{u}_0)$ with the
# permutation $\mathbf{P}$ of $(x, p_x)$ and $(y, p_y)$.

# %%
w2_quad_f, w3_quad_f = third_order_part(M_quad_focusing, 0)
for i, row in enumerate(w3_quad_f):
    display(sp.Eq(sp.Symbol(rf"w_{{3,{i + 1}}}^{{quad}}"), row))

P_swap = sp.Matrix([[0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0], [1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]])
w2_quad_d_expected = P_swap * w2_quad_f.subs(dict(zip(u0, P_swap * u0)), simultaneous=True)
w3_quad_d_expected = P_swap * w3_quad_f.subs(dict(zip(u0, P_swap * u0)), simultaneous=True)
w2_quad_d, w3_quad_d = third_order_part(M_quad_defocusing, 0)

# %%
RESULTS = {
    "drift": (w2_drift.subs(ell, L), w3_drift),
    "bend": (w2_bend.subs(ell, L), w3_bend),
    "quad k>0": (w2_quad_f.subs(ell, L), w3_quad_f),
    "quad k<0": (w2_quad_d.subs(ell, L), w3_quad_d),
}
W2 = {name: pair[0] for name, pair in RESULTS.items()}
W3 = {name: pair[1] for name, pair in RESULTS.items()}
for name, w in W3.items():
    elements = tensor_elements(w)
    print(f"{name:9s}: {len(elements)} nonzero U_ijkl")
    rows = sorted({key[0] for key in elements})
    print("          rows with third-order terms:", rows)

# %% [markdown]
# ## 6. Checks
#
# 1. Plane exchange: the Duhamel result of the defocusing quadrupole equals $\mathbf{P}\,\mathbf{w}_3(\mathbf{P}
#    \mathbf{u}_0)$ of the focusing one.
# 2. The ODE $\mathbf{w}_3' = \mathbf{A}\mathbf{w}_3 + D\mathbf{f}_2(\mathbf{M}\mathbf{u}_0)\,\mathbf{w}_2 +
#    \mathbf{f}_3(\mathbf{M}\mathbf{u}_0)$ and $\mathbf{w}_3(0) = 0$, checked independently of the integration.
# 3. Composition: the map of $L_1 + L_2$ equals the map of $L_1$ followed by the map of $L_2$ through third order,
#    $\mathbf{w}_3(L_1 + L_2) = \mathbf{M}(L_2)\,\mathbf{w}_3(L_1) + D\mathbf{w}_{2,L_2}(\mathbf{M}(L_1)\mathbf{u}_0)\,
#    \mathbf{w}_2(L_1) + \mathbf{w}_{3,L_2}(\mathbf{M}(L_1)\mathbf{u}_0)$.
# 4. Limits: the bend tends to the drift space for $h \to 0$, the quadrupole for $g \to 0$, and the thin-lens limit
#    of the quadrupole has no third-order terms.
# 5. **Symplecticity order by order.** Let $\mathbf{D} = \partial\mathbf{u}(L)/\partial\mathbf{u}_0 = \mathbf{M} +
#    \mathbf{W}_2 + \mathbf{W}_3$ with $\mathbf{W}_n = \partial\mathbf{w}_n/\partial\mathbf{u}_0$ of degree $n - 1$.
#    The defect $\mathbf{D}^\mathsf{T}\mathbf{J}\mathbf{D} - \mathbf{J}$ has the parts
#    - degree 1: $\mathbf{M}^\mathsf{T}\mathbf{J}\mathbf{W}_2 + \mathbf{W}_2^\mathsf{T}\mathbf{J}\mathbf{M} = 0$
#      ([2026-004, Sec. 6]),
#    - degree 2: $\mathbf{M}^\mathsf{T}\mathbf{J}\mathbf{W}_3 + \mathbf{W}_3^\mathsf{T}\mathbf{J}\mathbf{M} +
#      \mathbf{W}_2^\mathsf{T}\mathbf{J}\mathbf{W}_2$, which must vanish: **the third-order part cancels the defect
#      of the second-order map**,
#    - degree 3: $\mathbf{W}_2^\mathsf{T}\mathbf{J}\mathbf{W}_3 + \mathbf{W}_3^\mathsf{T}\mathbf{J}\mathbf{W}_2$,
#      which does not vanish in general.
# 6. Numerical defect scaling: the defect of the second-order map scales as $a^2$ and that of the third-order map
#    as $a^3$.
# 7. Numerical comparison with the exact EOM: the errors of the linear, second-order, and third-order maps scale as
#    $a^2$, $a^3$, and $a^4$.

# %%
rng = np.random.default_rng(RNG_SEED)
U0_SET = set(u0)


def random_point(symbols: list) -> dict:
    """Random positive values for the parameters and random real values for the entrance vector."""
    values = {}
    for sym in symbols:
        if sym in U0_SET:
            values[sym] = RANDOM_U_SCALE * rng.uniform(-1.0, 1.0)
        else:
            values[sym] = rng.uniform(RANDOM_LOW, RANDOM_HIGH)
    return values


def max_residual(expr: sp.Matrix) -> float:
    """Largest absolute value of a matrix expression over random points."""
    symbols = sorted(expr.free_symbols, key=str)
    func = sp.lambdify(symbols, expr, "numpy")
    worst = 0.0
    for _ in range(N_RANDOM_POINTS):
        point = random_point(symbols)
        value = np.array(func(*[point[sym] for sym in symbols]), dtype=float)
        worst = max(worst, float(np.max(np.abs(value))))
    return worst


# Check 1: plane exchange.
residual = max_residual(w3_quad_d - w3_quad_d_expected)
print(f"plane exchange (k<0 versus k>0): {residual:.1e}")
assert residual < RESIDUAL_TOLERANCE

# %%
# Check 2: the third-order ODE and the initial condition.
def A_matrix(h_value, k_value) -> sp.Matrix:
    """Matrix A of [2026-002, Sec. 2]."""
    return sp.Matrix([
        [0, 1, 0, 0, 0, 0],
        [-(h_value**2 + k_value), 0, 0, 0, 0, h_value],
        [0, 0, 0, 1, 0, 0],
        [0, 0, k_value, 0, 0, 0],
        [-h_value, 0, 0, 0, 0, 1 / gamma0**2],
        [0, 0, 0, 0, 0, 0],
    ])


for name, (M_of, h_value, k_value) in ELEMENTS.items():
    sub = dict(zip(state, M_of(L) * u0))
    df2_el = Df2_state.subs(h, h_value).subs(sub, simultaneous=True)
    f3_el = f3_state.subs(h, h_value).subs(sub, simultaneous=True)
    w3 = W3[name]
    ode_residual = max_residual(sp.diff(w3, L) - A_matrix(h_value, k_value) * w3 - df2_el * W2[name] - f3_el)
    initial_residual = max_residual(w3.subs(L, 0))
    print(f"{name:9s} ODE residual: {ode_residual:.1e}, w_3(0): {initial_residual:.1e}")
    assert ode_residual < RESIDUAL_TOLERANCE and initial_residual < RESIDUAL_TOLERANCE

# %%
# Check 3: composition.
L1, L2 = sp.symbols("L_1 L_2", positive=True)
for name, (M_of, _h, _k) in ELEMENTS.items():
    w2, w3 = W2[name], W3[name]
    u_mid = dict(zip(u0, M_of(L1) * u0))
    dw2_second = w2.subs(L, L2).jacobian(u0).subs(u_mid, simultaneous=True)
    composed = M_of(L2) * w3.subs(L, L1) + dw2_second * w2.subs(L, L1) + w3.subs(L, L2).subs(u_mid, simultaneous=True)
    residual = max_residual(w3.subs(L, L1 + L2) - composed)
    print(f"{name:9s} composition: {residual:.1e}")
    assert residual < RESIDUAL_TOLERANCE

# %%
# Check 4: limits, evaluated numerically at two small parameters. The error must drop in proportion.
def max_third_order(w: sp.Matrix, params: dict, point: dict) -> float:
    """Largest absolute component of w at numeric parameters and a numeric entrance vector."""
    return float(np.max(np.abs(np.array(w.subs({**params, **point}).evalf(), dtype=float))))


limit_point = {sym: RANDOM_U_SCALE * rng.uniform(-1.0, 1.0) for sym in u0}
base = {gamma0: GAMMA0_NUM, L: 1.3}
drift_value = W3["drift"].subs({**base, **limit_point}).evalf()
for name, symbol in (("bend", h), ("quad k>0", g), ("quad k<0", g)):
    errors_limit = []
    for small in (LIMIT_SMALL, LIMIT_SMALLER):
        diff = W3[name].subs({**base, symbol: small, **limit_point}).evalf() - drift_value
        errors_limit.append(float(np.max(np.abs(np.array(diff, dtype=float)))))
    print(f"{name:9s} -> drift: error {errors_limit[0]:.2e} ({LIMIT_SMALL:.0e}), "
          f"{errors_limit[1]:.2e} ({LIMIT_SMALLER:.0e})")
    assert errors_limit[1] < LIMIT_RATIO * errors_limit[0]

# Thin-lens limit of the quadrupole: L -> 0 with kL = q fixed. The third-order terms vanish in proportion to L.
q_thin = 0.7
thin_values = []
for length in (LIMIT_SMALL, LIMIT_SMALLER):
    values = {gamma0: GAMMA0_NUM, L: length, g: float(np.sqrt(q_thin / length)), **limit_point}
    thin_values.append(max_third_order(W3["quad k>0"], {}, values))
print(f"thin lens: |w_3| = {thin_values[0]:.2e} (L={LIMIT_SMALL:.0e}), {thin_values[1]:.2e} (L={LIMIT_SMALLER:.0e})")
assert thin_values[1] < LIMIT_RATIO * thin_values[0]

# %%
# Check 5: symplecticity order by order.
J2 = sp.Matrix([[0, 1], [-1, 0]])
J_sym = sp.diag(J2, J2, J2)
J_sym_np = np.array(J_sym.tolist(), dtype=float)
defect_degree3 = {}
for name, (M_of, _h, _k) in ELEMENTS.items():
    M_L = M_of(L)
    Wa, Wb = W2[name].jacobian(u0), W3[name].jacobian(u0)
    degree1 = M_L.T * J_sym * Wa + Wa.T * J_sym * M_L
    degree2 = M_L.T * J_sym * Wb + Wb.T * J_sym * M_L + Wa.T * J_sym * Wa
    degree3 = Wa.T * J_sym * Wb + Wb.T * J_sym * Wa
    defect_degree3[name] = degree3
    r1, r2, r3 = max_residual(degree1), max_residual(degree2), max_residual(degree3)
    print(f"{name:9s} degree 1: {r1:.1e}, degree 2: {r2:.1e}, degree 3: {r3:.1e}")
    assert r1 < RESIDUAL_TOLERANCE
    assert r2 < RESIDUAL_TOLERANCE  # the third-order part cancels the defect W_2^T J W_2 of the second-order map
    # The second-order map alone has the defect W_2^T J W_2, nonzero for the bend and the quadrupole.
    if name != "drift":
        assert max_residual(Wa.T * J_sym * Wa) > 1.0e-6
        assert r3 > 1.0e-6
display(sp.Eq(sp.Symbol(r"M^T J W_3 + W_3^T J M + W_2^T J W_2"), sp.zeros(1, 1)))

# %%
# Check 6: numerical defect scaling of the truncated maps, from the Jacobian of the truncated polynomial maps.
NUMERIC_CASES = {
    # name: (h, k, g, length)
    "drift": (0.0, 0.0, 1.0, 1.3),
    "bend": (0.2, 0.0, 1.0, 1.5),
    "quad k>0": (0.0, 2.0, float(np.sqrt(2.0)), 0.4),
    "quad k<0": (0.0, -2.0, float(np.sqrt(2.0)), 0.4),
}
map_funcs = {}
for name, (M_of, _h, _k) in ELEMENTS.items():
    h_num, _k_num, g_num, length = NUMERIC_CASES[name]
    values = {h: h_num, g: g_num, gamma0: GAMMA0_NUM, L: length}
    M_num = np.array(M_of(L).subs(values).evalf(), dtype=float)
    map_funcs[name] = (
        M_num,
        sp.lambdify(list(u0), W2[name].subs(values), "numpy"),
        sp.lambdify(list(u0), W3[name].subs(values), "numpy"),
        sp.lambdify(list(u0), W2[name].subs(values).jacobian(u0), "numpy"),
        sp.lambdify(list(u0), W3[name].subs(values).jacobian(u0), "numpy"),
    )


def truncated_defect(name: str, amplitude: float, order: int) -> float:
    """Largest entry of D^T J D - J for the map truncated at the given order."""
    M_num, _w2, _w3, dw2, dw3 = map_funcs[name]
    u_start = amplitude * ENTRANCE_DIRECTION
    jac = M_num + np.array(dw2(*u_start), dtype=float)
    if order == 3:
        jac = jac + np.array(dw3(*u_start), dtype=float)
    return float(np.max(np.abs(jac.T @ J_sym_np @ jac - J_sym_np)))


for name in ("bend", "quad k>0", "quad k<0"):
    second_a, second_half = truncated_defect(name, AMPLITUDE, 2), truncated_defect(name, AMPLITUDE / 2, 2)
    third_a, third_half = truncated_defect(name, AMPLITUDE, 3), truncated_defect(name, AMPLITUDE / 2, 3)
    ratio_second, ratio_third = second_a / second_half, third_a / third_half
    print(f"{name:9s} defect: second-order map {second_a:.2e} (ratio {ratio_second:.2f}), "
          f"third-order map {third_a:.2e} (ratio {ratio_third:.2f})")
    assert abs(ratio_second - 4.0) < 4.0 * RATIO_TOLERANCE
    assert abs(ratio_third - 8.0) < 8.0 * RATIO_TOLERANCE
    assert third_a < second_a

# %%
# Check 7: comparison with the exact EOM. The exact Hamiltonian of [2026-001, Sec. 10] with the skew quadrupole coefficient set to zero.
R_exact = sp.sqrt(1 + 2 * d + (1 - 1 / gamma0**2) * d**2 - px**2 - py**2)
H_exact = -(1 + h * x_) * R_exact + d + h * (x_ + h * x_**2 / 2) + k_sym * (x_**2 - y_**2) / 2
rhs_exact = hamilton_rhs(H_exact)
rhs_exact_func = sp.lambdify([*state, h, k_sym, gamma0], list(rhs_exact), "numpy")


def map_errors(name: str, amplitude: float) -> tuple:
    """Max errors of the linear, second-order, and third-order maps with respect to the exact EOM."""
    h_num, k_num, _g_num, length = NUMERIC_CASES[name]
    u_start = amplitude * ENTRANCE_DIRECTION
    sol = solve_ivp(lambda _s, u: rhs_exact_func(*u, h_num, k_num, GAMMA0_NUM), (0.0, length), u_start,
                    rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    u_exact = sol.y[:, -1]
    M_num, w2_func, w3_func, _dw2, _dw3 = map_funcs[name]
    first = M_num @ u_start
    second = first + np.array(w2_func(*u_start), dtype=float).reshape(N_STATE)
    third = second + np.array(w3_func(*u_start), dtype=float).reshape(N_STATE)
    return tuple(float(np.max(np.abs(value - u_exact))) for value in (first, second, third))


EXPECTED_RATIOS = (4.0, 8.0, 16.0)
for name in NUMERIC_CASES:
    err_a, err_half = map_errors(name, AMPLITUDE), map_errors(name, AMPLITUDE / 2)
    ratios = [a / b for a, b in zip(err_a, err_half)]
    print(f"{name:9s} errors {err_a[0]:.2e}, {err_a[1]:.2e}, {err_a[2]:.2e}; "
          f"ratios {ratios[0]:.2f}, {ratios[1]:.2f}, {ratios[2]:.2f}")
    for ratio, expected in zip(ratios, EXPECTED_RATIOS):
        assert abs(ratio - expected) < expected * RATIO_TOLERANCE
    assert err_a[2] < err_a[1] < err_a[0]

# %% [markdown]
# ## 7. Summary and open points
#
# 1. The third-order part of the map is
#    $\mathbf{w}_3(L) = \int_0^L \mathbf{M}(L - s)\,[D\mathbf{f}_2(\mathbf{M}(s)\mathbf{u}_0)\,\mathbf{w}_2(s) +
#    \mathbf{f}_3(\mathbf{M}(s)\mathbf{u}_0)]\,ds$, and $U_{ijkl}$ is the coefficient of $u_{0j}u_{0k}u_{0l}$
#    ($j \le k \le l$) in $w_{3,i}$. The new term is $D\mathbf{f}_2\,\mathbf{w}_2$, which feeds the second-order
#    deviation back into the second-order EOM.
# 2. Drift space: $\mathbf{w}_3 = L\,\mathbf{f}_3(\mathbf{u}_0)$ with $h = 0$, the third-order expansion of the exact
#    drift.
# 3. Sector dipole magnet and quadrupole magnet: closed forms from Duhamel's formula, displayed in Sections 4 and 5.
#    They tend to the drift space for $h \to 0$ and $g \to 0$, and the third-order terms of a thin quadrupole vanish.
# 4. **Symplecticity.** The third-order part cancels exactly the defect $\mathbf{W}_2^\mathsf{T}\mathbf{J}\mathbf{W}_2$
#    of the second-order map of [2026-004], for the drift space, the bend, and both quadrupoles. The map truncated at
#    third order is symplectic through second order in $\mathbf{u}_0$, and its defect starts at third order,
#    $\mathbf{W}_2^\mathsf{T}\mathbf{J}\mathbf{W}_3 + \mathbf{W}_3^\mathsf{T}\mathbf{J}\mathbf{W}_2$. Numerically the defect
#    scales as $a^2$ for the second-order map and $a^3$ for the third-order map.
# 5. The errors against the exact EOM scale as $a^2$, $a^3$, and $a^4$ for the linear, second-order, and third-order
#    maps.
#
# Open points (not covered here):
#
# - A truncated map that is exactly symplectic, by a Lie-algebraic representation or a generating function.
# - Chromaticity and amplitude-dependent tune shift from $T_{ijk}$ and $U_{ijkl}$ of a ring.
# - Fringe fields, edge focusing, and the combined-function magnet; sextupole and octupole terms, quadrupole curvature
#   corrections, skew quadrupole, and RF.

# %% [markdown]
# ## License
#
# The narrative text in this notebook is licensed under
# [CC BY 4.0](../../LICENSES/CC-BY-4.0.txt). Code is licensed under GPL-3.0-or-later.
# See [LICENSING.md](../../LICENSING.md).
