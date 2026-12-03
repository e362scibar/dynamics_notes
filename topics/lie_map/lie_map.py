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
# - File: `topics/lie_map/lie_map.py`
# - Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
# - SPDX-License-Identifier: GPL-3.0-or-later
# - Licensed under GPL-3.0-or-later; see LICENSE. Provided WITHOUT ANY WARRANTY.

# %% [markdown]
# # Lie-map representation and effective Hamiltonian of the transfer maps of a drift space, a sector dipole magnet, and a quadrupole magnet
#
# Memo 2026-008
#
# [2026-007] derived the third-order transfer map as a truncated Taylor polynomial. That polynomial is symplectic
# only through second order in the entrance vector. This memo writes the same map as a Lie map,
# $\mathbf{u}(L) = \mathbf{M}(L)\,\exp(-L\,{:}H_\mathrm{eff}{:})\,\mathbf{u}_0$, where $H_\mathrm{eff}$ is an
# effective Hamiltonian of degree three and four. The exponential of a Poisson-bracket operator is symplectic for any
# $H_\mathrm{eff}$, so the map is symplectic to all orders in $\mathbf{u}_0$, and its Taylor expansion reproduces the
# map of [2026-007] through third order.
#
# Scope:
# - The same assumptions and conventions as [2026-007]. The Hamiltonian is truncated at fourth order,
#   $H = H_2 + H_3 + H_4$ [2026-006].
# - $H_\mathrm{eff}$ is computed through degree four, which needs the first two terms of the Magnus expansion. The
#   neglected terms are of degree five and higher.
#
# Every result is verified with sympy and numerically against the exact EOM.

# %%
import numpy as np
import sympy as sp
from IPython.display import display
from scipy.integrate import solve_ivp

L, s, t_ = sp.symbols("L s t", positive=True)  # element length and integration variables
h = sp.Symbol("h", positive=True)
g = sp.Symbol("g", positive=True)  # g = sqrt(|k|) of a quadrupole
gamma0 = sp.Symbol("gamma_0", positive=True)
k_sym = sp.Symbol("k", real=True)
x_, px, y_, py, z_s, d = sp.symbols("x p_x y p_y z delta", real=True)
state = [x_, px, y_, py, z_s, d]
x0, px0, y0, py0, z0, d0 = sp.symbols("x_0 p_{x0} y_0 p_{y0} z_0 delta_0", real=True)
u0 = sp.Matrix([x0, px0, y0, py0, z0, d0])  # entrance vector
N_STATE = 6
PAIRS = [(0, 1), (2, 3), (4, 5)]  # (q, p) index pairs of the three degrees of freedom

# Numerical constants of the checks.
BETA0_NUM = 0.9
GAMMA0_NUM = float(1.0 / np.sqrt(1.0 - BETA0_NUM**2))
AMPLITUDE = 2.0e-3
LARGE_AMPLITUDE = 2.0e-2
ENTRANCE_DIRECTION = np.array([1.0, -0.7, 0.5, 0.3, 0.2, 0.8])  # generic direction of the entrance vector
ODE_RTOL = 1.0e-12
ODE_ATOL = 1.0e-16
RATIO_TOLERANCE = 0.15  # relative tolerance on the expected error ratios
DRIFT_EXACT_TOLERANCE = 1.0e-15  # the drift Lie map equals the truncated-Hamiltonian flow
RESIDUAL_TOLERANCE = 1.0e-9
SYMPLECTIC_TOLERANCE = 1.0e-10  # allowed defect of the integrated Lie map
N_RANDOM_POINTS = 5
RNG_SEED = 20261204
RANDOM_LOW, RANDOM_HIGH = 0.2, 1.5  # range of the random positive parameters of the algebraic checks
RANDOM_U_SCALE = 1.0  # scale of the random entrance vector in the algebraic checks

# %% [markdown]
# ## 2. Interaction picture and the effective Hamiltonian
#
# Write the truncated Hamiltonian as $H = H_2 + H_\mathrm{nl}$ with $H_\mathrm{nl} = H_3 + H_4$. The linear EOM
# $\mathbf{u}' = \mathbf{A}\mathbf{u}$ of $H_2$ has the solution $\mathbf{M}(s)$. Substitute
# $\mathbf{u}(s) = \mathbf{M}(s)\,\tilde{\mathbf{u}}(s)$. Since $\mathbf{M}$ is symplectic, $\mathbf{M}^{-1}\mathbf{S} =
# \mathbf{S}\mathbf{M}^\mathsf{T}$, and the new variable obeys Hamilton's equations with the interaction-picture
# Hamiltonian
#
# $$
# H_I(\tilde{\mathbf{u}}, s) = H_\mathrm{nl}\big(\mathbf{M}(s)\,\tilde{\mathbf{u}}\big), \qquad
# \tilde{\mathbf{u}}(0) = \mathbf{u}_0, \qquad \mathbf{u}(L) = \mathbf{M}(L)\,\tilde{\mathbf{u}}(L).
# $$
#
# The linear part is thus factored out exactly, and $\tilde{\mathbf{u}}(L)$ is a nonlinear symplectic map of
# $\mathbf{u}_0$ that is the identity to first order.
#
# **Lie operator.** For the Poisson bracket $\{f, g\} = \sum_{(q,p)} (\partial_q f\,\partial_p g - \partial_p f\,
# \partial_q g)$ over the pairs $(x, p_x)$, $(y, p_y)$, $(z, \delta)$, let ${:}f{:}\,g = \{f, g\}$. Along the flow,
# $d g/ds = \{g, H_I\} = -{:}H_I{:}\,g$. The identity $[{:}a{:}, {:}b{:}] = {:}\{a, b\}{:}$ holds. For a constant
# $H_I$ the flow is $\exp(-s\,{:}H_I{:})$. For an $s$-dependent $H_I$ the Magnus expansion gives
#
# $$
# \tilde{\mathbf{u}}(L) = \exp({:}F{:})\,\mathbf{u}_0, \qquad
# F = -\int_0^L H_I\,ds - \frac{1}{2}\int_0^L ds_1 \int_0^{s_1} ds_2\;\{H_I(s_1), H_I(s_2)\} + \dots
# $$
#
# with $H_I(s) = H_\mathrm{nl}(\mathbf{M}(s)\mathbf{u}_0)$ as a function of $\mathbf{u}_0$. The bracket is taken with
# respect to $\mathbf{u}_0$. Define the **effective Hamiltonian** $H_\mathrm{eff} = -F/L$, the average of
# $H_I$ with the Magnus correction, so that
#
# $$
# \mathbf{u}(L) = \mathbf{M}(L)\,\exp(-L\,{:}H_\mathrm{eff}{:})\,\mathbf{u}_0 .
# $$
#
# By degree in $\mathbf{u}_0$, $F = F_3 + F_4 + \dots$ with
#
# $$
# F_3 = -\int_0^L H_3\big(\mathbf{M}(s)\mathbf{u}_0\big)\,ds, \qquad
# F_4 = -\int_0^L H_4\big(\mathbf{M}(s)\mathbf{u}_0\big)\,ds
#       - \frac{1}{2}\int_0^L ds_1 \int_0^{s_1} ds_2\;\{H_3(s_1), H_3(s_2)\}.
# $$
#
# The double integral is evaluated as $\int_0^L \{H_3(s), G(s)\}\,ds$ with $G(s) = \int_0^s H_3(t)\,dt$, which needs
# only single integrals. The terms of degree five and higher in $F$ come from $\{H_3, H_4\}$, $\{H_3,\{H_3,H_3\}\}$,
# and so on, and are neglected. The map $\exp({:}F_3 + F_4{:})$ is nevertheless exactly symplectic.

# %%
p_sq = px**2 + py**2
H3 = (h * x_ - d) * (p_sq / 2 + d**2 / (2 * gamma0**2))
H4 = (p_sq + d**2 / gamma0**2) * (p_sq + (4 + 1 / gamma0**2) * d**2 - 4 * h * x_ * d) / 8
H2 = p_sq / 2 + (h**2 + k_sym) * x_**2 / 2 - k_sym * y_**2 / 2 - h * x_ * d + d**2 / (2 * gamma0**2)


def hamilton_rhs(hamiltonian: sp.Expr, variables: list = None) -> sp.Matrix:
    """Right-hand sides of Hamilton's equations for the pairs (q, p) of `variables` (default: the state)."""
    v = state if variables is None else variables
    rhs = []
    for q, p in PAIRS:
        rhs += [sp.diff(hamiltonian, v[p]), -sp.diff(hamiltonian, v[q])]
    return sp.Matrix(rhs)


def poisson(f: sp.Expr, g_: sp.Expr) -> sp.Expr:
    """Poisson bracket {f, g} with respect to the entrance variables u0."""
    return sum(sp.diff(f, u0[q]) * sp.diff(g_, u0[p]) - sp.diff(f, u0[p]) * sp.diff(g_, u0[q]) for q, p in PAIRS)


def integrate_scalar(expr: sp.Expr, var, lower, upper) -> sp.Expr:
    """Integrate each monomial of u0 in a scalar expression over var in (lower, upper)."""
    expanded = sp.expand(sp.expand(expr).rewrite(sp.exp))
    result = 0
    for monomial, coeff in sp.Poly(expanded, *u0).terms():
        integral = sp.integrate(sp.expand(coeff), (var, lower, upper))
        integral = sp.simplify(sp.expand(integral).rewrite(sp.cos))
        result += integral * sp.prod([u**p for u, p in zip(u0, monomial)])
    return result


def lie_generators(M_of, h_value) -> tuple:
    """Return (F_3, F_4) of the element with the linear map M_of(l) and the curvature h_value."""
    sub = dict(zip(state, M_of(s) * u0))
    h3_s = H3.subs(h, h_value).subs(sub, simultaneous=True)
    h4_s = H4.subs(h, h_value).subs(sub, simultaneous=True)
    f3 = -integrate_scalar(h3_s, s, 0, L)
    g_s = integrate_scalar(h3_s.subs(s, t_), t_, 0, s)  # G(s) = int_0^s H_3(t) dt
    bracket = poisson(h3_s, g_s)
    f4 = -integrate_scalar(h4_s, s, 0, L) - sp.Rational(1, 2) * integrate_scalar(bracket, s, 0, L)
    return f3, f4


# %% [markdown]
# Linear transfer matrices of [2026-002] as functions of the running length.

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
# With $h = 0$ the first-order solution has constant $p_x$, $p_y$, $\delta$, so $H_I(s) = H_3 + H_4$ does not depend
# on $s$. The bracket $\{H_3(s_1), H_3(s_2)\} = \{H_3, H_3\} = 0$ vanishes, and $F = -L\,(H_3 + H_4)$ with $h = 0$, that
# is, $H_\mathrm{eff} = H_3 + H_4$ itself:
#
# $$
# H_\mathrm{eff} = -\delta_0\Big(\frac{p_{x0}^2 + p_{y0}^2}{2} + \frac{\delta_0^2}{2\gamma_0^2}\Big)
#   + \frac{1}{8}\Big(p_{x0}^2 + p_{y0}^2 + \frac{\delta_0^2}{\gamma_0^2}\Big)
#   \Big(p_{x0}^2 + p_{y0}^2 + \Big(4 + \frac{1}{\gamma_0^2}\Big)\delta_0^2\Big).
# $$

# %%
F3_drift, F4_drift = lie_generators(M_drift, 0)
sub_u0 = dict(zip(state, u0))
H_eff_drift_expected = (H3 + H4).subs(h, 0).subs(sub_u0, simultaneous=True)
H_eff_drift = sp.simplify(-(F3_drift + F4_drift) / L)
display(sp.Eq(sp.Symbol(r"H_{eff}^{drift}"), H_eff_drift_expected))
assert sp.simplify(H_eff_drift - H_eff_drift_expected) == 0

# %% [markdown]
# ## 4. Quadrupole magnet
#
# With $h = 0$, $k = g^2 > 0$ and $\varphi = gL$, the generator of degree three is
#
# $$
# \begin{aligned}
# F_3 &= \delta_0\Big[\frac{g\,(2\varphi - \sin 2\varphi)}{8}\,x_0^2 - \frac{\sin^2\varphi}{2}\,x_0 p_{x0}
#   + \Big(\frac{L}{4} + \frac{\sin 2\varphi}{8g}\Big)p_{x0}^2 \\
# &\qquad - \frac{g\,(2\varphi - \sinh 2\varphi)}{8}\,y_0^2 + \frac{\sinh^2\varphi}{2}\,y_0 p_{y0}
#   + \Big(\frac{L}{4} + \frac{\sinh 2\varphi}{8g}\Big)p_{y0}^2\Big] + \frac{L}{2\gamma_0^2}\,\delta_0^3 .
# \end{aligned}
# $$
#
# It is $\delta_0$ times a quadratic form in the transverse variables, the chromatic effect of the quadrupole, plus
# the longitudinal term. $F_4$ is lengthy; the notebook displays it. For $k = -g^2 < 0$ the planes are exchanged:
# $F(\mathbf{u}_0)_{k<0} = F(\mathbf{P}\mathbf{u}_0)_{k>0}$.

# %%
F3_quad_f, F4_quad_f = lie_generators(M_quad_focusing, 0)
phi = g * L
F3_quad_expected = d0 * (
    g * (2 * phi - sp.sin(2 * phi)) / 8 * x0**2 - sp.sin(phi) ** 2 / 2 * x0 * px0
    + (L / 4 + sp.sin(2 * phi) / (8 * g)) * px0**2
    - g * (2 * phi - sp.sinh(2 * phi)) / 8 * y0**2 + sp.sinh(phi) ** 2 / 2 * y0 * py0
    + (L / 4 + sp.sinh(2 * phi) / (8 * g)) * py0**2
) + L / (2 * gamma0**2) * d0**3
display(sp.Eq(sp.Symbol(r"F_3^{quad}"), F3_quad_expected))
assert sp.simplify(F3_quad_f - F3_quad_expected) == 0
display(sp.Eq(sp.Symbol(r"F_4^{quad}"), F4_quad_f))

F3_quad_d, F4_quad_d = lie_generators(M_quad_defocusing, 0)

# %% [markdown]
# ## 5. Sector dipole magnet
#
# With $h \neq 0$, $k = 0$ and $\theta = hL$, the generator of degree three is a polynomial in $\sin\theta$,
# $\cos\theta$, $\sin 3\theta$, and $\cos 3\theta$ divided by powers of $h$. The terms of the first-order solution
# are the harmonics $\theta$ and, through the cubic $H_3$, $3\theta$.

# %%
F3_bend, F4_bend = lie_generators(M_bend, h)
th = h * L
s1, s3, c1, c3 = sp.sin(th), sp.sin(3 * th), sp.cos(th), sp.cos(3 * th)
F3_bend_expected = (
    h**2 * (s3 - 3 * s1) / 24 * x0**3 + h * (c1 - c3) / 8 * x0**2 * px0 + h * (3 * s1 - s3) / 8 * x0**2 * d0
    - (s1 + s3) / 8 * x0 * px0**2 + (c3 - c1) / 4 * x0 * px0 * d0 - s1 / 2 * x0 * py0**2
    + ((s3 - 3 * s1) / 8 - s1 / (2 * gamma0**2)) * x0 * d0**2
    + (3 * c1 + c3 - 4) / (24 * h) * px0**3 + (s1 + s3) / (8 * h) * px0**2 * d0
    + (c1 - 1) / (2 * h) * px0 * py0**2
    + ((c1 - c3) / (8 * h) + (c1 - 1) / (2 * gamma0**2 * h)) * px0 * d0**2
    + s1 / (2 * h) * py0**2 * d0
    + ((3 * s1 - s3) / (24 * h) + s1 / (2 * gamma0**2 * h)) * d0**3
)
display(sp.Eq(sp.Symbol(r"F_3^{bend}"), F3_bend_expected))
display(sp.Eq(sp.Symbol(r"F_4^{bend}"), F4_bend))

# %%
GENERATORS = {
    "drift": (F3_drift, F4_drift),
    "bend": (F3_bend, F4_bend),
    "quad k>0": (F3_quad_f, F4_quad_f),
    "quad k<0": (F3_quad_d, F4_quad_d),
}


def count_terms(expr: sp.Expr) -> int:
    """Number of monomials of u0 in a generator."""
    return len(sp.Poly(sp.expand(expr), *u0).terms())


for name, (f3, f4) in GENERATORS.items():
    print(f"{name:9s}: F_3 has {count_terms(f3)} monomials, F_4 has {count_terms(f4)}; z_0 enters: "
          f"{f3.has(z0) or f4.has(z0)}")

# %% [markdown]
# ## 6. Checks
#
# 1. Symplectic $\mathbf{M}$: $\mathbf{M}\mathbf{S}\mathbf{M}^\mathsf{T} = \mathbf{S}$, which makes the interaction picture
#    canonical.
# 2. Plane exchange: the generator of the defocusing quadrupole equals that of the focusing one with $\mathbf{P}\mathbf{u}_0$.
# 3. Taylor expansion of the Lie map. Through degree three,
#    $\exp({:}F{:})\,\mathbf{u}_0 = \mathbf{u}_0 + \{F_3, \mathbf{u}_0\} + \{F_4, \mathbf{u}_0\} + \tfrac{1}{2}\{F_3, \{F_3,
#    \mathbf{u}_0\}\} + \dots$, so $\mathbf{w}_2 = \mathbf{M}\{F_3, \mathbf{u}_0\}$ and $\mathbf{w}_3 = \mathbf{M}\,(\{F_4,
#    \mathbf{u}_0\} + \tfrac{1}{2}\{F_3, \{F_3, \mathbf{u}_0\}\})$. These satisfy the ODEs of [2026-004] and [2026-007],
#    $\mathbf{w}_2' = \mathbf{A}\mathbf{w}_2 + \mathbf{f}_2(\mathbf{M}\mathbf{u}_0)$ and $\mathbf{w}_3' = \mathbf{A}\mathbf{w}_3 +
#    D\mathbf{f}_2(\mathbf{M}\mathbf{u}_0)\mathbf{w}_2 + \mathbf{f}_3(\mathbf{M}\mathbf{u}_0)$ with zero initial values, whose
#    solution is unique, so they are the maps of [2026-007].
# 4. Composition of two sections: $F_3(L_1 + L_2) = F_3(L_1) + F_3(L_2)\circ\mathbf{M}(L_1)$, and
#    $F_4(L_1 + L_2) = F_4(L_1) + F_4(L_2)\circ\mathbf{M}(L_1) - \tfrac{1}{2}\{F_3(L_2)\circ\mathbf{M}(L_1), F_3(L_1)\}$.
# 5. Numerical symplecticity of the Lie map: the Lie map is the unit-time flow of the Hamiltonian $-F$, integrated with
#    its variational equation. The defect $\max\lvert\mathbf{D}^\mathsf{T}\mathbf{J}\mathbf{D} - \mathbf{J}\rvert$ stays at
#    the integration error even at large amplitude, unlike the Taylor map of [2026-007].
# 6. Accuracy: a generator of degree $n$ changes $\mathbf{u}$ at degree $n - 1$. The neglected terms of $F$ have
#    degree five, so the Lie map differs from the exact EOM and from the flow of the truncated Hamiltonian
#    $H_2 + H_3 + H_4$ at degree four: both differences scale as $a^4$. For the drift space $H_I$ does not depend on
#    $s$, the Magnus series stops, and the Lie map equals the flow of the truncated Hamiltonian.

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


def max_residual(expr) -> float:
    """Largest absolute value of a scalar or matrix expression over random points."""
    expr = sp.Matrix([expr]) if not isinstance(expr, sp.MatrixBase) else expr
    symbols = sorted(expr.free_symbols, key=str)
    func = sp.lambdify(symbols, expr, "numpy")
    worst = 0.0
    for _ in range(N_RANDOM_POINTS):
        point = random_point(symbols)
        value = np.array(func(*[point[sym] for sym in symbols]), dtype=float)
        worst = max(worst, float(np.max(np.abs(value))))
    return worst


J2 = sp.Matrix([[0, 1], [-1, 0]])
J_sym = sp.diag(J2, J2, J2)
J_sym_np = np.array(J_sym.tolist(), dtype=float)
P_swap = sp.Matrix([[0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0], [1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]])

# Check 1.
for name, (M_of, _h, _k) in ELEMENTS.items():
    residual = max_residual(M_of(L) * J_sym * M_of(L).T - J_sym)
    print(f"{name:9s} M S M^T - S: {residual:.1e}")
    assert residual < RESIDUAL_TOLERANCE

# Check 2.
for idx, label in ((0, "F_3"), (1, "F_4")):
    swapped = GENERATORS["quad k>0"][idx].subs(dict(zip(u0, P_swap * u0)), simultaneous=True)
    residual = max_residual(GENERATORS["quad k<0"][idx] - swapped)
    print(f"plane exchange {label}: {residual:.1e}")
    assert residual < RESIDUAL_TOLERANCE

# %%
# Check 3: the Taylor expansion of the Lie map solves the ODEs of the second- and third-order maps.
def taylor_parts(f3: sp.Expr, f4: sp.Expr, M_of) -> tuple:
    """Return (w_2, w_3) of the Lie map M exp(:F_3 + F_4:) through degree three."""
    first = sp.Matrix([poisson(f3, u0[i]) for i in range(N_STATE)])
    second = sp.Matrix([poisson(f4, u0[i]) + sp.Rational(1, 2) * poisson(f3, poisson(f3, u0[i]))
                        for i in range(N_STATE)])
    return M_of(L) * first, M_of(L) * second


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


f2_state = hamilton_rhs(H3)
f3_state = hamilton_rhs(H4)
df2_state = f2_state.jacobian(state)
W_PARTS = {}
for name, (M_of, h_value, k_value) in ELEMENTS.items():
    w2, w3 = taylor_parts(*GENERATORS[name], M_of)
    W_PARTS[name] = (w2, w3)
    sub = dict(zip(state, M_of(L) * u0))
    f2_el = f2_state.subs(h, h_value).subs(sub, simultaneous=True)
    df2_el = df2_state.subs(h, h_value).subs(sub, simultaneous=True)
    f3_el = f3_state.subs(h, h_value).subs(sub, simultaneous=True)
    A_el = A_matrix(h_value, k_value)
    res2 = max_residual(sp.diff(w2, L) - A_el * w2 - f2_el)
    res3 = max_residual(sp.diff(w3, L) - A_el * w3 - df2_el * w2 - f3_el)
    init = max_residual(w2.subs(L, 0)) + max_residual(w3.subs(L, 0))
    print(f"{name:9s} ODE residuals: w_2 {res2:.1e}, w_3 {res3:.1e}, initial {init:.1e}")
    assert max(res2, res3, init) < RESIDUAL_TOLERANCE

# %%
# Check 4: composition of two sections.
L1, L2 = sp.symbols("L_1 L_2", positive=True)
for name, (M_of, _h, _k) in ELEMENTS.items():
    f3, f4 = GENERATORS[name]
    u_mid = dict(zip(u0, M_of(L1) * u0))
    f3_second = f3.subs(L, L2).subs(u_mid, simultaneous=True)
    f4_second = f4.subs(L, L2).subs(u_mid, simultaneous=True)
    res3 = max_residual(f3.subs(L, L1 + L2) - (f3.subs(L, L1) + f3_second))
    res4 = max_residual(f4.subs(L, L1 + L2)
                        - (f4.subs(L, L1) + f4_second - sp.Rational(1, 2) * poisson(f3_second, f3.subs(L, L1))))
    print(f"{name:9s} composition: F_3 {res3:.1e}, F_4 {res4:.1e}")
    assert max(res3, res4) < RESIDUAL_TOLERANCE

# %%
# Numerical setup shared by checks 5 and 6.
NUMERIC_CASES = {
    # name: (h, k, g, length)
    "drift": (0.0, 0.0, 1.0, 1.3),
    "bend": (0.2, 0.0, 1.0, 1.5),
    "quad k>0": (0.0, 2.0, float(np.sqrt(2.0)), 0.4),
    "quad k<0": (0.0, -2.0, float(np.sqrt(2.0)), 0.4),
}
PARAM_SYMBOLS = [h, g, gamma0, L]
u0_list = list(u0)
lie_funcs, taylor_funcs, M_funcs = {}, {}, {}
for name, (M_of, _h, _k) in ELEMENTS.items():
    h_num, _k_num, g_num, length = NUMERIC_CASES[name]
    values = {h: h_num, g: g_num, gamma0: GAMMA0_NUM, L: length}
    f3, f4 = (expr.subs(values) for expr in GENERATORS[name])
    big_f = f3 + f4
    rhs_lie = hamilton_rhs(-big_f, u0_list)  # the Lie map is the unit-time flow of the Hamiltonian -F
    lie_funcs[name] = (sp.lambdify(u0_list, rhs_lie, "numpy"),
                       sp.lambdify(u0_list, rhs_lie.jacobian(u0_list), "numpy"))
    w2, w3 = (w.subs(values) for w in W_PARTS[name])
    taylor_funcs[name] = (sp.lambdify(u0_list, w2 + w3, "numpy"),
                          sp.lambdify(u0_list, (w2 + w3).jacobian(u0_list), "numpy"))
    M_funcs[name] = np.array(M_of(L).subs(values).evalf(), dtype=float)


def lie_map_numeric(name: str, u_start: np.ndarray) -> tuple:
    """Evaluate M exp(:F:) u0 and its Jacobian by integrating the flow of -F and its variational equation."""
    rhs_func, jac_func = lie_funcs[name]
    start = np.concatenate([u_start, np.eye(N_STATE).ravel()])

    def rhs(_t: float, w: np.ndarray) -> np.ndarray:
        u, flow = w[:N_STATE], w[N_STATE:].reshape(N_STATE, N_STATE)
        du = np.asarray(rhs_func(*u), dtype=float).reshape(N_STATE)
        dflow = np.asarray(jac_func(*u), dtype=float) @ flow
        return np.concatenate([du, dflow.ravel()])

    sol = solve_ivp(rhs, (0.0, 1.0), start, rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    u_tilde = sol.y[:N_STATE, -1]
    flow = sol.y[N_STATE:, -1].reshape(N_STATE, N_STATE)
    return M_funcs[name] @ u_tilde, M_funcs[name] @ flow


def defect(jac: np.ndarray) -> float:
    """Largest entry of D^T J D - J."""
    return float(np.max(np.abs(jac.T @ J_sym_np @ jac - J_sym_np)))


# Check 5.
for name in ELEMENTS:
    row = [name]
    for amplitude in (AMPLITUDE, LARGE_AMPLITUDE):
        u_start = amplitude * ENTRANCE_DIRECTION
        _u, jac_lie = lie_map_numeric(name, u_start)
        w_func, dw_func = taylor_funcs[name]
        jac_taylor = M_funcs[name] + np.array(dw_func(*u_start), dtype=float)
        lie_defect, taylor_defect = defect(jac_lie), defect(jac_taylor)
        row.append((amplitude, lie_defect, taylor_defect))
        assert lie_defect < SYMPLECTIC_TOLERANCE
    print(f"{name:9s} defect at a={row[1][0]:.0e}: Lie {row[1][1]:.1e}, Taylor {row[1][2]:.1e}; "
          f"at a={row[2][0]:.0e}: Lie {row[2][1]:.1e}, Taylor {row[2][2]:.1e}")

# %%
# Check 6: accuracy against the exact EOM and against the flow of the truncated Hamiltonian.
R_exact = sp.sqrt(1 + 2 * d + (1 - 1 / gamma0**2) * d**2 - px**2 - py**2)
H_exact = -(1 + h * x_) * R_exact + d + h * (x_ + h * x_**2 / 2) + k_sym * (x_**2 - y_**2) / 2
rhs_exact_func = sp.lambdify([*state, h, k_sym, gamma0], list(hamilton_rhs(H_exact)), "numpy")
rhs_trunc_func = sp.lambdify([*state, h, k_sym, gamma0], list(hamilton_rhs(H2 + H3 + H4)), "numpy")


def flow_final(rhs_func, name: str, u_start: np.ndarray) -> np.ndarray:
    """Final state of an EOM right-hand side over the element."""
    h_num, k_num, _g_num, length = NUMERIC_CASES[name]
    sol = solve_ivp(lambda _s, u: rhs_func(*u, h_num, k_num, GAMMA0_NUM), (0.0, length), u_start,
                    rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    return sol.y[:, -1]


def accuracy(name: str, amplitude: float) -> tuple:
    """Errors of the Lie map against the exact EOM and against the truncated-Hamiltonian flow."""
    u_start = amplitude * ENTRANCE_DIRECTION
    u_lie, _jac = lie_map_numeric(name, u_start)
    err_exact = float(np.max(np.abs(u_lie - flow_final(rhs_exact_func, name, u_start))))
    err_trunc = float(np.max(np.abs(u_lie - flow_final(rhs_trunc_func, name, u_start))))
    return err_exact, err_trunc


for name in ELEMENTS:
    err_a, err_half = accuracy(name, AMPLITUDE), accuracy(name, AMPLITUDE / 2)
    ratio_exact, ratio_trunc = err_a[0] / err_half[0], err_a[1] / err_half[1]
    print(f"{name:9s} vs exact EOM: {err_a[0]:.2e} (ratio {ratio_exact:.2f}); "
          f"vs truncated-H flow: {err_a[1]:.2e} (ratio {ratio_trunc:.2f})")
    assert abs(ratio_exact - 16.0) < 16.0 * RATIO_TOLERANCE
    if name == "drift":
        assert err_a[1] < DRIFT_EXACT_TOLERANCE  # the Magnus series stops: the Lie map is the truncated-H flow
    else:
        assert abs(ratio_trunc - 16.0) < 16.0 * RATIO_TOLERANCE

# %% [markdown]
# ## 7. Summary and open points
#
# 1. In the interaction picture of the linear map, $\mathbf{u}(L) = \mathbf{M}(L)\exp(-L\,{:}H_\mathrm{eff}{:})\,\mathbf{u}_0$
#    with $H_\mathrm{eff} = -F/L$, $F = F_3 + F_4$, $F_3 = -\int_0^L H_3\,ds$, and
#    $F_4 = -\int_0^L H_4\,ds - \tfrac{1}{2}\int_0^L ds_1\int_0^{s_1}ds_2\,\{H_3(s_1), H_3(s_2)\}$, all evaluated on
#    $\mathbf{M}(s)\mathbf{u}_0$.
# 2. Drift space: $H_\mathrm{eff} = H_3 + H_4$ with $h = 0$. Quadrupole: $F_3$ is $\delta_0$ times a transverse
#    quadratic form plus $L\delta_0^3/(2\gamma_0^2)$. Bend: $F_3$ is a polynomial in the harmonics $\theta$ and $3\theta$.
#    $F_4$ is lengthy for the bend and the quadrupole and is displayed in the notebook.
# 3. The Taylor expansion of the Lie map through degree three reproduces the map of [2026-007] exactly.
# 4. The Lie map is symplectic to all orders: the numerical defect is at the integration error even at an amplitude
#    ten times larger, where the Taylor map of [2026-007] has a visible defect.
# 5. Accuracy: the error scales as $a^4$ against the exact EOM and against the flow of the truncated Hamiltonian,
#    because the neglected terms of $F$ (degree five) act on $\mathbf{u}$ at degree four. For the drift space the Lie
#    map equals the flow of the truncated Hamiltonian.
#
# Open points (not covered here):
#
# - Magnus terms of degree five in $F$, from $\{H_3, H_4\}$ and $\{H_3, \{H_3, H_3\}\}$, which would make the map
#   accurate through degree four.
# - Evaluating $\exp({:}F{:})$ without integrating a flow, for example by a generating function or a symplectic
#   integrator of $F$ as a sum of kicks.
# - Sextupole and octupole terms, fringe fields, and the combined-function magnet.
# - Concatenating the elements of a ring with the composition rule of check 4, and chromaticity and amplitude-dependent
#   tune shift from $F_3$ and $F_4$.

# %% [markdown]
# ## License
#
# The narrative text in this notebook is licensed under
# [CC BY 4.0](../../LICENSES/CC-BY-4.0.txt). Code is licensed under GPL-3.0-or-later.
# See [LICENSING.md](../../LICENSING.md).
