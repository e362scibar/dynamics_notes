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
# - File: `topics/monomial_factorization/monomial_factorization.py`
# - Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
# - SPDX-License-Identifier: GPL-3.0-or-later
# - Licensed under GPL-3.0-or-later; see LICENSE. Provided WITHOUT ANY WARRANTY.

# %% [markdown]
# # Monomial factorization of the Lie map: closed-form symplectic transfer maps
#
# Memo 2026-009
#
# [2026-008] wrote the third-order transfer map of a sector dipole magnet or a quadrupole magnet as
# $\mathbf{M}\exp({:}F_3 + F_4{:})\,\mathbf{u}_0$. That map is symplectic, but the flow of the generator $F_3 + F_4$ has no
# closed form: it couples the horizontal and vertical planes and is not known to be integrable. This memo factorizes the
# exponential into a product of exponentials of single monomials. The flow of one monomial Hamiltonian is solvable in
# closed form, so the product is a closed-form map. It is exactly symplectic, because every factor is, and it agrees with
# the map of [2026-007] and [2026-008] through third order.
#
# Scope:
# - The same assumptions and conventions as [2026-008]. The generators $F_3$ and $F_4$ are those of [2026-008].
# - The factorization is accurate through the same degree as the generators: the neglected terms are of degree five in the
#   generator and degree four in $\mathbf{u}$.
# - Real arithmetic with real exponents. A factor such as $x^3 p_x$ has a finite blow-up time; the closed form is valid for
#   the small amplitudes of interest.
#
# Every result is verified with sympy and numerically against the exact EOM.

# %%
import numpy as np
import sympy as sp
from IPython.display import display
from scipy.integrate import solve_ivp

L, s, t_ = sp.symbols("L s t", positive=True)
h = sp.Symbol("h", positive=True)
g = sp.Symbol("g", positive=True)
gamma0 = sp.Symbol("gamma_0", positive=True)
k_sym = sp.Symbol("k", real=True)
x_, px, y_, py, z_s, d = sp.symbols("x p_x y p_y z delta", real=True)
state = [x_, px, y_, py, z_s, d]
x0, px0, y0, py0, z0, d0 = sp.symbols("x_0 p_{x0} y_0 p_{y0} z_0 delta_0", real=True)
u0 = sp.Matrix([x0, px0, y0, py0, z0, d0])
u0_list = list(u0)
N_STATE = 6
PAIRS = [(0, 1), (2, 3), (4, 5)]  # (q, p) index pairs of the three degrees of freedom
Z_INDEX, DELTA_INDEX = 4, 5

# Numerical constants of the checks.
BETA0_NUM = 0.9
GAMMA0_NUM = float(1.0 / np.sqrt(1.0 - BETA0_NUM**2))
AMPLITUDE = 2.0e-3
LARGE_AMPLITUDE = 2.0e-2
ENTRANCE_DIRECTION = np.array([1.0, -0.7, 0.5, 0.3, 0.2, 0.8])  # generic direction of the entrance vector
ODE_RTOL = 1.0e-12
ODE_ATOL = 1.0e-16
RATIO_TOLERANCE = 0.15  # relative tolerance on the expected error ratios
RESIDUAL_TOLERANCE = 1.0e-9
SYMPLECTIC_TOLERANCE = 1.0e-10  # allowed defect of the factorized map
COMMUTING_TOLERANCE = 1.0e-15  # the factors of the drift space commute: the factorization is exact
ZERO_PATTERN_TOLERANCE = 1.0e-9  # allowed error at entrance vectors with vanishing components
N_RANDOM_FLOWS = 4
FLOW_TIME = 0.7  # "time" of the closed-form flows in the checks of the monomial formula
FLOW_SCALE = 0.3  # scale of the random entrance vectors in the checks of the monomial formula
RNG_SEED = 20261205
ZERO_PROBABILITY = 0.35  # probability that a component is set to zero in the zero-pattern check

# %% [markdown]
# ## 2. Factorization of the exponential
#
# [2026-008] gives $\tilde{\mathbf{u}}(L) = \exp({:}F_3 + F_4{:})\,\mathbf{u}_0$ with $F_3$ and $F_4$ polynomials of degree
# three and four. Write the cubic generator as a sum of monomials, $F_3 = \sum_i A_i$ with $A_i = a_i m_i$.
#
# **Step 1.** By the Baker-Campbell-Hausdorff formula, $\exp({:}A{:})\exp({:}B{:}) = \exp({:}A + B + \tfrac{1}{2}\{A, B\} +
# \dots{:})$. The next terms have degree $3 + 3 + 3 - 4 = 5$ and are neglected. Therefore
#
# $$
# \exp({:}F_3 + F_4{:}) = \exp({:}A_1{:})\,\exp({:}A_2{:})\cdots\exp({:}A_n{:})\,\exp({:}C_4{:}) + O(5), \qquad
# C_4 = F_4 - \frac{1}{2}\sum_{i<j}\{A_i, A_j\}.
# $$
#
# The brackets of cubic monomials are quartic. They are exactly the terms that the splitting of $F_3$ into factors
# generates, so $C_4$ differs from $F_4$ by this correction. It depends on the order of the factors $A_i$.
#
# **Step 2.** Write $C_4 = \sum_j c_j n_j$ as a sum of quartic monomials. The brackets of two quartic monomials have degree
# $4 + 4 - 2 = 6$, so $\exp({:}C_4{:}) = \prod_j \exp({:}c_j n_j{:}) + O(6)$ with the order of the quartic factors free.
#
# **Result.** The map is a finite product of monomial Lie maps,
#
# $$
# \mathbf{u}(L) = \mathbf{M}(L)\,\prod_{i}\exp({:}a_i m_i{:})\,\prod_{j}\exp({:}c_j n_j{:})\,\mathbf{u}_0 ,
# $$
#
# applied from the left factor to the right: $\exp({:}A{:})\exp({:}B{:})\,\mathbf{u}_0$ is the flow of $B$ after the flow
# of $A$. For the drift space the generator is a function of $p_x$, $p_y$, $\delta$ only, all monomials commute, and the
# factorization is exact.

# %%
p_sq = px**2 + py**2
H3 = (h * x_ - d) * (p_sq / 2 + d**2 / (2 * gamma0**2))
H4 = (p_sq + d**2 / gamma0**2) * (p_sq + (4 + 1 / gamma0**2) * d**2 - 4 * h * x_ * d) / 8
H2 = p_sq / 2 + (h**2 + k_sym) * x_**2 / 2 - k_sym * y_**2 / 2 - h * x_ * d + d**2 / (2 * gamma0**2)


def hamilton_rhs(hamiltonian: sp.Expr, variables: list) -> sp.Matrix:
    """Right-hand sides of Hamilton's equations for the pairs (q, p) of `variables`."""
    rhs = []
    for q, p in PAIRS:
        rhs += [sp.diff(hamiltonian, variables[p]), -sp.diff(hamiltonian, variables[q])]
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
    """Return (F_3, F_4) of [2026-008, Sec. 2] for the linear map M_of(l) and the curvature h_value."""
    sub = dict(zip(state, M_of(s) * u0))
    h3_s = H3.subs(h, h_value).subs(sub, simultaneous=True)
    h4_s = H4.subs(h, h_value).subs(sub, simultaneous=True)
    f3 = -integrate_scalar(h3_s, s, 0, L)
    g_s = integrate_scalar(h3_s.subs(s, t_), t_, 0, s)
    f4 = -integrate_scalar(h4_s, s, 0, L) - sp.Rational(1, 2) * integrate_scalar(poisson(h3_s, g_s), s, 0, L)
    return f3, f4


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
GENERATORS = {name: lie_generators(M_of, h_value) for name, (M_of, h_value, _k) in ELEMENTS.items()}


# %%
def monomials_of(expr: sp.Expr) -> list:
    """Split a polynomial in u0 into (exponent tuple, coefficient) pairs."""
    return [(monomial, coeff) for monomial, coeff in sp.Poly(sp.expand(expr), *u0).terms() if coeff != 0]


def monomial_expr(exponents: tuple) -> sp.Expr:
    """The monomial u0^exponents."""
    return sp.prod([u**e for u, e in zip(u0, exponents)])


def factorize(f3: sp.Expr, f4: sp.Expr) -> tuple:
    """Return the cubic factors [(exponents, a_i)] and the quartic factors [(exponents, c_j)] of Section 2."""
    cubic = monomials_of(f3)
    generators_cubic = [coeff * monomial_expr(exps) for exps, coeff in cubic]
    n_cubic = len(generators_cubic)
    correction = sum(poisson(generators_cubic[i], generators_cubic[j])
                     for i in range(n_cubic) for j in range(i + 1, n_cubic))
    c4 = sp.expand(f4 - sp.Rational(1, 2) * correction)
    return cubic, monomials_of(c4)


FACTORS = {name: factorize(*GENERATORS[name]) for name in ELEMENTS}
for name, (cubic, quartic) in FACTORS.items():
    print(f"{name:9s}: {len(cubic)} cubic factors and {len(quartic)} quartic factors")

# %% [markdown]
# ## 3. Closed-form flow of one monomial Hamiltonian
#
# Let $H = c\,x^a p_x^b\,y^{a'} p_y^{b'}\,\delta^{e}$ be a single monomial; $z$ does not appear in any generator, so $z$ is
# cyclic. Then $\delta$ is conserved, $H$ is conserved, and the flow for the "time" $t$ is as follows. In the equations
# below, $q$ and $p$ stand for $x, p_x$ or $y, p_y$ with exponents $(\alpha, \beta)$, and $\rho = H/(q\,p)$ is the polynomial
# $c\,q^{\alpha - 1}p^{\beta - 1}\times(\text{the other factors})$ evaluated at the entrance.
#
# - $\alpha = \beta = 0$ (the plane does not appear): $q$ and $p$ are constant.
# - $\beta = 0$, $\alpha > 0$ (only $q$): $q = q_0$ and $p = p_0 - t\,\partial H/\partial q$ evaluated at the entrance.
# - $\alpha = 0$, $\beta > 0$ (only $p$): $p = p_0$ and $q = q_0 + t\,\partial H/\partial p$ evaluated at the entrance.
# - $\alpha, \beta > 0$ (both): $q\,p$ changes linearly, $(qp)' = (\beta - \alpha)H$. If $\alpha = \beta$,
#   $q = q_0 e^{\beta\rho t}$ and $p = p_0 e^{-\alpha\rho t}$. Otherwise, with $S = 1 + (\beta - \alpha)\rho t$,
#   $q = q_0\,S^{\beta/(\beta - \alpha)}$ and $p = p_0\,S^{-\alpha/(\beta - \alpha)}$.
# - The longitudinal plane: $\delta = \delta_0$ and $z = z_0 + t\,\partial H/\partial\delta$ evaluated at the entrance.
#
# The derivatives in the second and third cases are constants of the motion. If the other plane changes in time, $H$ is
# conserved and $q$ or $p$ is constant, so the derivative cannot change; if $q_0 = 0$, the vector fields of the other plane
# carry the factor $q^\alpha = 0$, and that plane is frozen. The expressions use only polynomials and powers, no division
# by $q_0$ or $p_0$, so they are valid at entrance vectors with vanishing components.

# %%
CF, T_FLOW = sp.symbols("c t", real=True)


def monomial_flow(exponents: tuple) -> sp.Matrix:
    """Flow of H = c * u0^exponents for the time t as a function of the entrance vector u0 (z-plane has no q)."""
    monomial = monomial_expr(exponents)
    hamiltonian = CF * monomial
    result = list(u0_list)
    for q, p in PAIRS:
        alpha, beta = exponents[q], exponents[p]
        if q == Z_INDEX:
            if beta > 0:
                result[q] = u0[q] + T_FLOW * sp.diff(hamiltonian, u0[p])
            continue
        if alpha == 0 and beta == 0:
            continue
        if beta == 0:
            result[p] = u0[p] - T_FLOW * sp.diff(hamiltonian, u0[q])
        elif alpha == 0:
            result[q] = u0[q] + T_FLOW * sp.diff(hamiltonian, u0[p])
        else:
            rho = hamiltonian / (u0[q] * u0[p])
            rho = sp.cancel(rho)  # a polynomial: no division by u0[q] or u0[p] remains
            if alpha == beta:
                result[q] = u0[q] * sp.exp(beta * rho * T_FLOW)
                result[p] = u0[p] * sp.exp(-alpha * rho * T_FLOW)
            else:
                big_s = 1 + (beta - alpha) * rho * T_FLOW
                result[q] = u0[q] * big_s ** sp.Rational(beta, beta - alpha)
                result[p] = u0[p] * big_s ** sp.Rational(-alpha, beta - alpha)
    return sp.Matrix(result)


ALL_EXPONENTS = sorted({exps for cubic, quartic in FACTORS.values() for exps, _c in (*cubic, *quartic)})
FLOW_EXPR = {exps: monomial_flow(exps) for exps in ALL_EXPONENTS}
FLOW_FUNC = {exps: sp.lambdify([*u0_list, CF, T_FLOW], expr, "numpy") for exps, expr in FLOW_EXPR.items()}
FLOW_JAC = {exps: sp.lambdify([*u0_list, CF, T_FLOW], expr.jacobian(u0), "numpy") for exps, expr in FLOW_EXPR.items()}
print(f"{len(ALL_EXPONENTS)} distinct monomials occur in the four elements")
print("Flow of H = c x^3 p_x for the time t:")
display(FLOW_EXPR[(3, 1, 0, 0, 0, 0)])
print("Flow of H = c x p_x delta^2 for the time t:")
display(FLOW_EXPR[(1, 1, 0, 0, 0, 2)])

# %% [markdown]
# ## 4. Checks
#
# 1. **The monomial flow solves the EOM.** For every monomial that occurs, and for random entrance vectors, the derivative
#    of the closed form with respect to $t$ equals the Hamiltonian vector field evaluated at the closed form, and
#    $\Phi_{t=0} = \mathrm{id}$.
# 2. **Vanishing components.** At entrance vectors with some components set to zero, the closed form agrees with a direct
#    numerical integration of the monomial Hamiltonian.
# 3. **Taylor expansion.** Through degree three the factorized map equals the map of [2026-008] (and so that of
#    [2026-007]). The check composes the truncated Lie series of the factors exactly.
# 4. **Symplecticity.** The Jacobian of the factorized map, from the chain rule through the factors, has the defect
#    $\max\lvert\mathbf{D}^\mathsf{T}\mathbf{J}\mathbf{D} - \mathbf{J}\rvert$ at the rounding error, at any amplitude.
# 5. **Accuracy.** The difference from the flow of $-F$ and the error with respect to the exact EOM scale as $a^4$.

# %%
rng = np.random.default_rng(RNG_SEED)
J2 = sp.Matrix([[0, 1], [-1, 0]])
J_sym = sp.diag(J2, J2, J2)
J_sym_np = np.array(J_sym.tolist(), dtype=float)

# Check 1: the closed form solves the EOM and starts at the identity.
worst = 0.0
for exps in ALL_EXPONENTS:
    hamiltonian = CF * monomial_expr(exps)
    field = hamilton_rhs(hamiltonian, u0_list)
    d_flow = FLOW_EXPR[exps].diff(T_FLOW)
    residual_expr = d_flow - field.subs(dict(zip(u0_list, FLOW_EXPR[exps])), simultaneous=True)
    residual_func = sp.lambdify([*u0_list, CF, T_FLOW], residual_expr, "numpy")
    for _ in range(N_RANDOM_FLOWS):
        point = FLOW_SCALE * rng.uniform(-1.0, 1.0, N_STATE)
        coefficient = rng.uniform(0.2, 1.5)
        value = np.array(residual_func(*point, coefficient, FLOW_TIME), dtype=float)
        worst = max(worst, float(np.max(np.abs(value))))
    identity = np.array(FLOW_FUNC[exps](*point, coefficient, 0.0), dtype=float).reshape(N_STATE)
    assert np.max(np.abs(identity - point)) < RESIDUAL_TOLERANCE
print(f"largest residual of dPhi/dt - X_H(Phi): {worst:.1e}")
assert worst < RESIDUAL_TOLERANCE

# %%
# Check 2: entrance vectors with vanishing components, against direct numerical integration.
worst = 0.0
for exps in ALL_EXPONENTS:
    field_func = sp.lambdify([*u0_list, CF], hamilton_rhs(CF * monomial_expr(exps), u0_list), "numpy")
    for _ in range(N_RANDOM_FLOWS):
        point = FLOW_SCALE * rng.uniform(-1.0, 1.0, N_STATE)
        point[rng.random(N_STATE) < ZERO_PROBABILITY] = 0.0
        coefficient = rng.uniform(0.2, 1.5)
        sol = solve_ivp(lambda _t, u: np.asarray(field_func(*u, coefficient), dtype=float).reshape(N_STATE),
                        (0.0, FLOW_TIME), point, rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
        closed = np.array(FLOW_FUNC[exps](*point, coefficient, FLOW_TIME), dtype=float).reshape(N_STATE)
        assert np.all(np.isfinite(closed))
        worst = max(worst, float(np.max(np.abs(closed - sol.y[:, -1]))))
print(f"largest closed-form minus numerical flow, with zero components: {worst:.1e}")
assert worst < RESIDUAL_TOLERANCE

# %%
NUMERIC_CASES = {
    # name: (h, k, g, length)
    "drift": (0.0, 0.0, 1.0, 1.3),
    "bend": (0.2, 0.0, 1.0, 1.5),
    "quad k>0": (0.0, 2.0, float(np.sqrt(2.0)), 0.4),
    "quad k<0": (0.0, -2.0, float(np.sqrt(2.0)), 0.4),
}
NUMERIC_VALUES = {name: {h: hn, g: gn, gamma0: GAMMA0_NUM, L: ln} for name, (hn, _kn, gn, ln) in NUMERIC_CASES.items()}


# Check 3: Taylor expansion of the factorized map through degree three, composed exactly with float coefficients.
MAX_DEGREE = 3


def truncate(expr: sp.Expr) -> sp.Expr:
    """Drop the monomials of u0 of total degree above MAX_DEGREE."""
    poly = sp.Poly(sp.expand(expr), *u0_list)
    return sum((coeff * monomial_expr(m) for m, coeff in poly.terms() if sum(m) <= MAX_DEGREE), sp.Integer(0))


def lie_series_vector(generator: sp.Expr, degree: int) -> sp.Matrix:
    """u + {A, u} (+ 1/2 {A, {A, u}} for a cubic generator), as a vector of polynomials in the entrance variables."""
    first = [poisson(generator, u0[i]) for i in range(N_STATE)]
    if degree == 3:
        second = [poisson(generator, first[i]) for i in range(N_STATE)]
        return sp.Matrix([u0[i] + first[i] + second[i] / 2 for i in range(N_STATE)])
    return sp.Matrix([u0[i] + first[i] for i in range(N_STATE)])


def taylor_of_factorized(name: str) -> sp.Matrix:
    """Truncated composition of the factors of an element, parameters set to the numerical values."""
    cubic, quartic = FACTORS[name]
    values = NUMERIC_VALUES[name]
    current = sp.Matrix(u0_list)
    for degree, factors in ((3, cubic), (4, quartic)):
        for exps, coeff in factors:
            generator = sp.Float(float(coeff.subs(values))) * monomial_expr(exps)
            series = lie_series_vector(generator, degree)
            current = sp.Matrix([truncate(series[i].subs(dict(zip(u0_list, current)), simultaneous=True))
                                 for i in range(N_STATE)])
    return current


def taylor_of_lie_map(name: str) -> sp.Matrix:
    """u + {F_3, u} + {F_4, u} + 1/2 {F_3, {F_3, u}} of [2026-008], with numerical parameters."""
    f3, f4 = (expr.subs(NUMERIC_VALUES[name]) for expr in GENERATORS[name])
    first = [poisson(f3, u0[i]) for i in range(N_STATE)]
    return sp.Matrix([u0[i] + first[i] + poisson(f4, u0[i]) + poisson(f3, first[i]) / 2 for i in range(N_STATE)])


for name in ELEMENTS:
    difference = (taylor_of_factorized(name) - taylor_of_lie_map(name)).applyfunc(truncate)
    coefficients = [abs(float(c)) for i in range(N_STATE) for _m, c in sp.Poly(sp.expand(difference[i]), *u0_list).terms()]
    largest = max(coefficients, default=0.0)
    print(f"{name:9s} factorized minus Lie map through degree three: largest coefficient {largest:.1e}")
    assert largest < RESIDUAL_TOLERANCE

# %%
# Numerical evaluation of the factorized map and its Jacobian.
M_funcs = {name: np.array(ELEMENTS[name][0](L).subs(NUMERIC_VALUES[name]).evalf(), dtype=float)
           for name in ELEMENTS}
FACTOR_LIST = {}
for name in ELEMENTS:
    cubic, quartic = FACTORS[name]
    values = NUMERIC_VALUES[name]
    # exp(:A:) is the unit-time flow of the Hamiltonian -A.
    FACTOR_LIST[name] = [(exps, -float(coeff.subs(values))) for exps, coeff in (*cubic, *quartic)]


def factorized_map(name: str, u_start: np.ndarray) -> tuple:
    """Return M exp(:F:) u0 as the product of the monomial flows, and its Jacobian."""
    u = np.array(u_start, dtype=float)
    jac = np.eye(N_STATE)
    for exps, coefficient in FACTOR_LIST[name]:
        jac = np.array(FLOW_JAC[exps](*u, coefficient, 1.0), dtype=float) @ jac
        u = np.array(FLOW_FUNC[exps](*u, coefficient, 1.0), dtype=float).reshape(N_STATE)
    return M_funcs[name] @ u, M_funcs[name] @ jac


def defect(jac: np.ndarray) -> float:
    """Largest entry of D^T J D - J."""
    return float(np.max(np.abs(jac.T @ J_sym_np @ jac - J_sym_np)))


# Check 4: symplecticity, compared with the Taylor map of [2026-007].
taylor_funcs = {}
for name in ELEMENTS:
    f3, f4 = (expr.subs(NUMERIC_VALUES[name]) for expr in GENERATORS[name])
    first = sp.Matrix([poisson(f3, u0[i]) for i in range(N_STATE)])
    second = sp.Matrix([poisson(f4, u0[i]) + poisson(f3, first[i]) / 2 for i in range(N_STATE)])
    w_total = sp.Matrix(M_funcs[name].tolist()) * (first + second)
    taylor_funcs[name] = (sp.lambdify(u0_list, w_total, "numpy"),
                          sp.lambdify(u0_list, w_total.jacobian(u0), "numpy"))
for name in ELEMENTS:
    row = []
    for amplitude in (AMPLITUDE, LARGE_AMPLITUDE):
        u_start = amplitude * ENTRANCE_DIRECTION
        _u, jac = factorized_map(name, u_start)
        taylor_jac = M_funcs[name] + np.array(taylor_funcs[name][1](*u_start), dtype=float)
        row.append((amplitude, defect(jac), defect(taylor_jac)))
        assert defect(jac) < SYMPLECTIC_TOLERANCE
    print(f"{name:9s} defect at a={row[0][0]:.0e}: factorized {row[0][1]:.1e}, Taylor {row[0][2]:.1e}; "
          f"at a={row[1][0]:.0e}: factorized {row[1][1]:.1e}, Taylor {row[1][2]:.1e}")

# %%
# Check 5: accuracy against the flow of -F and against the exact EOM.
lie_flow_funcs = {}
for name in ELEMENTS:
    big_f = sum((expr.subs(NUMERIC_VALUES[name]) for expr in GENERATORS[name]), sp.Integer(0))
    rhs_lie = hamilton_rhs(-big_f, u0_list)
    lie_flow_funcs[name] = sp.lambdify(u0_list, rhs_lie, "numpy")

R_exact = sp.sqrt(1 + 2 * d + (1 - 1 / gamma0**2) * d**2 - px**2 - py**2)
H_exact = -(1 + h * x_) * R_exact + d + h * (x_ + h * x_**2 / 2) + k_sym * (x_**2 - y_**2) / 2
rhs_exact_func = sp.lambdify([*state, h, k_sym, gamma0], list(hamilton_rhs(H_exact, state)), "numpy")


def errors(name: str, u_start: np.ndarray) -> tuple:
    """Errors of the factorized map against the flow of -F, the exact EOM, and the Taylor map."""
    h_num, k_num, _g_num, length = NUMERIC_CASES[name]
    u_fact, _jac = factorized_map(name, u_start)
    sol = solve_ivp(lambda _s, u: rhs_exact_func(*u, h_num, k_num, GAMMA0_NUM), (0.0, length), u_start,
                    rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    sol_lie = solve_ivp(lambda _t, u: np.asarray(lie_flow_funcs[name](*u), dtype=float).reshape(N_STATE),
                        (0.0, 1.0), u_start, rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    u_lie = M_funcs[name] @ sol_lie.y[:, -1]
    taylor = M_funcs[name] @ u_start + np.array(taylor_funcs[name][0](*u_start), dtype=float).reshape(N_STATE)
    return (float(np.max(np.abs(u_fact - u_lie))), float(np.max(np.abs(u_fact - sol.y[:, -1]))),
            float(np.max(np.abs(u_fact - taylor))))


for name in ELEMENTS:
    err_a = errors(name, AMPLITUDE * ENTRANCE_DIRECTION)
    err_half = errors(name, AMPLITUDE / 2 * ENTRANCE_DIRECTION)
    if name == "drift":
        print(f"{name:9s} vs flow of -F: {err_a[0]:.1e} (the factors commute, the factorization is exact); "
              f"vs exact EOM ratio {err_a[1] / err_half[1]:.2f}")
        assert err_a[0] < COMMUTING_TOLERANCE
    else:
        ratios = [a / b for a, b in zip(err_a, err_half)]
        print(f"{name:9s} vs flow of -F: {err_a[0]:.2e} (ratio {ratios[0]:.2f}); vs exact EOM: {err_a[1]:.2e} "
              f"(ratio {ratios[1]:.2f}); vs Taylor map: {err_a[2]:.2e} (ratio {ratios[2]:.2f})")
        assert abs(ratios[0] - 16.0) < 16.0 * RATIO_TOLERANCE
        assert abs(ratios[2] - 16.0) < 16.0 * RATIO_TOLERANCE
    assert abs(err_a[1] / err_half[1] - 16.0) < 16.0 * RATIO_TOLERANCE

# Entrance vectors with vanishing components: no division by zero, same accuracy.
for name in ELEMENTS:
    u_start = AMPLITUDE * ENTRANCE_DIRECTION * np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    err = errors(name, u_start)
    print(f"{name:9s} zero components (x_0 = p_y0 = delta_0 = 0): vs flow of -F {err[0]:.1e}, vs exact EOM {err[1]:.1e}")
    assert err[0] < ZERO_PATTERN_TOLERANCE and err[1] < ZERO_PATTERN_TOLERANCE

# %% [markdown]
# ## 5. Summary and open points
#
# 1. The exponential of the generator of [2026-008] factorizes into monomial Lie maps,
#    $\exp({:}F_3 + F_4{:}) \approx \prod_i \exp({:}A_i{:})\prod_j\exp({:}c_j n_j{:})$ with the quartic correction
#    $C_4 = F_4 - \tfrac{1}{2}\sum_{i<j}\{A_i, A_j\}$, which depends on the order of the cubic factors. The neglected terms
#    have degree five in the generator.
# 2. The flow of one monomial Hamiltonian is a closed form built from polynomials, exponentials, and rational powers.
#    The expressions need no division by the entrance coordinates.
# 3. The factorized map is a closed-form, exactly symplectic transfer map. Its Taylor expansion through degree three is the
#    map of [2026-007], and its accuracy is $a^4$ against the exact EOM.
# 4. The drift space factorizes exactly, because its monomials commute.
# 5. The sizes: 9 factors for the drift space, 35 for the bend, and 33 for each quadrupole.
#
# Open points (not covered here):
#
# - Choosing the order of the factors to reduce the number of factors or the size of the neglected degree-five terms, and
#   merging the factors of one monomial type.
# - Concatenating the factorized maps of the elements of a ring, and the cost of tracking compared with a symplectic
#   integrator of $H_\mathrm{eff}$.
# - Degree-five generator terms, sextupole and octupole terms, and fringe fields.

# %% [markdown]
# ## License
#
# The narrative text in this notebook is licensed under
# [CC BY 4.0](../../LICENSES/CC-BY-4.0.txt). Code is licensed under GPL-3.0-or-later.
# See [LICENSING.md](../../LICENSING.md).
