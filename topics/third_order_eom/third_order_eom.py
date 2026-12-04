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
# - File: `topics/third_order_eom/third_order_eom.py`
# - Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
# - SPDX-License-Identifier: GPL-3.0-or-later
# - Licensed under GPL-3.0-or-later; see LICENSE. Provided WITHOUT ANY WARRANTY.

# %% [markdown]
# # Canonical equations of motion expanded to third order in curvilinear coordinates
#
# Memo 2026-006
#
# [2026-003] expanded the canonical equations of motion (EOM) to second order. This memo goes one order further:
# the exact Hamiltonian of [2026-001, Sec. 10] is expanded to fourth order in the deviations
# $(x, p_x, y, p_y, \delta)$, so that the EOM are exact through third order. The question is whether the truncated
# EOM are still symplectic, that is, whether the flow they generate preserves the symplectic form.
#
# Scope:
# - Same assumptions and conventions as [2026-003]: static magnetic fields ($\delta' = 0$), dipole, quadrupole (normal $k$
#   and skew $\grave{k}$), sextupole ($k_2$, $\grave{k}_2$), and octupole ($k_3$, $\grave{k}_3$) fields in the gauge
#   $A_x = A_y = 0$, $z = s - \beta_0 c\,t$, $\delta = (E - E_0)/(\beta_0 c P_0)$, $h > 0$ when the center of
#   curvature lies inside, $k > 0$ focuses in $x$.
# - The potential terms of the dipole and quadrupole are exactly quadratic in $x$ and $y$ [2026-001, Sec. 10], so
#   they give no fourth-order terms. The sextupole potential is cubic and belongs to $H_3$ [2026-003], and the octupole
#   potential [2026-001, Sec. 12] is quartic and gives the fourth-order term $V_\mathrm{oct}$ of $H_4$.
# - Only the EOM are treated. Third-order transfer maps are not covered here.
#
# Every result is verified with sympy and numerically against the exact EOM.

# %%
import numpy as np
import sympy as sp
from IPython.display import display
from scipy.integrate import solve_ivp

h = sp.Symbol("h", real=True)
k = sp.Symbol("k", real=True)
k_skew = sp.Symbol(r"\grave{k}", real=True)
k2, k3 = sp.symbols("k_2 k_3", real=True)
k2_skew = sp.Symbol(r"\grave{k}_2", real=True)
k3_skew = sp.Symbol(r"\grave{k}_3", real=True)
gamma0 = sp.Symbol("gamma_0", positive=True)
eps = sp.Symbol("epsilon", positive=True)  # bookkeeping parameter: the order of a term is its power of epsilon
x_, px, y_, py, z_s, d = sp.symbols("x p_x y p_y z delta", real=True)
state = [x_, px, y_, py, z_s, d]
state_names = ["x", "p_x", "y", "p_y", "z", r"\delta"]
N_DOF = 3  # degrees of freedom: (x, p_x), (y, p_y), (z, delta)

# Numerical constants of the checks at the end.
BETA0_NUM = 0.9
GAMMA0_NUM = float(1.0 / np.sqrt(1.0 - BETA0_NUM**2))
H_NUM, K_NUM, K_SKEW_NUM, LENGTH_NUM = 0.2, 0.5, 0.3, 1.0
K2_NUM, K2_SKEW_NUM = 3.0, -2.0  # sextupole strengths [m^-3]
K3_NUM, K3_SKEW_NUM = 40.0, 25.0  # octupole strengths [m^-4]
AMPLITUDE = 2.0e-3
ENTRANCE_DIRECTION = np.array([1.0, -0.7, 0.5, 0.3, 0.2, 0.8])  # generic direction of the entrance vector
ODE_RTOL = 1.0e-12
ODE_ATOL = 1.0e-16
RATIO_TOLERANCE = 0.15  # relative tolerance on the expected error ratios 4, 8, and 16
SYMPLECTIC_TOLERANCE = 1.0e-12  # allowed symplectic defect of an integrated Hamiltonian flow
CONTROL_MARGIN = 1.0e3  # the negative control must exceed the tolerance by at least this factor
PARAMS_NUM = (H_NUM, K_NUM, GAMMA0_NUM, K_SKEW_NUM, K2_NUM, K2_SKEW_NUM, K3_NUM, K3_SKEW_NUM)  # order of `args`

# %% [markdown]
# ## 2. Expansion of the Hamiltonian to fourth order
#
# The exact Hamiltonian of [2026-001, Sec. 12] is
#
# $$
# H = -(1 + hx)\,R + \delta + h\Big(x + \tfrac{1}{2} h x^2\Big) + \tfrac{1}{2} k\,(x^2 - y^2) + \grave{k}\,xy
#     + V_\mathrm{sext} + V_\mathrm{oct},
# \qquad R = \sqrt{1 + 2\delta + \beta_0^2\delta^2 - p_x^2 - p_y^2}.
# $$
#
# Scale every deviation by $\epsilon$ and expand in $\epsilon$. With $p_\perp^2 = p_x^2 + p_y^2$ and
# $1 - \beta_0^2 = 1/\gamma_0^2$, the square root through fourth order is
#
# $$
# R = 1 + \delta - \frac{p_\perp^2}{2} - \frac{\delta^2}{2\gamma_0^2}
#     + \frac{\delta\,p_\perp^2}{2} + \frac{\delta^3}{2\gamma_0^2}
#     - \frac{1}{8}\Big(p_\perp^2 + \frac{\delta^2}{\gamma_0^2}\Big)
#       \Big(p_\perp^2 + \Big(4 + \frac{1}{\gamma_0^2}\Big)\delta^2\Big) + O(5).
# $$
#
# The terms up to third order are those of [2026-003, Sec. 2]. The multipole potentials are
#
# $$
# V_\mathrm{sext} = \tfrac{1}{6}\Big[k_2\,(x^3 - 3xy^2) + \grave{k}_2\,(3x^2 y - y^3)\Big], \qquad
# V_\mathrm{oct} = \tfrac{1}{24}\Big[k_3\,(x^4 - 6x^2 y^2 + y^4) + \grave{k}_3\,(4x^3 y - 4xy^3)\Big].
# $$

# %%
R_exact = sp.sqrt(1 + 2 * d + (1 - 1 / gamma0**2) * d**2 - px**2 - py**2)
V_sext = (k2 * (x_**3 - 3 * x_ * y_**2) + k2_skew * (3 * x_**2 * y_ - y_**3)) / 6
V_oct = (k3 * (x_**4 - 6 * x_**2 * y_**2 + y_**4) + k3_skew * (4 * x_**3 * y_ - 4 * x_ * y_**3)) / 24
H_full = (-(1 + h * x_) * R_exact + d + h * (x_ + h * x_**2 / 2) + k * (x_**2 - y_**2) / 2 + k_skew * x_ * y_
          + V_sext + V_oct)

scale = {x_: eps * x_, px: eps * px, y_: eps * y_, py: eps * py, d: eps * d}
ORDER = 5  # keep terms up to epsilon^4
R_series = sp.expand(sp.series(R_exact.subs(scale), eps, 0, ORDER).removeO())

p_sq = px**2 + py**2
q_sq = p_sq + d**2 / gamma0**2  # combination that appears in every higher-order term
R_text = (
    1 + eps * d - eps**2 * (p_sq / 2 + d**2 / (2 * gamma0**2))
    + eps**3 * (d * p_sq / 2 + d**3 / (2 * gamma0**2))
    - eps**4 * q_sq * (p_sq + (4 + 1 / gamma0**2) * d**2) / 8
)
display(sp.Eq(sp.Symbol("R"), R_text))
assert sp.simplify(R_series - sp.expand(R_text)) == 0

# %% [markdown]
# Substituting the series gives $H = H_0 + H_1 + H_2 + H_3 + H_4 + \dots$, where $H_n$ is homogeneous of degree
# $n$ in the deviations. $H_0 = -1$ is a constant, $H_1 = 0$, and $H_2$ and $H_3$ are the quadratic and cubic parts
# of [2026-003, Sec. 2], including the skew quadrupole and the sextupole. The new quartic part is
#
# $$
# H_4 = \frac{1}{8}\Big(p_\perp^2 + \frac{\delta^2}{\gamma_0^2}\Big)
#       \Big(p_\perp^2 + \Big(4 + \frac{1}{\gamma_0^2}\Big)\delta^2 - 4\,hx\,\delta\Big) + V_\mathrm{oct}.
# $$
#
# The curvature $h$ enters only through $-4hx\delta$, from the product of $hx$ in the factor $1 + hx$ with the
# third-order part of $R$. The only quartic term in $x$ and $y$ alone is the octupole potential, because the other
# potential terms are at most cubic. The skew quadrupole term $\grave{k}\,xy$ is part of $H_2$ and the sextupole
# potential is part of $H_3$.

# %%
H_series = sp.expand(sp.series(H_full.subs(scale), eps, 0, ORDER).removeO())
H0, H1, H2, H3, H4 = (H_series.coeff(eps, n) for n in range(ORDER))
assert H0 == -1
assert H1 == 0

# H_2 and H_3 are the results of [2026-003, Sec. 2].
H2_text = (p_sq / 2 + (h**2 + k) * x_**2 / 2 - k * y_**2 / 2 + k_skew * x_ * y_ - h * x_ * d
           + d**2 / (2 * gamma0**2))
H3_text = (h * x_ - d) * (p_sq / 2 + d**2 / (2 * gamma0**2)) + V_sext
H4_text = q_sq * (p_sq + (4 + 1 / gamma0**2) * d**2 - 4 * h * x_ * d) / 8 + V_oct
assert sp.simplify(H2 - H2_text) == 0
assert sp.simplify(H3 - H3_text) == 0
display(sp.Eq(sp.Symbol("H_4"), H4_text))
assert sp.simplify(H4 - H4_text) == 0

# The only quartic term in x and y alone is the octupole potential.
assert sp.simplify(H4_text.subs({px: 0, py: 0, d: 0}) - V_oct) == 0

# %% [markdown]
# ## 3. Equations of motion through third order
#
# Hamilton's equations with $H_2 + H_3 + H_4$ give the EOM through third order. Write
# $u' = f_1(u) + f_2(u) + f_3(u)$, where $f_n$ comes from $H_{n+1}$ and is homogeneous of degree $n$. The parts
# $f_1$ and $f_2$ are the linear and second-order EOM of [2026-003, Sec. 3], including the skew quadrupole and the
# sextupole. The third-order part is
#
# $$
# \begin{aligned}
# x'_{(3)} &= p_x\Big[\frac{p_\perp^2}{2} + \Big(1 + \frac{1}{2\gamma_0^2}\Big)\delta^2 - hx\,\delta\Big], \\
# p'_{x(3)} &= \frac{h\,\delta}{2}\Big(p_\perp^2 + \frac{\delta^2}{\gamma_0^2}\Big)
#              - \tfrac{1}{6}\big[k_3\,(x^3 - 3xy^2) + \grave{k}_3\,(3x^2 y - y^3)\big], \\
# y'_{(3)} &= p_y\Big[\frac{p_\perp^2}{2} + \Big(1 + \frac{1}{2\gamma_0^2}\Big)\delta^2 - hx\,\delta\Big], \\
# p'_{y(3)} &= \tfrac{1}{6}\big[k_3\,(3x^2 y - y^3) - \grave{k}_3\,(x^3 - 3xy^2)\big], \\
# z'_{(3)} &= \Big(1 + \frac{1}{2\gamma_0^2}\Big)\delta\,p_\perp^2 + \Big(\frac{2}{\gamma_0^2} + \frac{1}{2\gamma_0^4}\Big)\delta^3
#            - \frac{h\,x}{2}\Big(p_\perp^2 + \frac{3\delta^2}{\gamma_0^2}\Big), \\
# \delta'_{(3)} &= 0 .
# \end{aligned}
# $$

# %%
def hamilton_rhs(hamiltonian: sp.Expr) -> list:
    """Right-hand sides of Hamilton's equations for the pairs (x, p_x), (y, p_y), (z, delta)."""
    return [sp.diff(hamiltonian, px), -sp.diff(hamiltonian, x_), sp.diff(hamiltonian, py), -sp.diff(hamiltonian, y_),
            sp.diff(hamiltonian, d), -sp.diff(hamiltonian, z_s)]


f1 = hamilton_rhs(H2)
f2 = hamilton_rhs(H3)
f3 = hamilton_rhs(H4)

radial = p_sq / 2 + (1 + 1 / (2 * gamma0**2)) * d**2 - h * x_ * d
f3_text = [
    px * radial,
    h * d * q_sq / 2 - (k3 * (x_**3 - 3 * x_ * y_**2) + k3_skew * (3 * x_**2 * y_ - y_**3)) / 6,
    py * radial,
    (k3 * (3 * x_**2 * y_ - y_**3) - k3_skew * (x_**3 - 3 * x_ * y_**2)) / 6,
    (1 + 1 / (2 * gamma0**2)) * d * p_sq + (2 / gamma0**2 + 1 / (2 * gamma0**4)) * d**3
    - h * x_ * (p_sq + 3 * d**2 / gamma0**2) / 2,
    sp.Integer(0),
]
for name, computed, text in zip(state_names, f3, f3_text):
    display(sp.Eq(sp.Symbol(f"{name}'_{{(3)}}"), text))
    assert sp.simplify(computed - text) == 0

# %% [markdown]
# Reading of the third-order terms:
#
# - $x' = (1 + hx)\,p_x/R$ and $y' = (1 + hx)\,p_y/R$ are exact, so $x'$ and $y'$ are $p_x$ and $p_y$ times one
#   common scalar. The degree-two part of that scalar (which gives the third-order term) contains $p_\perp^2/2$ (the slope expansion of $1/R$),
#   $(1 + 1/(2\gamma_0^2))\,\delta^2$, and the cross term $-hx\,\delta$ from $(1 + hx)\,(-\delta)$.
# - $p_y'$ gets no third-order term from $R$, and $\delta' = 0$. The only third-order forces from the potentials are
#   those of the octupole, which are cubic in $x$ and $y$ and enter $p_x'$ and $p_y'$.
# - $p_x'$ gains $h\,\delta\,(p_\perp^2 + \delta^2/\gamma_0^2)/2$, which couples the sagitta term of
#   [2026-003, Sec. 3] to the energy deviation.

# %% [markdown]
# ## 4. Symplecticity of the truncated equations of motion
#
# Order the state as $u = (x, p_x, y, p_y, z, \delta)$ and let
# $S = \operatorname{diag}(S_2, S_2, S_2)$ with $S_2 = \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}$, so that
# Hamilton's equations read $u' = S\,\nabla_u H$. For any Hamiltonian $H$ the Jacobian of the right-hand side is
# $Df = S\,H_{uu}$ with the symmetric Hessian $H_{uu}$. Since $S^{\mathsf T} S = 1$ and $S S = -1$,
#
# $$
# Df^{\mathsf T} S + S\,Df = H_{uu}\,S^{\mathsf T} S + S S\,H_{uu} = H_{uu} - H_{uu} = 0 .
# $$
#
# The flow Jacobian $J(s) = \partial u(s)/\partial u(0)$ obeys $J' = Df\,J$ with $J(0) = 1$, hence
#
# $$
# \frac{d}{ds}\big(J^{\mathsf T} S J\big) = J^{\mathsf T}\big(Df^{\mathsf T} S + S\,Df\big)J = 0
# \quad\Rightarrow\quad J^{\mathsf T} S J = S .
# $$
#
# So the flow of a right-hand side is symplectic exactly when $Df^{\mathsf T} S + S\,Df = 0$ holds for it.
#
# The EOM through third order are Hamilton's equations of the polynomial $H_2 + H_3 + H_4$, because the
# derivative lowers the degree by one and $f_n$ comes from $H_{n+1}$. They therefore satisfy the condition
# **exactly**, and the truncated EOM are symplectic. Because the condition is linear and $Df_n$ is homogeneous of
# degree $n - 1$, it also holds separately for each order $f_n$.

# %%
S2 = sp.Matrix([[0, 1], [-1, 0]])
S_mat = sp.diag(*([S2] * N_DOF))


def symplectic_defect(rhs: list) -> sp.Matrix:
    """Return Df^T S + S Df for a right-hand side `rhs`; it vanishes when the flow is symplectic."""
    jac = sp.Matrix(rhs).jacobian(state)
    return (jac.T * S_mat + S_mat * jac).applyfunc(sp.expand)


zero_matrix = sp.zeros(2 * N_DOF, 2 * N_DOF)
for order, f_n in enumerate((f1, f2, f3), start=1):
    assert symplectic_defect(f_n) == zero_matrix, order
f_third = [a + b + c for a, b, c in zip(f1, f2, f3)]
assert symplectic_defect(f_third) == zero_matrix
display(sp.Eq(sp.Symbol(r"Df^T S + S\,Df"), zero_matrix))

# %% [markdown]
# ### A negative control
#
# The test must be able to fail. Drop only the third-order term of $p_x'$ and keep every other term. The remaining
# right-hand side is still correct through second order, and it is still correct through third order in five of
# the six equations, but it is no longer a Hamiltonian vector field: the defect does not vanish. Its lowest
# degree is two, the degree of the derivative of the dropped term.

# %%
f_bad = list(f_third)
f_bad[1] = f1[1] + f2[1]  # p_x' without its third-order part
defect_bad = symplectic_defect(f_bad)
assert defect_bad != zero_matrix
display(sp.Eq(sp.Symbol(r"\mathrm{defect}"), defect_bad))
# Since the full defect vanishes, the control defect is minus the defect of the dropped term alone.
dropped_vec = [sp.Integer(0)] * (2 * N_DOF)
dropped_vec[1] = f3[1]
assert (defect_bad + symplectic_defect(dropped_vec)) == zero_matrix
# Every nonzero entry is homogeneous of degree two.
for entry in defect_bad:
    if entry != 0:
        poly = sp.Poly(entry, *state)
        assert poly.is_homogeneous and poly.total_degree() == 2

# %% [markdown]
# ## 5. Checks
#
# 1. Exact EOM versus expansion: the series of the exact right-hand sides in $\epsilon$ agrees with
#    $\epsilon f_1 + \epsilon^2 f_2 + \epsilon^3 f_3$ through $\epsilon^3$.
# 2. Numerical scaling. Integrate the exact EOM and the EOM truncated at each order for the amplitude $a$ and for
#    $a/2$ over a magnet with $h = 0.2$, $k = 0.5$, $\grave{k} = 0.3$, $k_2 = 3$, $\grave{k}_2 = -2$, $k_3 = 40$,
#    $\grave{k}_3 = 25$, $L = 1$, $\gamma_0 = 1/\sqrt{1 - 0.9^2}$. The errors of the
#    linear, second-order, and third-order EOM must scale as $a^2$, $a^3$, and $a^4$ (ratios 4, 8, and 16).
# 3. Numerical symplecticity. Integrate the variational equation $J' = Df\,J$ together with the state and measure
#    the symplectic defect $\max\lvert J^{\mathsf T} S J - S\rvert$ of the flow. It stays at the level of the
#    integration error for the third-order EOM, and it is of the size of the amplitude squared for the negative
#    control.

# %%
rhs_exact = hamilton_rhs(H_full)
for name, exact, a, b, c in zip(state_names, rhs_exact, f1, f2, f3):
    series_exact = sp.expand(sp.series(exact.subs(scale), eps, 0, 4).removeO())
    assert sp.simplify(series_exact - (eps * a + eps**2 * b + eps**3 * c)) == 0, name
display(sp.Eq(sp.Symbol(r"u'_{exact}"),
              sp.Symbol(r"\epsilon f_1 + \epsilon^2 f_2 + \epsilon^3 f_3 + O(\epsilon^4)")))

# %%
args = [*state, h, k, gamma0, k_skew, k2, k2_skew, k3, k3_skew]
rhs_funcs = {
    "exact": sp.lambdify(args, rhs_exact, "numpy"),
    "linear": sp.lambdify(args, f1, "numpy"),
    "second": sp.lambdify(args, [a + b for a, b in zip(f1, f2)], "numpy"),
    "third": sp.lambdify(args, f_third, "numpy"),
}
rhs_bad_func = sp.lambdify(args, f_bad, "numpy")


def integrate(rhs_func, amplitude: float) -> np.ndarray:
    """Integrate an EOM right-hand side over the magnet and return the final state."""
    u_start = amplitude * ENTRANCE_DIRECTION

    def rhs(_s: float, u: np.ndarray) -> list:
        return rhs_func(*u, *PARAMS_NUM)

    sol = solve_ivp(rhs, (0.0, LENGTH_NUM), u_start, rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    return sol.y[:, -1]


def errors(amplitude: float) -> dict:
    """Max errors of the truncated EOM with respect to the exact EOM."""
    u_exact = integrate(rhs_funcs["exact"], amplitude)
    return {name: np.max(np.abs(integrate(func, amplitude) - u_exact)) for name, func in rhs_funcs.items()
            if name != "exact"}


err_a = errors(AMPLITUDE)
err_half = errors(AMPLITUDE / 2)
expected_ratio = {"linear": 4.0, "second": 8.0, "third": 16.0}
for name, expected in expected_ratio.items():
    ratio = err_a[name] / err_half[name]
    print(f"{name:>6}: error {err_a[name]:.2e} (a) and {err_half[name]:.2e} (a/2), ratio {ratio:.2f}, expected {expected}")
    assert abs(ratio - expected) < expected * RATIO_TOLERANCE, name
assert err_a["third"] < err_a["second"] < err_a["linear"]

# %%
jac_expr = sp.Matrix(rhs_exact).jacobian(state)
jac_funcs = {
    "exact": sp.lambdify(args, jac_expr, "numpy"),
    "third": sp.lambdify(args, sp.Matrix(f_third).jacobian(state), "numpy"),
    "control": sp.lambdify(args, sp.Matrix(f_bad).jacobian(state), "numpy"),
}
S_num = np.array(S_mat.tolist(), dtype=float)
N_STATE = 2 * N_DOF


def symplectic_defect_numeric(rhs_func, jac_func, amplitude: float) -> float:
    """Integrate the state and the flow Jacobian J and return max |J^T S J - S|."""
    u_start = amplitude * ENTRANCE_DIRECTION
    start = np.concatenate([u_start, np.eye(N_STATE).ravel()])

    def rhs(_s: float, w: np.ndarray) -> np.ndarray:
        u, flow = w[:N_STATE], w[N_STATE:].reshape(N_STATE, N_STATE)
        du = np.asarray(rhs_func(*u, *PARAMS_NUM), dtype=float)
        dflow = np.asarray(jac_func(*u, *PARAMS_NUM), dtype=float) @ flow
        return np.concatenate([du, dflow.ravel()])

    sol = solve_ivp(rhs, (0.0, LENGTH_NUM), start, rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    flow = sol.y[N_STATE:, -1].reshape(N_STATE, N_STATE)
    return float(np.max(np.abs(flow.T @ S_num @ flow - S_num)))


defect_third = symplectic_defect_numeric(rhs_funcs["third"], jac_funcs["third"], AMPLITUDE)
defect_exact = symplectic_defect_numeric(rhs_funcs["exact"], jac_funcs["exact"], AMPLITUDE)
defect_control = symplectic_defect_numeric(rhs_bad_func, jac_funcs["control"], AMPLITUDE)
defect_control_half = symplectic_defect_numeric(rhs_bad_func, jac_funcs["control"], AMPLITUDE / 2)
print(f"symplectic defect: third order {defect_third:.2e}, exact {defect_exact:.2e}")
print(f"negative control: {defect_control:.2e} (a), {defect_control_half:.2e} (a/2)")
assert defect_third < SYMPLECTIC_TOLERANCE
assert defect_exact < SYMPLECTIC_TOLERANCE
assert defect_control > CONTROL_MARGIN * SYMPLECTIC_TOLERANCE
assert abs(defect_control / defect_control_half - 4.0) < 4.0 * RATIO_TOLERANCE  # defect scales as a^2

# %% [markdown]
# ## 6. Summary and open points
#
# 1. $H = H_2 + H_3 + H_4 + \dots$ with the new quartic part
#    $H_4 = \tfrac{1}{8}\big(p_\perp^2 + \delta^2/\gamma_0^2\big)\big(p_\perp^2 + (4 + 1/\gamma_0^2)\,\delta^2
#    - 4hx\delta\big) + V_\mathrm{oct}$.
# 2. The EOM through third order are listed in Section 3. The third-order terms come from the square root $R$, the
#    curvature factor $1 + hx$, and the octupole; the dipole, quadrupole, and sextupole potentials add none to
#    $H_4$.
# 3. The truncated EOM are symplectic **exactly**, order by order, because they are Hamilton's equations of the
#    truncated polynomial $H_2 + H_3 + H_4$. This is confirmed symbolically ($Df^{\mathsf T} S + S\,Df = 0$) and
#    numerically (defect at the integration error), and the test fails for a right-hand side with one term
#    dropped.
# 4. The error scaling $a^2 \to a^3 \to a^4$ confirms the expansion.
#
# Open points (not covered here):
#
# - Third-order transfer maps (the tensor $U_{ijkl}$). Even though the flow of the truncated EOM is symplectic, a
#   map truncated at third order in the Taylor sense is symplectic only up to terms of higher order. Making it
#   exactly symplectic needs a Lie-algebraic or generating-function representation.
# - Curvature corrections to the quadrupole, sextupole, and octupole terms, which are neglected in [2026-001], and RF.

# %% [markdown]
# ## License
#
# The narrative text in this notebook is licensed under
# [CC BY 4.0](../../LICENSES/CC-BY-4.0.txt). Code is licensed under GPL-3.0-or-later.
# See [LICENSING.md](../../LICENSING.md).
