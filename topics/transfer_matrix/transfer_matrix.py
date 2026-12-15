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
# - File: `topics/transfer_matrix/transfer_matrix.py`
# - Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
# - SPDX-License-Identifier: GPL-3.0-or-later
# - Licensed under GPL-3.0-or-later; see LICENSE. Provided WITHOUT ANY WARRANTY.

# %% [markdown]
# # Linear transfer matrices of a drift space, a sector dipole magnet, a quadrupole magnet, a skew quadrupole magnet, a steering magnet, and an offset quadrupole magnet
#
# Memo 2026-002
#
# This memo derives the linear transfer matrix of four basic elements (drift space, sector dipole magnet,
# quadrupole magnet, and skew quadrupole magnet) from the linearized equations of motion (EOM) of the curvilinear-coordinate memo
# [2026-001, Sec. 11], and the affine maps of a steering magnet and of an offset quadrupole magnet, which add a kick to the linear map. The reference orbit is planar and there is no x-y coupling ($\grave{k} = 0$) except in the skew quadrupole magnet, no sextupole, and no octupole.
#
# Scope:
# - Static magnetic fields only (no RF), so $\delta' = 0$.
# - Every element has constant $h$ and $k$ along its length. Fringe fields are ignored (hard-edge model).
# - The sector dipole magnet has end faces perpendicular to the reference orbit, so there is no edge focusing.
# - The skew quadrupole magnet has $h = k = 0$ and $\grave{k} \neq 0$.
# - The offset quadrupole magnet is a quadrupole magnet ($h = 0$, $k \neq 0$) whose center is displaced by
#   $(\Delta_x, \Delta_y)$ from the reference orbit.
# - The steering magnet is a straight element ($h = 0$, $k = 0$) with a uniform field, and its kick is treated to
#   first order, like the deviations.
# - The phase-space vector is $\mathbf{u} = (x, p_x, y, p_y, z, \delta)^\mathsf{T}$ with the conventions of
#   [2026-001]: $z = s - \beta_0 c\,t$ ($z > 0$ means ahead of the reference particle) and
#   $\delta = (E - E_0)/(\beta_0 c P_0)$. To first order $p_x = x'$ and $p_y = y'$.
#
# References: the results are standard; see [lee2019] and [wiedemann2015]. The page-level content of those references
# was not re-checked while writing this memo. Every result here is verified with sympy and numerically against the
# exact (nonlinear) EOM.

# %%
import numpy as np
import sympy as sp
from IPython.display import display
from scipy.integrate import solve_ivp
from scipy.linalg import expm

# Symbols. L is the running length inside an element: M(L) maps the entrance vector to the vector at distance L.
L = sp.Symbol("L", positive=True)
h = sp.Symbol("h", positive=True)
k = sp.Symbol("k", real=True)
g = sp.Symbol("g", positive=True)  # g = sqrt(|k|) for a quadrupole
beta0 = sp.Symbol("beta_0", positive=True)
gamma0 = sp.Symbol("gamma_0", positive=True)
x_, px, y_, py, z_s, d = sp.symbols("x p_x y p_y z delta", real=True)
state = [x_, px, y_, py, z_s, d]
# Entrance values (initial condition of an element).
x0, px0, y0, py0, z0, d0 = sp.symbols("x_0 p_{x0} y_0 p_{y0} z_0 delta_0", real=True)
u0 = sp.Matrix([x0, px0, y0, py0, z0, d0])

# Numerical constants used by the checks below.
BETA0_NUM = 0.9
AMPLITUDE = 1.0e-6  # amplitude of the initial vector for the comparison with the exact EOM
REL_TOL_EXACT = 1.0e-4  # nonlinear corrections are O(AMPLITUDE), so a relative tolerance of 1e-4 is generous
ODE_RTOL = 1.0e-12
ODE_ATOL = 1.0e-15
ENTRANCE_DIRECTION = np.array([1.0, -0.7, 0.5, 0.3, 0.2, 0.8])  # generic direction of the entrance vector

# %% [markdown]
# ## 2. Transfer matrix
#
# The linearized EOM of [2026-001, Sec. 11] with $\grave{k} = 0$ are
#
# $$
# x'' + (h^2 + k)\,x = h\,\delta, \qquad y'' - k\,y = 0, \qquad
# z' = -h\,x + \frac{\delta}{\gamma_0^2}, \qquad \delta' = 0 .
# $$
#
# In matrix form $\mathbf{u}' = \mathbf{A}\,\mathbf{u}$ with
#
# $$
# \mathbf{A} = \begin{pmatrix}
# 0 & 1 & 0 & 0 & 0 & 0 \\
# -(h^2+k) & 0 & 0 & 0 & 0 & h \\
# 0 & 0 & 0 & 1 & 0 & 0 \\
# 0 & 0 & k & 0 & 0 & 0 \\
# -h & 0 & 0 & 0 & 0 & 1/\gamma_0^2 \\
# 0 & 0 & 0 & 0 & 0 & 0
# \end{pmatrix}.
# $$
#
# The matrix is rebuilt here as the Jacobian of the exact EOM at the origin (Hamiltonian of [2026-001, Sec. 10]
# with $\grave{k} = 0$).

# %%
# Exact Hamiltonian with the skew quadrupole coefficient set to zero and the exact EOM [2026-001].
H_full = (-(1 + h * x_) * sp.sqrt(1 + 2 * d + beta0**2 * d**2 - px**2 - py**2) + d
          + h * (x_ + h * x_**2 / 2) + k * (x_**2 - y_**2) / 2)
rhs_exact = [sp.diff(H_full, px), -sp.diff(H_full, x_), sp.diff(H_full, py), -sp.diff(H_full, y_),
             sp.diff(H_full, d), -sp.diff(H_full, z_s)]

state_zero = {x_: 0, px: 0, y_: 0, py: 0, z_s: 0, d: 0}
beta0_of_gamma0 = sp.sqrt(1 - 1 / gamma0**2)  # beta0 expressed with gamma0
A_gen = sp.Matrix(rhs_exact).jacobian(state).subs(state_zero).subs(beta0, beta0_of_gamma0)
A_gen = sp.simplify(A_gen)
A_expected = sp.Matrix([
    [0, 1, 0, 0, 0, 0],
    [-(h**2 + k), 0, 0, 0, 0, h],
    [0, 0, 0, 1, 0, 0],
    [0, 0, k, 0, 0, 0],
    [-h, 0, 0, 0, 0, 1 / gamma0**2],
    [0, 0, 0, 0, 0, 0],
])
display(sp.Eq(sp.Symbol("A"), A_expected))
assert sp.simplify(A_gen - A_expected) == sp.zeros(6, 6)

# %% [markdown]
# The transfer matrix $\mathbf{M}(s)$ of an element maps the entrance vector to the vector at distance $s$:
#
# $$
# \mathbf{u}(s) = \mathbf{M}(s)\,\mathbf{u}(0).
# $$
#
# The equation for $\mathbf{M}$ follows from differentiating this relation with respect to $s$ in two ways. The
# entrance vector $\mathbf{u}(0)$ is constant, so $\mathbf{u}'(s) = \mathbf{M}'(s)\,\mathbf{u}(0)$. On the other hand,
# the EOM give $\mathbf{u}'(s) = \mathbf{A}\,\mathbf{u}(s) = \mathbf{A}\,\mathbf{M}(s)\,\mathbf{u}(0)$. Equating,
#
# $$
# \big(\mathbf{M}'(s) - \mathbf{A}\,\mathbf{M}(s)\big)\,\mathbf{u}(0) = 0 .
# $$
#
# This holds for every $\mathbf{u}(0)$, so the matrix in the parentheses is zero. At $s = 0$ the first relation gives
# $\mathbf{M}(0) = \mathbf{I}$. Hence
#
# $$
# \mathbf{M}' = \mathbf{A}\,\mathbf{M}, \qquad \mathbf{M}(0) = \mathbf{I}.
# $$
#
# This initial-value problem has a unique solution. For constant $\mathbf{A}$ (constant $h$ and $k$) it is the matrix
# exponential
#
# $$
# \mathbf{M}(s) = \exp(\mathbf{A}\,s).
# $$
#
# The matrix of a chain of elements is the product in reverse order, $\mathbf{M}_\mathrm{tot} = \mathbf{M}_n \cdots
# \mathbf{M}_2 \mathbf{M}_1$ with the first element on the right.
#
# Because $\delta' = 0$ and $z$ does not feed back into the other variables, $\mathbf{M}$ is block triangular: the
# vertical plane decouples, and $z$ is obtained by integrating $-h\,x + \delta/\gamma_0^2$ after $x$ is known.

# %%
M_sym, A_sym = sp.Symbol("M"), sp.Symbol("A")
u_s, u_0 = sp.Symbol("u(s)"), sp.Symbol("u(0)")
display(sp.Eq(u_s, M_sym * u_0))
display(sp.Eq(sp.Symbol("u'(s)"), sp.Symbol("M'") * u_0))
display(sp.Eq(sp.Symbol("u'(s)"), A_sym * M_sym * u_0))
display(sp.Eq((sp.Symbol("M'") - A_sym * M_sym) * u_0, 0))
display(sp.Eq(sp.Symbol("M'"), A_sym * M_sym))
display(sp.Eq(M_sym, sp.exp(A_sym * sp.Symbol("s"))))

# %% [markdown]
# ## 3. Symplectic property
#
# Expand the exact Hamiltonian of [2026-001, Sec. 10] with $\grave{k} = 0$ in the deviations $(x, p_x, y, p_y, \delta)$:
# $H = H_0 + H_1 + H_2 + \cdots$, where $H_n$ is homogeneous of degree $n$ (the expansion is carried to third order in
# [2026-003, Sec. 2]). The first terms are
#
# $$
# H_0 = -1, \qquad H_1 = 0, \qquad
# H_2 = \frac{p_x^2 + p_y^2}{2} + \frac{(h^2 + k)\,x^2}{2} - \frac{k\,y^2}{2} - h\,x\,\delta
#       + \frac{\delta^2}{2\gamma_0^2}.
# $$
#
# The constant $H_0$ does not enter the EOM, and $H_1 = 0$ because the reference orbit is an equilibrium. The
# quadratic part $H_2$ gives the linearized EOM, which are therefore Hamiltonian, $\mathbf{u}' = \mathbf{J}\,\nabla H_2$,
# so $\mathbf{A} = \mathbf{J}\,\mathbf{W}$ with the symmetric Hessian $\mathbf{W}$ of $H_2$ and
# $\mathbf{J} = \mathrm{diag}(\mathbf{J}_2, \mathbf{J}_2, \mathbf{J}_2)$, $\mathbf{J}_2 = \begin{pmatrix} 0 & 1 \\ -1 &
# 0 \end{pmatrix}$. With the ordering $\mathbf{u} = (x, p_x, y, p_y, z, \delta)^\mathsf{T}$ the Hessian
# $W_{ij} = \partial^2 H_2/\partial u_i\partial u_j$ is
#
# $$
# \mathbf{W} = \begin{pmatrix}
# h^2 + k & 0 & 0 & 0 & 0 & -h \\
# 0 & 1 & 0 & 0 & 0 & 0 \\
# 0 & 0 & -k & 0 & 0 & 0 \\
# 0 & 0 & 0 & 1 & 0 & 0 \\
# 0 & 0 & 0 & 0 & 0 & 0 \\
# -h & 0 & 0 & 0 & 0 & 1/\gamma_0^2
# \end{pmatrix}.
# $$
#
# It is symmetric by construction, and $\mathbf{J}\mathbf{W}$ reproduces the matrix $\mathbf{A}$. Using
# $\mathbf{J}^\mathsf{T}\mathbf{J} = \mathbf{I}$ and $\mathbf{J}^2 = -\mathbf{I}$ and the symmetry of $\mathbf{W}$,
#
# $$
# \mathbf{A}^\mathsf{T}\mathbf{J} + \mathbf{J}\mathbf{A} = 0
# \quad\Longrightarrow\quad
# \frac{d}{ds}\big(\mathbf{M}^\mathsf{T}\mathbf{J}\mathbf{M}\big) = 0
# \quad\Longrightarrow\quad
# \mathbf{M}^\mathsf{T}\mathbf{J}\mathbf{M} = \mathbf{J},
# $$
#
# that is, $\mathbf{M}$ is symplectic. A symplectic matrix has $\det\mathbf{M} = \pm 1$, and $\det\mathbf{M}$ is
# continuous in $s$ with $\det\mathbf{M}(0) = 1$, so $\det\mathbf{M} = 1$.

# %%
# Expansion of the exact Hamiltonian in the bookkeeping parameter epsilon (deviations scaled by epsilon).
eps = sp.Symbol("epsilon", positive=True)
H_scaled = H_full.subs(beta0, beta0_of_gamma0).subs({x_: eps * x_, px: eps * px, y_: eps * y_, py: eps * py, d: eps * d})
H_series = sp.expand(sp.series(H_scaled, eps, 0, 3).removeO())
H0, H1, H2 = (H_series.coeff(eps, order) for order in range(3))
H2_text = ((px**2 + py**2) / 2 + (h**2 + k) * x_**2 / 2 - k * y_**2 / 2 - h * x_ * d + d**2 / (2 * gamma0**2))
display(sp.Eq(sp.Symbol("H_0"), H0))
display(sp.Eq(sp.Symbol("H_1"), H1))
display(sp.Eq(sp.Symbol("H_2"), H2_text))
assert H0 == -1
assert H1 == 0
assert sp.simplify(H2 - H2_text) == 0

J2 = sp.Matrix([[0, 1], [-1, 0]])
J_sym = sp.diag(J2, J2, J2)
# A = J W with the symmetric Hessian W of H_2 (u' = J grad H_2).
W_hess = sp.hessian(H2_text, state)
assert W_hess == W_hess.T
W_expected = sp.Matrix([
    [h**2 + k, 0, 0, 0, 0, -h],
    [0, 1, 0, 0, 0, 0],
    [0, 0, -k, 0, 0, 0],
    [0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [-h, 0, 0, 0, 0, 1 / gamma0**2],
])
display(sp.Eq(sp.Symbol("W"), W_hess))
assert W_hess == W_expected
assert sp.simplify(J_sym * W_hess - A_expected) == sp.zeros(6, 6)
display(sp.Eq(sp.Symbol("A^T J + J A"), A_expected.T * J_sym + J_sym * A_expected))
assert A_expected.T * J_sym + J_sym * A_expected == sp.zeros(6, 6)
display(sp.Eq(sp.Symbol("M^T J M"), sp.Symbol("J")))


# %%
def check_transfer_matrix(M: sp.Matrix, A_el: sp.Matrix) -> None:
    """Check M' = A M, M(0) = I, symplecticity, and det M = 1 for a candidate transfer matrix M(L)."""
    assert sp.simplify(sp.diff(M, L) - A_el * M) == sp.zeros(6, 6)
    assert M.subs(L, 0) == sp.eye(6)
    assert sp.simplify(M.T * J_sym * M - J_sym) == sp.zeros(6, 6)
    assert sp.simplify(M.det()) == 1


def element_matrix_numeric(A_el: sp.Matrix, length: float, params: dict) -> np.ndarray:
    """Return exp(A L) for numeric parameters as a NumPy array (reference value for the closed forms)."""
    A_num = np.array(A_el.subs(params).evalf(), dtype=float)
    return expm(A_num * length)


# %% [markdown]
# ## 4. Drift space
#
# A drift space has $h = 0$ and $k = 0$. Then $\mathbf{A}$ is nilpotent, $\mathbf{A}^2 = 0$, so the series of the
# matrix exponential stops after the linear term:
#
# $$
# \mathbf{M}_\mathrm{drift}(L) = \mathbf{I} + \mathbf{A}\,L = \begin{pmatrix}
# 1 & L & 0 & 0 & 0 & 0 \\
# 0 & 1 & 0 & 0 & 0 & 0 \\
# 0 & 0 & 1 & L & 0 & 0 \\
# 0 & 0 & 0 & 1 & 0 & 0 \\
# 0 & 0 & 0 & 0 & 1 & L/\gamma_0^2 \\
# 0 & 0 & 0 & 0 & 0 & 1
# \end{pmatrix}.
# $$
#
# That is, $x(L) = x_0 + L\,p_{x0}$, $y(L) = y_0 + L\,p_{y0}$, and $z(L) = z_0 + L\,\delta_0/\gamma_0^2$. The last
# relation is the slip: a particle with $\delta_0 > 0$ is faster and moves ahead of the reference particle, and the
# slip vanishes for $\gamma_0 \to \infty$.

# %%
A_drift = A_gen.subs({h: 0, k: 0})
display(sp.Eq(sp.Symbol("A_drift"), A_drift))
assert A_drift**2 == sp.zeros(6, 6)

M_drift = sp.eye(6) + A_drift * L  # exp(A L) = I + A L because A^2 = 0
M_drift_expected = sp.Matrix([
    [1, L, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
    [0, 0, 1, L, 0, 0],
    [0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, L / gamma0**2],
    [0, 0, 0, 0, 0, 1],
])
display(sp.Eq(sp.Symbol(r"M_{drift}"), M_drift_expected))
assert sp.simplify(M_drift - M_drift_expected) == sp.zeros(6, 6)
assert sp.simplify(M_drift - (A_drift * L).exp()) == sp.zeros(6, 6)
check_transfer_matrix(M_drift_expected, A_drift)

# %% [markdown]
# ## 5. Sector dipole magnet
#
# A sector dipole magnet has $h \neq 0$ and $k = 0$ (uniform field, perpendicular end faces). The horizontal equation
# $x'' + h^2 x = h\delta$ has the constant particular solution $x = \delta/h$ (because $x'' = 0$ and $h^2\,\delta/h =
# h\delta$). Adding the homogeneous solution and imposing $x(0) = x_0$, $x'(0) = p_{x0}$ gives
#
# $$
# x(L) = \cos(hL)\,x_0 + \frac{\sin(hL)}{h}\,p_{x0} + \frac{1 - \cos(hL)}{h}\,\delta_0 .
# $$
#
# The coefficient of $\delta_0$ is the dispersion $D(L)$ of [2026-001, Sec. 11] for $K = h$. The vertical motion is
# free, $y'' = 0$, because $k = 0$ and the bend adds no $h^2$ term in the vertical plane. The path length follows
# from $z' = -h\,x + \delta_0/\gamma_0^2$ by integration along the element.

# %%
x_f = sp.Function("x")
ode_x = sp.Eq(x_f(L).diff(L, 2) + h**2 * x_f(L), h * d0)
ics_x = {x_f(0): x0, sp.Derivative(x_f(L), L).subs(L, 0): px0}
x_solution = sp.dsolve(ode_x, x_f(L), ics=ics_x).rhs
x_expected = sp.cos(h * L) * x0 + sp.sin(h * L) / h * px0 + (1 - sp.cos(h * L)) / h * d0
display(sp.Eq(sp.Symbol("x(L)"), x_expected))
assert sp.simplify(x_solution - x_expected) == 0

# Path length: z(L) = z0 + integral of (-h x + delta0 / gamma0^2).
tau = sp.Symbol("tau", positive=True)
z_expected = z0 + sp.integrate(-h * x_expected.subs(L, tau) + d0 / gamma0**2, (tau, 0, L))
display(sp.Eq(sp.Symbol("z(L)"), sp.simplify(z_expected)))

# Assemble u(L) and take the Jacobian with respect to the entrance vector.
u_bend = sp.Matrix([
    x_expected,
    sp.diff(x_expected, L),
    y0 + L * py0,
    py0,
    z_expected,
    d0,
])
M_bend = sp.simplify(u_bend.jacobian(u0))

# %% [markdown]
# With the bend angle $\theta = hL$ and $\rho = 1/h$ the transfer matrix is
#
# $$
# \mathbf{M}_\mathrm{bend}(L) = \begin{pmatrix}
# \cos\theta & \rho\sin\theta & 0 & 0 & 0 & \rho(1-\cos\theta) \\
# -\sin\theta/\rho & \cos\theta & 0 & 0 & 0 & \sin\theta \\
# 0 & 0 & 1 & L & 0 & 0 \\
# 0 & 0 & 0 & 1 & 0 & 0 \\
# -\sin\theta & -\rho(1-\cos\theta) & 0 & 0 & 1 & M_{56} \\
# 0 & 0 & 0 & 0 & 0 & 1
# \end{pmatrix},
# \qquad
# M_{56} = \frac{L}{\gamma_0^2} - \rho\,(\theta - \sin\theta).
# $$
#
# The term $-\rho(\theta - \sin\theta) = -\int_0^L h\,D\,ds$ in $M_{56}$ is the path-length change of the dispersive
# orbit in the bend, and $L/\gamma_0^2$ is the slip, as in the drift space. For $\theta \to 0$ the matrix tends to
# the drift matrix.

# %%
theta = h * L
rho = 1 / h
M56_bend = L / gamma0**2 - rho * (theta - sp.sin(theta))
M_bend_expected = sp.Matrix([
    [sp.cos(theta), rho * sp.sin(theta), 0, 0, 0, rho * (1 - sp.cos(theta))],
    [-sp.sin(theta) / rho, sp.cos(theta), 0, 0, 0, sp.sin(theta)],
    [0, 0, 1, L, 0, 0],
    [0, 0, 0, 1, 0, 0],
    [-sp.sin(theta), -rho * (1 - sp.cos(theta)), 0, 0, 1, M56_bend],
    [0, 0, 0, 0, 0, 1],
])
display(sp.Eq(sp.Symbol(r"M_{56}"), M56_bend))
display(sp.Eq(sp.Symbol(r"M_{bend}"), M_bend_expected))
assert sp.simplify(M_bend - M_bend_expected) == sp.zeros(6, 6)

A_bend = A_gen.subs(k, 0)
check_transfer_matrix(M_bend_expected, A_bend)

# %% [markdown]
# ## 6. Quadrupole magnet
#
# A quadrupole magnet has $h = 0$ and $k \neq 0$; $k > 0$ focuses in $x$ and defocuses in $y$. The equations
# decouple completely, $x'' + k x = 0$, $y'' - k y = 0$, $z' = \delta_0/\gamma_0^2$, and $\delta$ does not enter the
# transverse motion (no dispersion, no bend). For $k = g^2 > 0$ the horizontal plane oscillates and the vertical
# plane grows exponentially:
#
# $$
# \mathbf{M}_\mathrm{quad}(L) = \begin{pmatrix}
# \cos gL & \sin(gL)/g & 0 & 0 & 0 & 0 \\
# -g\sin gL & \cos gL & 0 & 0 & 0 & 0 \\
# 0 & 0 & \cosh gL & \sinh(gL)/g & 0 & 0 \\
# 0 & 0 & g\sinh gL & \cosh gL & 0 & 0 \\
# 0 & 0 & 0 & 0 & 1 & L/\gamma_0^2 \\
# 0 & 0 & 0 & 0 & 0 & 1
# \end{pmatrix}, \qquad g = \sqrt{k}.
# $$
#
# For $k = -g^2 < 0$ the roles of the planes are exchanged: the upper-left block is the hyperbolic one and the
# middle block is the trigonometric one, with $g = \sqrt{-k}$.

# %%
def trig_block(w: sp.Expr, length: sp.Expr) -> sp.Matrix:
    """2x2 block of a focusing plane, x'' + w^2 x = 0."""
    return sp.Matrix([[sp.cos(w * length), sp.sin(w * length) / w], [-w * sp.sin(w * length), sp.cos(w * length)]])


def hyp_block(w: sp.Expr, length: sp.Expr) -> sp.Matrix:
    """2x2 block of a defocusing plane, x'' - w^2 x = 0."""
    return sp.Matrix([[sp.cosh(w * length), sp.sinh(w * length) / w], [w * sp.sinh(w * length), sp.cosh(w * length)]])


def quad_matrix(x_block: sp.Matrix, y_block: sp.Matrix, length: sp.Expr) -> sp.Matrix:
    """Assemble the 6x6 quadrupole matrix from the x block, the y block, and the slip of the z row."""
    return sp.diag(x_block, y_block, sp.Matrix([[1, length / gamma0**2], [0, 1]]))


M_quad_f = quad_matrix(trig_block(g, L), hyp_block(g, L), L)  # k = +g^2: focusing in x
M_quad_d = quad_matrix(hyp_block(g, L), trig_block(g, L), L)  # k = -g^2: defocusing in x
display(sp.Eq(sp.Symbol(r"M_{quad}(k=g^2)"), M_quad_f))
display(sp.Eq(sp.Symbol(r"M_{quad}(k=-g^2)"), M_quad_d))

A_quad_f = A_gen.subs({h: 0, k: g**2})
A_quad_d = A_gen.subs({h: 0, k: -g**2})
check_transfer_matrix(M_quad_f, A_quad_f)
check_transfer_matrix(M_quad_d, A_quad_d)

# %% [markdown]
# ### Thin-lens approximation
#
# Take $L \to 0$ with the integrated strength $q = kL$ fixed. Then $gL = \sqrt{qL} \to 0$ and the transfer matrix tends to
#
# $$
# \mathbf{M}_x = \begin{pmatrix} 1 & 0 \\ -q & 1 \end{pmatrix}, \qquad
# \mathbf{M}_y = \begin{pmatrix} 1 & 0 \\ q & 1 \end{pmatrix}.
# $$
#
# The focal length of the focusing plane is $f = 1/q = 1/(kL)$ for $k > 0$.

# %%
q = sp.Symbol("q", positive=True)
g_thin = sp.sqrt(q / L)  # k = g^2 = q / L, so kL = q


def thin_limit(block: sp.Matrix) -> sp.Matrix:
    """Limit L -> 0+ of a 2x2 block with g = sqrt(q / L)."""
    return block.subs(g, g_thin).applyfunc(lambda e: sp.limit(sp.simplify(e), L, 0, "+"))


M_thin_x = thin_limit(trig_block(g, L))
M_thin_y = thin_limit(hyp_block(g, L))
display(sp.Eq(sp.Symbol(r"M_x"), M_thin_x))
display(sp.Eq(sp.Symbol(r"M_y"), M_thin_y))
assert M_thin_x == sp.Matrix([[1, 0], [-q, 1]])
assert M_thin_y == sp.Matrix([[1, 0], [q, 1]])

# %% [markdown]
# ## 7. Skew quadrupole magnet
#
# A skew quadrupole magnet has $h = 0$, $k = 0$, and $\grave{k} \neq 0$. The potential term $\grave{k}\,xy$ of
# [2026-001, Sec. 7] couples the two planes, and the linearized EOM of [2026-001, Sec. 11] are $x'' = -\grave{k}\,y$,
# $y'' = -\grave{k}\,x$, and $z' = \delta_0/\gamma_0^2$. The sum and the difference of the coordinates decouple,
#
# $$
# (x + y)'' = -\grave{k}\,(x + y), \qquad (x - y)'' = +\grave{k}\,(x - y).
# $$
#
# For $\grave{k} = g^2 > 0$ the sum $x + y$ obeys the focusing equation and the difference $x - y$ the defocusing
# equation, so $(x \pm y,\ p_x \pm p_y)$ evolve with the $2\times 2$ blocks of the quadrupole magnet,
#
# $$
# \mathbf{T}(L) = \begin{pmatrix} \cos gL & \sin(gL)/g \\ -g\sin gL & \cos gL \end{pmatrix}, \qquad
# \mathbf{H}(L) = \begin{pmatrix} \cosh gL & \sinh(gL)/g \\ g\sinh gL & \cosh gL \end{pmatrix}
# $$
#
# for the sum and the difference, respectively. Returning to $x$ and $y$ with $x = \tfrac{1}{2}[(x+y) + (x-y)]$ and
# $y = \tfrac{1}{2}[(x+y) - (x-y)]$, the transfer matrix in the order $(x, p_x, y, p_y, z, \delta)$ is
#
# $$
# \mathbf{M}_\mathrm{skew}(L) = \begin{pmatrix}
# \tfrac{1}{2}(\mathbf{T} + \mathbf{H}) & \tfrac{1}{2}(\mathbf{T} - \mathbf{H}) & \mathbf{0} \\
# \tfrac{1}{2}(\mathbf{T} - \mathbf{H}) & \tfrac{1}{2}(\mathbf{T} + \mathbf{H}) & \mathbf{0} \\
# \mathbf{0} & \mathbf{0} & \begin{pmatrix} 1 & L/\gamma_0^2 \\ 0 & 1 \end{pmatrix}
# \end{pmatrix}, \qquad g = \sqrt{\grave{k}}.
# $$
#
# For $\grave{k} = -g^2 < 0$ the roles of $\mathbf{T}$ and $\mathbf{H}$ are exchanged, which changes the sign of the
# off-diagonal blocks, and $g = \sqrt{-\grave{k}}$. The matrix is the matrix of a normal quadrupole magnet rotated by
# $45^\circ$ about the $s$ axis, $\mathbf{M}_\mathrm{skew} = \mathbf{R}^\mathsf{T}\mathbf{M}_\mathrm{quad}\mathbf{R}$
# with $k = \grave{k}$, where $\mathbf{R}$ rotates $(x, y)$ and $(p_x, p_y)$ by $45^\circ$. For $\grave{k} \to 0$ the
# matrix tends to $\mathbf{M}_\mathrm{drift}$.
#
# Thin-lens approximation: $L \to 0$ with $\grave{q} = \grave{k}L$ fixed gives the coupled kick
# $\Delta p_x = -\grave{q}\,y$, $\Delta p_y = -\grave{q}\,x$, with $x$ and $y$ unchanged.

# %%
k_skew = sp.Symbol(r"\grave{k}", real=True)

# Exact Hamiltonian with the skew potential k_skew * x * y [2026-001, Sec. 7]; A is its Jacobian at the origin.
H_skew = H_full.subs({h: 0, k: 0}) + k_skew * x_ * y_
rhs_skew = [sp.diff(H_skew, px), -sp.diff(H_skew, x_), sp.diff(H_skew, py), -sp.diff(H_skew, y_),
            sp.diff(H_skew, d), -sp.diff(H_skew, z_s)]
A_skew = sp.simplify(sp.Matrix(rhs_skew).jacobian(state).subs(state_zero).subs(beta0, beta0_of_gamma0))
A_skew_expected = sp.Matrix([
    [0, 1, 0, 0, 0, 0],
    [0, 0, -k_skew, 0, 0, 0],
    [0, 0, 0, 1, 0, 0],
    [-k_skew, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1 / gamma0**2],
    [0, 0, 0, 0, 0, 0],
])
display(sp.Eq(sp.Symbol(r"A_{skew}"), A_skew_expected))
assert sp.simplify(A_skew - A_skew_expected) == sp.zeros(6, 6)


def skew_matrix(sum_block: sp.Matrix, diff_block: sp.Matrix, length: sp.Expr) -> sp.Matrix:
    """Assemble M_skew from the blocks followed by x + y and x - y, and the slip of the z row."""
    plus, minus = (sum_block + diff_block) / 2, (sum_block - diff_block) / 2
    return sp.diag(sp.Matrix(sp.BlockMatrix([[plus, minus], [minus, plus]])),
                   sp.Matrix([[1, length / gamma0**2], [0, 1]]))


M_skew_f = skew_matrix(trig_block(g, L), hyp_block(g, L), L)  # k_skew = +g^2
M_skew_d = skew_matrix(hyp_block(g, L), trig_block(g, L), L)  # k_skew = -g^2
display(sp.Eq(sp.Symbol(r"M_{skew}(\grave{k}=g^2)"), M_skew_f))
display(sp.Eq(sp.Symbol(r"M_{skew}(\grave{k}=-g^2)"), M_skew_d))
check_transfer_matrix(M_skew_f, A_skew_expected.subs(k_skew, g**2))
check_transfer_matrix(M_skew_d, A_skew_expected.subs(k_skew, -g**2))

# Rotation by 45 degrees: M_skew = R^T M_quad R with k = k_skew.
R2 = sp.Matrix([[1, 1], [-1, 1]]) / sp.sqrt(2)
# R mixes x with y and p_x with p_y: in the order (x, p_x, y, p_y) it is kron(R2, I2).
R4 = sp.kronecker_product(R2, sp.eye(2))
R6 = sp.diag(R4, sp.eye(2))
assert sp.simplify(R6.T * R6 - sp.eye(6)) == sp.zeros(6, 6)
assert sp.simplify(R6.T * M_quad_f * R6 - M_skew_f) == sp.zeros(6, 6)
assert sp.simplify(R6.T * M_quad_d * R6 - M_skew_d) == sp.zeros(6, 6)

# Thin lens: L -> 0 with q_skew = k_skew L fixed gives the coupled kick.
q_skew = sp.Symbol(r"\grave{q}", positive=True)
M_skew_thin = M_skew_f.subs(g, sp.sqrt(q_skew / L)).applyfunc(lambda e: sp.limit(sp.simplify(e), L, 0, "+"))
K_skew_thin = sp.eye(6)
K_skew_thin[1, 2], K_skew_thin[3, 0] = -q_skew, -q_skew
display(sp.Eq(sp.Symbol(r"M_{skew}^{thin}"), M_skew_thin))
assert sp.simplify(M_skew_thin - K_skew_thin) == sp.zeros(6, 6)

# %% [markdown]
# ## 8. Steering magnet
#
# A steering magnet is a short dipole magnet that corrects the orbit by a small angular kick. Unlike the elements
# above, it is not a purely linear map: a uniform field on a straight reference orbit adds a constant term to the EOM.
# The element is straight ($h = 0$, $k = 0$). The horizontal and vertical *kick angles* $\theta_x$ and $\theta_y$ are
# the changes of $p_x$ and $p_y$ over the whole element of length $L$ (positive toward $+x$ and $+y$). For a uniform
# field $B_y$ with the normalized strength $b_y = qB_y/P_0$, the potential of the field is $b_y\,x$, which enters the
# Hamiltonian with the same sign as the term $h\,x$ of the dipole magnet in [2026-001, Sec. 7], so that
# $\theta_x = -b_y L$. The vertical kick is defined in the same way by $\theta_y$. The potential terms with
# $h = k = 0$ are then $-(\theta_x\,x + \theta_y\,y)/L$, and the Hamiltonian of [2026-001, Sec. 10] becomes
#
# $$
# H = H_\mathrm{drift} - \frac{\theta_x\,x + \theta_y\,y}{L},
# $$
#
# where $H_\mathrm{drift}$ is the Hamiltonian with $h = k = 0$. To first order in the deviations and the kick angles
# the EOM are $\mathbf{u}' = \mathbf{A}\,\mathbf{u} + \mathbf{b}$ with $\mathbf{A}$ of the drift space and
#
# $$
# \mathbf{b} = \Big(0,\ \frac{\theta_x}{L},\ 0,\ \frac{\theta_y}{L},\ 0,\ 0\Big)^\mathsf{T}.
# $$
#
# The path-length change caused by the kick is of second order, and the kick angle is taken independent of $\delta$
# (the correction is of relative order $\delta$).
#
# Append the constant $1$ to the phase-space vector, $\hat{\mathbf{u}} = (\mathbf{u}, 1)^\mathsf{T}$. Then
# $\hat{\mathbf{u}}' = \hat{\mathbf{A}}\,\hat{\mathbf{u}}$ with the $7\times 7$ matrix
#
# $$
# \hat{\mathbf{A}} = \begin{pmatrix} \mathbf{A} & \mathbf{b} \\ \mathbf{0}^\mathsf{T} & 0 \end{pmatrix}.
# $$
#
# For the drift space $\mathbf{A}^2 = 0$, and $\mathbf{A}\mathbf{b} = (\theta_x/L,\ 0,\ \theta_y/L,\ 0,\ 0,\ 0)^\mathsf{T}$
# gives $\mathbf{A}^2\mathbf{b} = 0$, so $\hat{\mathbf{A}}^3 = 0$ and the exponential stops at the quadratic term,
# $\exp(\hat{\mathbf{A}}L) = \mathbf{I} + \hat{\mathbf{A}}L + \hat{\mathbf{A}}^2L^2/2$. The result is the affine map
# $\mathbf{u}(L) = \mathbf{M}_\mathrm{drift}(L)\,\mathbf{u}(0) + \mathbf{m}$ with
#
# $$
# \hat{\mathbf{M}}_\mathrm{steer}(L) = \exp(\hat{\mathbf{A}}L)
# = \begin{pmatrix} \mathbf{M}_\mathrm{drift}(L) & \mathbf{m} \\ \mathbf{0}^\mathsf{T} & 1 \end{pmatrix},
# \qquad
# \mathbf{m} = \mathbf{b}\,L + \frac{1}{2}\,\mathbf{A}\mathbf{b}\,L^2
# = \Big(\frac{\theta_x L}{2},\ \theta_x,\ \frac{\theta_y L}{2},\ \theta_y,\ 0,\ 0\Big)^\mathsf{T}.
# $$
#
# That is, $x(L) = x_0 + L\,p_{x0} + \theta_x L/2$ and $p_x(L) = p_{x0} + \theta_x$, and the same for $y$. The element
# is a drift space of length $L/2$, a thin kick $(\Delta p_x, \Delta p_y) = (\theta_x, \theta_y)$, and a drift space of
# length $L/2$. The linear part $\mathbf{M}_\mathrm{drift}$ is symplectic, so the affine map is canonical. The
# $7\times 7$ matrices compose like the $6\times 6$ matrices, $\hat{\mathbf{M}}_\mathrm{tot} =
# \hat{\mathbf{M}}_n\cdots\hat{\mathbf{M}}_1$. In the thin-kick limit $L \to 0$ with $\theta_x$ and $\theta_y$ fixed,
# $\mathbf{M}_\mathrm{drift} \to \mathbf{I}$ and $\mathbf{m} \to (0,\ \theta_x,\ 0,\ \theta_y,\ 0,\ 0)^\mathsf{T}$.

# %%
theta_x, theta_y = sp.symbols("theta_x theta_y", real=True)

# Exact Hamiltonian with the kick potential; the EOM follow from it, and A and b are read off at the origin.
H_steer = H_full.subs({h: 0, k: 0}) - (theta_x * x_ + theta_y * y_) / L
display(sp.Eq(sp.Symbol("H"), sp.Symbol("H_{drift}") - (theta_x * x_ + theta_y * y_) / L))
rhs_steer = [sp.diff(H_steer, px), -sp.diff(H_steer, x_), sp.diff(H_steer, py), -sp.diff(H_steer, y_),
             sp.diff(H_steer, d), -sp.diff(H_steer, z_s)]
rhs_steer_vec = sp.Matrix(rhs_steer)
A_steer = sp.simplify(rhs_steer_vec.jacobian(state).subs(state_zero).subs(beta0, beta0_of_gamma0))
b_steer = sp.simplify(rhs_steer_vec.subs(state_zero).subs(beta0, beta0_of_gamma0))
b_expected = sp.Matrix([0, theta_x / L, 0, theta_y / L, 0, 0])
display(sp.Eq(sp.Symbol("b"), b_expected))
assert sp.simplify(A_steer - A_drift) == sp.zeros(6, 6)
assert sp.simplify(b_steer - b_expected) == sp.zeros(6, 1)

# Augmented 7x7 generator and its exponential.
A_hat = sp.Matrix.vstack(sp.Matrix.hstack(A_drift, b_expected), sp.zeros(1, 7))
display(sp.Eq(sp.Symbol(r"\hat{A}"), A_hat))
assert A_drift * b_expected == sp.Matrix([theta_x / L, 0, theta_y / L, 0, 0, 0])
assert A_hat**3 == sp.zeros(7, 7)
M_hat = sp.simplify(sp.eye(7) + A_hat * L + A_hat**2 * L**2 / 2)
assert sp.simplify(M_hat - (A_hat * L).exp()) == sp.zeros(7, 7)

m_steer = sp.Matrix([theta_x * L / 2, theta_x, theta_y * L / 2, theta_y, 0, 0])
M_hat_expected = sp.Matrix.vstack(
    sp.Matrix.hstack(M_drift_expected, m_steer), sp.Matrix([[0, 0, 0, 0, 0, 0, 1]]))
display(sp.Eq(sp.Symbol(r"\hat{M}_{steer}"), M_hat_expected))
assert sp.simplify(M_hat - M_hat_expected) == sp.zeros(7, 7)
assert sp.simplify(m_steer - (b_expected * L + A_drift * b_expected * L**2 / 2)) == sp.zeros(6, 1)

# M' = A M and M(0) = I for the running length s inside the element (the total length L is fixed in b), and the
# symplectic linear part (the translation m does not change the Jacobian).
s_run = sp.Symbol("s", positive=True)
M_hat_run = sp.eye(7) + A_hat * s_run + A_hat**2 * s_run**2 / 2
assert sp.simplify(sp.diff(M_hat_run, s_run) - A_hat * M_hat_run) == sp.zeros(7, 7)
assert M_hat_run.subs(s_run, 0) == sp.eye(7)
assert sp.simplify(M_hat_run.subs(s_run, L) - M_hat_expected) == sp.zeros(7, 7)
check_transfer_matrix(M_hat_expected[:6, :6], A_drift)

# Decomposition: drift L/2, thin kick, drift L/2.
K_thin = sp.eye(7)
K_thin[1, 6], K_thin[3, 6] = theta_x, theta_y
D_half = sp.diag(M_drift_expected.subs(L, L / 2), 1)
assert sp.simplify(D_half * K_thin * D_half - M_hat_expected) == sp.zeros(7, 7)

# Thin-kick limit: L -> 0 with the kick angles fixed.
M_hat_thin = M_hat_expected.applyfunc(lambda e: sp.limit(e, L, 0, "+"))
display(sp.Eq(sp.Symbol(r"\lim_{L \to 0} \hat{M}_{steer}"), M_hat_thin))
assert M_hat_thin == K_thin

# %% [markdown]
# ## 9. Offset quadrupole magnet
#
# A quadrupole magnet whose center is displaced from the reference orbit by $(\Delta_x, \Delta_y)$ is a quadrupole
# magnet combined with a steering kick. Its potential is that of Section 6 in the shifted coordinates,
# $\tfrac{1}{2}k\,[(x - \Delta_x)^2 - (y - \Delta_y)^2]$, so the linear terms $-k\Delta_x\,x + k\Delta_y\,y$ appear in
# the Hamiltonian. With $h = 0$ the EOM are
#
# $$
# \mathbf{u}' = \mathbf{A}_\mathrm{quad}\,(\mathbf{u} - \mathbf{d}) = \mathbf{A}_\mathrm{quad}\,\mathbf{u} + \mathbf{b},
# \qquad
# \mathbf{d} = (\Delta_x,\ 0,\ \Delta_y,\ 0,\ 0,\ 0)^\mathsf{T}, \quad
# \mathbf{b} = -\mathbf{A}_\mathrm{quad}\,\mathbf{d} = (0,\ k\Delta_x,\ 0,\ -k\Delta_y,\ 0,\ 0)^\mathsf{T}.
# $$
#
# Positive $\Delta_x$ means that the magnet is displaced toward $+x$; a particle on the reference orbit then receives
# the kick $+k\Delta_x L$ toward the magnet center for $k > 0$. Because $\mathbf{d}$ is constant,
# $\mathbf{v} = \mathbf{u} - \mathbf{d}$ obeys $\mathbf{v}' = \mathbf{A}_\mathrm{quad}\,\mathbf{v}$, that is,
# $\mathbf{v}(L) = \mathbf{M}_\mathrm{quad}(L)\,\mathbf{v}(0)$, and therefore
#
# $$
# \mathbf{u}(L) = \mathbf{M}_\mathrm{quad}(L)\,\mathbf{u}(0) + \mathbf{m}, \qquad
# \mathbf{m} = \big(\mathbf{I} - \mathbf{M}_\mathrm{quad}(L)\big)\,\mathbf{d}.
# $$
#
# With the $7\times 7$ form of Section 8, $\hat{\mathbf{M}}_\mathrm{offq} = \mathbf{T}(\mathbf{d})\,
# \hat{\mathbf{M}}_\mathrm{quad}\,\mathbf{T}(-\mathbf{d})$, where
# $\mathbf{T}(\mathbf{d}) = \begin{pmatrix} \mathbf{I} & \mathbf{d} \\ \mathbf{0}^\mathsf{T} & 1 \end{pmatrix}$ is the
# translation. For $k = g^2 > 0$,
#
# $$
# \mathbf{m} = \big(\Delta_x(1 - \cos gL),\ g\Delta_x\sin gL,\ \Delta_y(1 - \cosh gL),\ -g\Delta_y\sinh gL,\ 0,\ 0\big)^\mathsf{T},
# $$
#
# and for $k = -g^2 < 0$ the trigonometric and hyperbolic functions are exchanged between the two planes. The linear
# part is $\mathbf{M}_\mathrm{quad}$, so the map is canonical.
#
# Limits. For $L \to 0$ with $q = kL$ fixed (thin lens), $\mathbf{m} \to (0,\ q\Delta_x,\ 0,\ -q\Delta_y,\ 0,\ 0)^\mathsf{T}$,
# a pure kick. For $g \to 0$ at fixed $L$, $\mathbf{m}$ agrees with the steering magnet $\mathbf{m}$ of Section 8 with
# the kick angles $\theta_x = kL\Delta_x$ and $\theta_y = -kL\Delta_y$, up to terms of order $g^4$.

# %%
dx_off, dy_off = sp.symbols("Delta_x Delta_y", real=True)
d_vec = sp.Matrix([dx_off, 0, dy_off, 0, 0, 0])

# Exact Hamiltonian with the quadrupole potential evaluated in the shifted coordinates; A and b are read off at the origin.
H_off = (H_full.subs(h, 0) - k * (x_**2 - y_**2) / 2
         + k * ((x_ - dx_off)**2 - (y_ - dy_off)**2) / 2)
rhs_off = [sp.diff(H_off, px), -sp.diff(H_off, x_), sp.diff(H_off, py), -sp.diff(H_off, y_),
           sp.diff(H_off, d), -sp.diff(H_off, z_s)]
rhs_off_vec = sp.Matrix(rhs_off)
A_quad_k = A_gen.subs(h, 0)  # A_quad for a general k
A_off = sp.simplify(rhs_off_vec.jacobian(state).subs(state_zero).subs(beta0, beta0_of_gamma0))
b_off = sp.simplify(rhs_off_vec.subs(state_zero).subs(beta0, beta0_of_gamma0))
b_off_expected = sp.Matrix([0, k * dx_off, 0, -k * dy_off, 0, 0])
display(sp.Eq(sp.Symbol("b"), b_off_expected))
assert sp.simplify(A_off - A_quad_k) == sp.zeros(6, 6)
assert sp.simplify(b_off - b_off_expected) == sp.zeros(6, 1)
assert sp.simplify(b_off_expected + A_quad_k * d_vec) == sp.zeros(6, 1)  # b = -A d


def offset_map(M_el: sp.Matrix, A_el: sp.Matrix) -> tuple:
    """Return (7x7 map, m) of an element with the offset d from its 6x6 matrix: m = (I - M) d."""
    m_vec = (sp.eye(6) - M_el) * d_vec
    return sp.Matrix.vstack(sp.Matrix.hstack(M_el, m_vec), sp.Matrix([[0] * 6 + [1]])), sp.simplify(m_vec)


def translation(vec: sp.Matrix) -> sp.Matrix:
    """7x7 translation T(vec) = [[I, vec], [0, 1]]."""
    return sp.Matrix.vstack(sp.Matrix.hstack(sp.eye(6), vec), sp.Matrix([[0] * 6 + [1]]))


m_offq_f_expected = sp.Matrix([dx_off * (1 - sp.cos(g * L)), g * dx_off * sp.sin(g * L),
                               dy_off * (1 - sp.cosh(g * L)), -g * dy_off * sp.sinh(g * L), 0, 0])
m_offq_d_expected = sp.Matrix([dx_off * (1 - sp.cosh(g * L)), -g * dx_off * sp.sinh(g * L),
                               dy_off * (1 - sp.cos(g * L)), g * dy_off * sp.sin(g * L), 0, 0])
offq = {}
for name, M_el, m_expected, k_val in (("k=g^2", M_quad_f, m_offq_f_expected, g**2),
                                      ("k=-g^2", M_quad_d, m_offq_d_expected, -g**2)):
    M_hat_off, m_vec = offset_map(M_el, A_quad_k.subs(k, k_val))
    assert sp.simplify(m_vec - m_expected) == sp.zeros(6, 1)
    # Translation form T(d) M_quad T(-d).
    M_hat_quad = sp.diag(M_el, 1)
    assert sp.simplify(translation(d_vec) * M_hat_quad * translation(-d_vec) - M_hat_off) == sp.zeros(7, 7)
    # M' = A_hat M with b = -A d, M(0) = I, and the symplectic linear part.
    A_hat_off = sp.Matrix.vstack(sp.Matrix.hstack(A_quad_k.subs(k, k_val), -A_quad_k.subs(k, k_val) * d_vec),
                                 sp.zeros(1, 7))
    assert sp.simplify(sp.diff(M_hat_off, L) - A_hat_off * M_hat_off) == sp.zeros(7, 7)
    assert sp.simplify(M_hat_off.subs(L, 0) - sp.eye(7)) == sp.zeros(7, 7)
    check_transfer_matrix(M_hat_off[:6, :6], A_quad_k.subs(k, k_val))
    offq[name] = (M_hat_off, A_hat_off)
    display(sp.Eq(sp.Symbol(rf"\hat{{M}}_{{offq}}({name})"), M_hat_off))

# Thin lens: L -> 0 with q = k L fixed (k = g^2 > 0) gives the pure kick (q dx, -q dy).
m_thin = m_offq_f_expected.subs(g, sp.sqrt(q / L)).applyfunc(lambda e: sp.limit(sp.simplify(e), L, 0, "+"))
display(sp.Eq(sp.Symbol(r"m_{thin}"), m_thin))
assert sp.simplify(m_thin - sp.Matrix([0, q * dx_off, 0, -q * dy_off, 0, 0])) == sp.zeros(6, 1)

# Small g at fixed L: same m as the steering magnet with theta_x = k L dx, theta_y = -k L dy, up to O(g^4).
m_as_steer = m_steer.subs({theta_x: g**2 * L * dx_off, theta_y: -g**2 * L * dy_off})
for comp in range(6):
    assert sp.limit((m_offq_f_expected[comp] - m_as_steer[comp]) / g**2, g, 0) == 0

# %% [markdown]
# ## 10. Checks
#
# 1. Each closed form satisfies $\mathbf{M}' = \mathbf{A}\mathbf{M}$, $\mathbf{M}(0) = \mathbf{I}$, is symplectic, and has
#    $\det\mathbf{M} = 1$ (the function `check_transfer_matrix` above).
# 2. The closed forms agree with the numerical matrix exponential $\exp(\mathbf{A}L)$ (SciPy).
# 3. The closed forms reproduce the linear part of the exact (nonlinear) EOM, integrated numerically for a small
#    initial vector.
# 4. Composition: $\mathbf{M}(L_1 + L_2) = \mathbf{M}(L_2)\,\mathbf{M}(L_1)$.
# 5. Limits: the sector dipole magnet tends to the drift space for $h \to 0$, and the quadrupole magnet tends to the
#    drift space for $k \to 0$.
# 6. The first row and second row of the $\delta_0$ column of the sector dipole magnet reproduce the dispersion
#    $D = \rho(1 - \cos hs)$ and $D' = \sin hs$ of [2026-001, Sec. 11].
# 7. The steering magnet: $\hat{\mathbf{M}}_\mathrm{steer}$ agrees with the numerical matrix exponential
#    $\exp(\hat{\mathbf{A}}L)$ and with the exact nonlinear EOM that include the kick potential.
# 8. The skew quadrupole magnet: $\exp(\mathbf{A}L)$, the exact nonlinear EOM with the skew potential, composition,
#    and the limit $\grave{k} \to 0$. The rotation of the normal quadrupole magnet and the thin-lens limit are
#    checked in Section 7.
# 9. The offset quadrupole magnet: $\mathbf{b} = -\mathbf{A}_\mathrm{quad}\mathbf{d}$ from the exact Hamiltonian,
#    $\hat{\mathbf{M}}' = \hat{\mathbf{A}}\hat{\mathbf{M}}$, the translation form, the thin-lens limit, and the
#    steering-magnet limit are checked in Section 9; the exact nonlinear EOM is compared below.

# %%
# Numeric samples: parameters, length, and the matching closed form.
H_NUM, K_NUM, LENGTH_BEND, LENGTH_QUAD = 0.2, 2.0, 1.5, 0.4
G_NUM = float(np.sqrt(K_NUM))
GAMMA0_NUM = float(1.0 / np.sqrt(1.0 - BETA0_NUM**2))
cases = {
    "drift": (A_drift, M_drift_expected, {h: 0.0, k: 0.0}, 1.3),
    "bend": (A_bend, M_bend_expected, {h: H_NUM, k: 0.0}, LENGTH_BEND),
    "quad k>0": (A_quad_f, M_quad_f, {h: 0.0, k: K_NUM, g: G_NUM}, LENGTH_QUAD),
    "quad k<0": (A_quad_d, M_quad_d, {h: 0.0, k: -K_NUM, g: G_NUM}, LENGTH_QUAD),
}


def closed_form_numeric(M_expr: sp.Matrix, params: dict, length: float) -> np.ndarray:
    """Evaluate a closed-form matrix at numeric parameters."""
    values = {**params, gamma0: GAMMA0_NUM, L: length}
    return np.array(M_expr.subs(values).evalf(), dtype=float)


# Check 2: closed form against the matrix exponential.
for name, (A_el, M_expr, params, length) in cases.items():
    M_closed = closed_form_numeric(M_expr, params, length)
    M_expm = element_matrix_numeric(A_el.subs(gamma0, GAMMA0_NUM), length, params)
    err = np.max(np.abs(M_closed - M_expm))
    print(f"{name:9s} max |closed form - expm| = {err:.2e}")
    assert err < 1.0e-12

# %%
# Check 3: exact EOM (nonlinear) for a small initial vector.
exact_func = sp.lambdify([*state, h, k, beta0], rhs_exact, "numpy")


def integrate_exact(u_start: np.ndarray, params: dict, length: float) -> np.ndarray:
    """Integrate the exact EOM of the Hamiltonian over `length` with solve_ivp."""
    h_num = float(params[h])
    k_num = float(params[k])

    def rhs(_s: float, u: np.ndarray) -> list:
        return exact_func(*u, h_num, k_num, BETA0_NUM)

    sol = solve_ivp(rhs, (0.0, length), u_start, rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    return sol.y[:, -1]


u_start = AMPLITUDE * ENTRANCE_DIRECTION
for name, (_A_el, M_expr, params, length) in cases.items():
    u_exact = integrate_exact(u_start, params, length)
    u_linear = closed_form_numeric(M_expr, params, length) @ u_start
    rel_err = np.max(np.abs(u_exact - u_linear)) / AMPLITUDE
    print(f"{name:9s} max |exact - linear| / amplitude = {rel_err:.2e}")
    assert rel_err < REL_TOL_EXACT

# %%
# Check 4: composition of two sections of the same element.
L1, L2 = sp.symbols("L_1 L_2", positive=True)
for name, M_expr in {"drift": M_drift_expected, "bend": M_bend_expected, "quad k>0": M_quad_f}.items():
    lhs = M_expr.subs(L, L1 + L2)
    rhs_prod = M_expr.subs(L, L2) * M_expr.subs(L, L1)
    diff_expr = (lhs - rhs_prod).applyfunc(lambda e: sp.simplify(sp.expand_trig(sp.expand(e.rewrite(sp.exp)))))
    assert diff_expr == sp.zeros(6, 6), name
display(sp.Eq(sp.Symbol("M(L_1+L_2)"), sp.Symbol("M(L_2)") * sp.Symbol("M(L_1)")))

# %%
# Check 5: limits.
M_bend_h0 = M_bend_expected.applyfunc(lambda e: sp.limit(e, h, 0))
assert sp.simplify(M_bend_h0 - M_drift_expected) == sp.zeros(6, 6)
M_quad_k0 = M_quad_f.applyfunc(lambda e: sp.limit(e, g, 0))
assert sp.simplify(M_quad_k0 - M_drift_expected) == sp.zeros(6, 6)
display(sp.Eq(sp.Symbol(r"\lim_{h \to 0} M_{bend}"), M_bend_h0))

# Check 6: dispersion of [2026-001, Sec. 11] with K = h and D(0) = D'(0) = 0.
s = sp.Symbol("s", positive=True)
D_ent = h / h**2 * (1 - sp.cos(h * s))
assert sp.simplify(M_bend_expected[0, 5].subs(L, s) - D_ent) == 0
assert sp.simplify(M_bend_expected[1, 5].subs(L, s) - sp.diff(D_ent, s)) == 0
# Symplectic partners of the dispersion column: M_51 = -M_26 and M_52 = -M_16, a consequence of M^T J M = J.
assert sp.simplify(M_bend_expected[4, 0] + M_bend_expected[1, 5]) == 0
assert sp.simplify(M_bend_expected[4, 1] + M_bend_expected[0, 5]) == 0

# %%
# Check 7: steering magnet against expm and against the exact EOM with the kick potential.
THETA_X_NUM, THETA_Y_NUM, LENGTH_STEER = 0.6 * AMPLITUDE, -0.4 * AMPLITUDE, 0.3
steer_values = {theta_x: THETA_X_NUM, theta_y: THETA_Y_NUM, gamma0: GAMMA0_NUM, L: LENGTH_STEER}
M_hat_num = np.array(M_hat_expected.subs(steer_values).evalf(), dtype=float)
A_hat_num = np.array(A_hat.subs(steer_values).evalf(), dtype=float)
err_expm = np.max(np.abs(M_hat_num - expm(A_hat_num * LENGTH_STEER)))
print(f"steering  max |closed form - expm| = {err_expm:.2e}")
assert err_expm < 1.0e-12

steer_func = sp.lambdify([*state, theta_x, theta_y, L, beta0], rhs_steer, "numpy")


def rhs_steer_num(_s: float, u: np.ndarray) -> list:
    """Exact EOM of the steering magnet (h = k = 0) with the kick potential."""
    return steer_func(*u, THETA_X_NUM, THETA_Y_NUM, LENGTH_STEER, BETA0_NUM)


sol = solve_ivp(rhs_steer_num, (0.0, LENGTH_STEER), u_start, rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
u_linear_steer = M_hat_num @ np.append(u_start, 1.0)
rel_err = np.max(np.abs(sol.y[:, -1] - u_linear_steer[:6])) / AMPLITUDE
print(f"steering  max |exact - linear| / amplitude = {rel_err:.2e}")
assert rel_err < REL_TOL_EXACT

# %%
# Check 8: skew quadrupole magnet against expm, the exact EOM, composition, and the limit k_skew -> 0.
skew_func = sp.lambdify([*state, k_skew, beta0], rhs_skew, "numpy")
for sign in (1.0, -1.0):
    k_skew_num = sign * K_NUM
    M_skew_num = np.array((M_skew_f if sign > 0 else M_skew_d).subs({g: G_NUM, gamma0: GAMMA0_NUM, L: LENGTH_QUAD}).evalf(),
                          dtype=float)
    A_skew_num = np.array(A_skew_expected.subs({k_skew: k_skew_num, gamma0: GAMMA0_NUM}).evalf(), dtype=float)
    err_expm = np.max(np.abs(M_skew_num - expm(A_skew_num * LENGTH_QUAD)))
    sol = solve_ivp(lambda _s, u: skew_func(*u, k_skew_num, BETA0_NUM), (0.0, LENGTH_QUAD), u_start,
                    rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    rel_err = np.max(np.abs(sol.y[:, -1] - M_skew_num @ u_start)) / AMPLITUDE
    print(f"skew k={k_skew_num:+.1f}  max |closed - expm| = {err_expm:.2e}  max |exact - linear| / amplitude = {rel_err:.2e}")
    assert err_expm < 1.0e-12
    assert rel_err < REL_TOL_EXACT

diff_expr = (M_skew_f.subs(L, L1 + L2) - M_skew_f.subs(L, L2) * M_skew_f.subs(L, L1)).applyfunc(
    lambda e: sp.simplify(sp.expand_trig(sp.expand(e.rewrite(sp.exp)))))
assert diff_expr == sp.zeros(6, 6)
M_skew_k0 = M_skew_f.applyfunc(lambda e: sp.limit(e, g, 0))
assert sp.simplify(M_skew_k0 - M_drift_expected) == sp.zeros(6, 6)

# %%
# Check 9: offset quadrupole magnet against expm and the exact EOM for both signs of k.
DX_NUM, DY_NUM = 0.8 * AMPLITUDE, -0.5 * AMPLITUDE
off_func = sp.lambdify([*state, k, dx_off, dy_off, beta0], rhs_off, "numpy")
for name, k_num in (("k=g^2", K_NUM), ("k=-g^2", -K_NUM)):
    M_hat_off, A_hat_off = offq[name]
    values = {g: G_NUM, gamma0: GAMMA0_NUM, L: LENGTH_QUAD, dx_off: DX_NUM, dy_off: DY_NUM, k: k_num}
    M_hat_num = np.array(M_hat_off.subs(values).evalf(), dtype=float)
    A_hat_num = np.array(A_hat_off.subs(values).evalf(), dtype=float)
    err_expm = np.max(np.abs(M_hat_num - expm(A_hat_num * LENGTH_QUAD)))
    sol = solve_ivp(lambda _s, u: off_func(*u, k_num, DX_NUM, DY_NUM, BETA0_NUM), (0.0, LENGTH_QUAD), u_start,
                    rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    rel_err = np.max(np.abs(sol.y[:, -1] - (M_hat_num @ np.append(u_start, 1.0))[:6])) / AMPLITUDE
    print(f"offset quad {name:7s} max |closed - expm| = {err_expm:.2e}  max |exact - linear| / amplitude = {rel_err:.2e}")
    assert err_expm < 1.0e-12
    assert rel_err < REL_TOL_EXACT

# %% [markdown]
# ## 11. Summary and open points
#
# 1. $\mathbf{M}' = \mathbf{A}\mathbf{M}$, $\mathbf{M}(0) = \mathbf{I}$; for constant $h$ and $k$,
#    $\mathbf{M} = \exp(\mathbf{A}L)$. The matrices are symplectic and $\det\mathbf{M} = 1$.
# 2. Drift space: $\mathbf{M} = \mathbf{I} + \mathbf{A}L$ because $\mathbf{A}^2 = 0$; slip $M_{56} = L/\gamma_0^2$.
# 3. Sector dipole magnet: trigonometric horizontal block with the bend angle $\theta = hL$, dispersion column
#    $(\rho(1-\cos\theta),\ \sin\theta)$, path-length row $(-\sin\theta,\ -\rho(1-\cos\theta))$, free vertical motion,
#    and $M_{56} = L/\gamma_0^2 - \rho(\theta - \sin\theta)$.
# 4. Quadrupole magnet: trigonometric block in the focusing plane, hyperbolic block in the defocusing plane, no
#    dispersion, and $M_{56} = L/\gamma_0^2$. The thin-lens limit has the focal length $f = 1/(kL)$.
# 5. Skew quadrupole magnet: $x \pm y$ follow the trigonometric and the hyperbolic quadrupole blocks, giving
#    $\mathbf{M}_\mathrm{skew}$, a normal quadrupole rotated by $45^\circ$. The thin-lens limit is the coupled kick
#    $\Delta p_x = -\grave{q}\,y$, $\Delta p_y = -\grave{q}\,x$.
# 6. Steering magnet: the affine map $\mathbf{u}(L) = \mathbf{M}_\mathrm{drift}(L)\,\mathbf{u}(0) +
#    (\theta_x L/2,\ \theta_x,\ \theta_y L/2,\ \theta_y,\ 0,\ 0)^\mathsf{T}$, written as a $7\times 7$ matrix with the
#    constant $1$ appended to the phase-space vector. It equals a thin kick between two drift spaces of length $L/2$.
# 7. Offset quadrupole magnet: $\mathbf{u}' = \mathbf{A}_\mathrm{quad}(\mathbf{u} - \mathbf{d})$ gives the affine map
#    with $\mathbf{M}_\mathrm{quad}$ and $\mathbf{m} = (\mathbf{I} - \mathbf{M}_\mathrm{quad})\mathbf{d}$. It is a thin kick
#    $(q\Delta_x, -q\Delta_y)$ for a thin lens and equals a steering magnet for small $g$.
# 8. All closed forms were checked against $\exp(\mathbf{A}L)$ and against the exact nonlinear EOM at small amplitude.
#
# Open points (not covered here):
#
# - Edge focusing of dipole magnets with end-face angles, and fringe fields.
# - The combined-function magnet ($h \neq 0$, $k \neq 0$), whose horizontal block uses $K^2 = h^2 + k$.
# - Other x-y coupling elements such as a solenoid.
# - RF cavities, which make $\delta$ non-constant, and nonlinear (sextupole and octupole) elements.

# %% [markdown]
# ## License
#
# The narrative text in this notebook is licensed under
# [CC BY 4.0](../../LICENSES/CC-BY-4.0.txt). Code is licensed under GPL-3.0-or-later.
# See [LICENSING.md](../../LICENSING.md).
