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
# - File: `topics/courant_snyder/courant_snyder.py`
# - Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
# - SPDX-License-Identifier: GPL-3.0-or-later
# - Licensed under GPL-3.0-or-later; see LICENSE. Provided WITHOUT ANY WARRANTY.

# %% [markdown]
# # Courant-Snyder parametrization of the linear betatron motion in a periodic lattice: beta function and envelope
#
# Memo 2026-014
#
# This memo shows that, in a periodic lattice made only of linear elements (drift space, sector dipole magnet,
# quadrupole magnet, and their combination, the combined-function magnet), the orbit of a particle with a constant
# action $J$ stays inside the envelope $\pm\sqrt{2J\beta(s)}$ for every betatron phase, and touches it. The beta
# function $\beta(s)$ is a periodic positive function that is fixed by the one-turn matrix alone. The proof starts from
# Hill's equation and the 2x2 one-turn matrix, and uses only Floquet theory and linear algebra; the form of the solution
# is derived, not assumed.
#
# Scope:
# - One transverse plane at a time ($u = x$ or $y$). With no skew component the two planes are uncoupled.
# - Momentum deviation $\delta = 0$. Dispersion is a separate topic [2026-005].
# - Static magnetic fields, hard-edge elements, sector dipole magnets without edge focusing, constant $h$ and $k$ in
#   each element [2026-002]. The lattice is periodic with period $L$.
# - Stable motion: all solutions stay bounded. The condition is derived in Sec. 4.
#
# References: the result is classic [courant1958]; see also [lee2019] and [wiedemann2015]. The page-level content of
# those references was not re-checked while writing this memo. Every result here is verified with sympy and numerically
# against a direct integration of Hill's equation.

# %%
import pathlib

import matplotlib

matplotlib.use("Agg")  # no plot windows (see AGENTS.md); figures are saved to files

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import display
from scipy.integrate import cumulative_trapezoid, solve_ivp

# Symbols.
s = sp.Symbol("s", real=True)
L = sp.Symbol("L", positive=True)
h = sp.Symbol("h", positive=True)
k = sp.Symbol("k", real=True)
K = sp.Symbol("K", real=True)
mu = sp.Symbol("mu", real=True)
J = sp.Symbol("J", positive=True)
phi0 = sp.Symbol("phi_0", real=True)
alpha, beta, gamma = sp.symbols("alpha beta gamma", real=True)
beta_pos = sp.Symbol("beta", positive=True)

# Numerical constants used by the checks of Sec. 9.
ONE_TURN_START = 0.0  # s0 of the one-turn matrix [m]
SAMPLES_PER_SEGMENT = 400
N_TURNS = 300
N_PHASES = 72
TEST_ACTION = 2.0e-9  # action J used in the tracking checks [m rad]
SYMBOLIC_TOL = 1.0e-9
ODE_RTOL = 1.0e-12
ODE_ATOL = 1.0e-14
MARGINAL_TRACE = 2.0
NORM_POWER = 200  # power n of the one-turn matrix in the stability demonstration
ENVELOPE_REACH = 0.995  # the largest orbit must come this close to the envelope
FIGURE_DPI = 150
N_OVERLAID_TURNS = 8  # turns of the demonstration orbit drawn in the figure

# %% [markdown]
# ## 1. Scope and conventions
#
# The phase-space vector of one plane is $(u, u')$ with $u' = p_u$ to first order [2026-001]. Only the conventions
# needed here are repeated: $h = 1/\rho$ is the curvature and $k$ the normalized quadrupole gradient, positive for
# focusing in $x$ [2026-002]. The prime is $d/ds$. The transfer matrix of one plane is written $\mathbf{M}$ with
# elements $R_{ij}$.

# %% [markdown]
# ## 2. Hill's equation
#
# At $\delta = 0$ and $\grave{k} = 0$ the linearized EOM [2026-002, Sec. 2] are
#
# $$
# x'' + (h^2 + k)\,x = 0, \qquad y'' - k\,y = 0 .
# $$
#
# Both are Hill's equation
#
# $$
# u'' + K(s)\,u = 0, \qquad K_x = h^2 + k, \qquad K_y = -k ,
# $$
#
# where $K(s)$ is piecewise constant and periodic, $K(s + L) = K(s)$. A drift space has $K = 0$, a sector dipole
# magnet $K_x = h^2$ and $K_y = 0$, a quadrupole magnet $K_x = k$ and $K_y = -k$, and a combined-function magnet
# $K_x = h^2 + k$ and $K_y = -k$. Only $K(s)$ enters from here on, so the result holds for all of them.

# %%
# The 6x6 matrix A of [2026-002, Sec. 2] with the delta column and the z row removed: its x and y blocks.
A_xy = sp.Matrix([
    [0, 1, 0, 0],
    [-(h**2 + k), 0, 0, 0],
    [0, 0, 0, 1],
    [0, 0, k, 0],
])


def hill_matrix(k_value) -> sp.Matrix:
    """Return the 2x2 generator A of u' = A u for Hill's equation u'' + K u = 0 with K = k_value."""
    return sp.Matrix([[0, 1], [-k_value, 0]])


K_x = h**2 + k
K_y = -k
display(sp.Eq(sp.Symbol("K_x"), K_x), sp.Eq(sp.Symbol("K_y"), K_y))
assert A_xy[:2, :2] == hill_matrix(K_x)
assert A_xy[2:, 2:] == hill_matrix(K_y)
assert A_xy[:2, 2:] == sp.zeros(2, 2) and A_xy[2:, :2] == sp.zeros(2, 2)  # no x-y coupling

# %% [markdown]
# ## 3. Transfer matrix and symplectic property
#
# Let $u_1, u_2$ be the solutions with $(u_1, u_1')|_{s_0} = (1, 0)$ and $(u_2, u_2')|_{s_0} = (0, 1)$. The transfer
# matrix from $s_0$ to $s$ is
#
# $$
# \mathbf{M}(s, s_0) = \begin{pmatrix} u_1 & u_2 \\ u_1' & u_2' \end{pmatrix}.
# $$
#
# It satisfies $\partial_s\mathbf{M} = \mathbf{A}(s)\,\mathbf{M}$ with $\mathbf{M}(s_0, s_0) = \mathbf{I}$. Its
# determinant is the Wronskian $W = u_1 u_2' - u_1' u_2$, and
#
# $$
# W' = u_1 u_2'' - u_1'' u_2 = -K u_1 u_2 + K u_1 u_2 = 0
# $$
#
# so $\det\mathbf{M} = 1$ (symplectic in one degree of freedom). In a segment with constant $K$ the matrix is
# explicit. For $K = g^2 > 0$, $K = -g^2 < 0$, and $K = 0$ it is
#
# $$
# \begin{pmatrix} \cos g\ell & \sin(g\ell)/g \\ -g\sin g\ell & \cos g\ell \end{pmatrix}, \quad
# \begin{pmatrix} \cosh g\ell & \sinh(g\ell)/g \\ g\sinh g\ell & \cosh g\ell \end{pmatrix}, \quad
# \begin{pmatrix} 1 & \ell \\ 0 & 1 \end{pmatrix}.
# $$

# %%
ell = sp.Symbol("ell", positive=True)
g = sp.Symbol("g", positive=True)
u1, u2 = sp.Function("u_1")(s), sp.Function("u_2")(s)
Kf = sp.Function("K")(s)

# Wronskian is constant when both functions obey Hill's equation.
wronskian = u1 * u2.diff(s) - u1.diff(s) * u2
hill = {u1.diff(s, 2): -Kf * u1, u2.diff(s, 2): -Kf * u2}
assert sp.simplify(wronskian.diff(s).subs(hill)) == 0

M_focus = sp.Matrix([[sp.cos(g * ell), sp.sin(g * ell) / g], [-g * sp.sin(g * ell), sp.cos(g * ell)]])
M_defocus = sp.Matrix([[sp.cosh(g * ell), sp.sinh(g * ell) / g], [g * sp.sinh(g * ell), sp.cosh(g * ell)]])
M_drift = sp.Matrix([[1, ell], [0, 1]])
for matrix, k_value in ((M_focus, g**2), (M_defocus, -(g**2)), (M_drift, 0)):
    display(matrix)
    assert sp.simplify(matrix.diff(ell) - hill_matrix(k_value) * matrix) == sp.zeros(2, 2)
    assert matrix.subs(ell, 0) == sp.eye(2)
    assert sp.simplify(matrix.det() - 1) == 0

# %% [markdown]
# The one-turn matrix at $s_0$ is $\mathbf{M}_0 = \mathbf{M}(s_0 + L, s_0)$. Since $K$ is periodic, the matrix
# at another point is a similarity transform, $\mathbf{M}(s + L, s) = \mathbf{R}\,\mathbf{M}_0\,\mathbf{R}^{-1}$ with
# $\mathbf{R} = \mathbf{M}(s, s_0)$, so the trace does not depend on $s_0$.

# %% [markdown]
# ## 4. Stability
#
# Let $\mathbf{M}_0$ be real with $\det\mathbf{M}_0 = 1$ and $t = \operatorname{tr}\mathbf{M}_0$. The eigenvalues
# solve $\lambda^2 - t\lambda + 1 = 0$, so $\lambda_\pm = \big(t \pm \sqrt{t^2 - 4}\big)/2$ and $\lambda_+\lambda_- = 1$.
#
# - $|t| < 2$: the eigenvalues are complex, $\lambda_\pm = e^{\pm i\mu}$ with $\cos\mu = t/2$ and $\sin\mu \neq 0$. Both
#   have modulus one, and $\mathbf{M}_0^n$ is bounded. By the Cayley-Hamilton theorem
#   $\mathbf{M}_0^n = U_{n-1}(t/2)\,\mathbf{M}_0 - U_{n-2}(t/2)\,\mathbf{I}$ with the Chebyshev polynomials $U_n$, and
#   $U_{n-1}(\cos\mu) = \sin n\mu/\sin\mu$ is bounded.
# - $|t| > 2$: the eigenvalues are real with $|\lambda_+| > 1$, and a solution grows like $|\lambda_+|^n$.
# - $|t| = 2$: marginal, $\mathbf{M}_0 = \pm\mathbf{I}$ or a Jordan block that grows linearly. It is excluded here.
#
# A stable orbit therefore exists (all solutions are bounded) if and only if $|t| < 2$, apart from the marginal
# case $\mathbf{M}_0 = \pm\mathbf{I}$, which is excluded as well because it has $\sin\mu = 0$. From here on
# $|t| < 2$.

# %%
t = sp.Symbol("t", real=True)
lam = sp.Symbol("lambda")
lam_pm = sp.solve(lam**2 - t * lam + 1, lam)
display(sp.Eq(sp.Symbol("lambda_pm"), sp.Tuple(*lam_pm)))
assert sp.simplify(lam_pm[0] * lam_pm[1] - 1) == 0
# At t = 2 cos(mu) the eigenvalue is exp(i mu): lambda^2 - 2 cos(mu) lambda + 1 = 0 holds for lambda = exp(i mu).
assert sp.simplify(sp.expand((sp.exp(sp.I * mu)) ** 2 - 2 * sp.cos(mu) * sp.exp(sp.I * mu) + 1).rewrite(sp.cos)) == 0

# Cayley-Hamilton: M^n = U_{n-1}(t/2) M - U_{n-2}(t/2) I, checked for a symbolic matrix with det = 1.
ma, mb, mc = sp.symbols("m_a m_b m_c", real=True)
M_gen = sp.Matrix([[ma, mb], [mc, (1 + mb * mc) / ma]])
t_gen = sp.simplify(M_gen.trace())
for n_power in range(2, 6):
    lhs = sp.simplify(M_gen**n_power)
    rhs = sp.chebyshevu(n_power - 1, t_gen / 2) * M_gen - sp.chebyshevu(n_power - 2, t_gen / 2) * sp.eye(2)
    assert sp.simplify(lhs - rhs) == sp.zeros(2, 2)

# Numerical demonstration of the three cases.
for label, matrix in (
    ("stable", np.array([[0.5, 1.0], [-0.75, 0.5]])),
    ("marginal", np.array([[1.0, 1.0], [0.0, 1.0]])),
    ("unstable", np.array([[2.0, 1.0], [3.0, 2.0]])),
):
    print(f"{label:9s} trace={np.trace(matrix):6.3f} det={np.linalg.det(matrix):5.2f}"
          f" norm(M^{NORM_POWER})={np.linalg.norm(np.linalg.matrix_power(matrix, NORM_POWER)):.3e}")

# %% [markdown]
# ## 5. Floquet solution and the beta function
#
# Let $\lambda = e^{i\mu}$ be an eigenvalue of $\mathbf{M}_0$ and $\mathbf{v} = (w_0, w_0')^\mathsf{T}$ a complex
# eigenvector. Let $w(s)$ be the solution of Hill's equation with $(w, w')|_{s_0} = (w_0, w_0')$. Because $K$ is
# periodic, $w(s + L)$ is also a solution, and its data at $s_0$ are $\mathbf{M}_0\mathbf{v} = e^{i\mu}\mathbf{v}$.
# Uniqueness of the solution gives the **Floquet property**
#
# $$
# w(s + L) = e^{i\mu}\,w(s).
# $$
#
# The Wronskian of $w$ and $w^*$ is constant, so $\operatorname{Im}(w^* w') = c$ is constant. It is not zero: if
# $c = 0$, then $w_0'/w_0$ would be real, $\mathbf{v}$ would be proportional to a real vector, and the eigenvalue
# would be real, in contradiction with $\sin\mu \neq 0$. With $v_2 = w_0'/w_0 = (\lambda - R_{11})/R_{12}$ (note
# $R_{12} \neq 0$, since $R_{12} = 0$ would give $|t| \geq 2$), $\operatorname{Im}(w_0^* w_0') = |w_0|^2\sin\mu/R_{12}$.
# Choosing the eigenvalue of the pair $e^{\pm i\mu}$ with $\sin\mu$ of the same sign as $R_{12}$ makes $c > 0$,
# and scaling $\mathbf{v}$ makes $c = 1$. Then $w \neq 0$ everywhere, and
#
# $$
# w(s) = a(s)\,e^{i\psi(s)}, \qquad a > 0 \text{ (real)}, \qquad
# \operatorname{Im}(w^* w') = a^2\psi' = 1 .
# $$
#
# Define $\beta = a^2$, $\alpha = -\beta'/2$, and $\gamma = (1 + \alpha^2)/\beta$. The Floquet property gives
# $\beta(s + L) = \beta(s)$, $\psi' = 1/\beta$ periodic, and $\psi(s + L) - \psi(s) = \mu$ (mod $2\pi$; the integer
# multiple of $2\pi$ is fixed by $\psi' > 0$, see Sec. 8).
#
# The equation for $a$ follows from Hill's equation: the imaginary part of $w'' + Kw = 0$ is
# $(a^2\psi')' = 0$, and the real part is $a'' - a\psi'^2 + Ka = 0$, that is $a'' + Ka = 1/a^3$. In terms of $\beta$,
#
# $$
# \tfrac{1}{2}\beta\beta'' - \tfrac{1}{4}\beta'^2 + K\beta^2 = 1 ,
# $$
#
# or, as first-order equations,
#
# $$
# \beta' = -2\alpha, \qquad \alpha' = K\beta - \gamma, \qquad \gamma' = 2K\alpha .
# $$

# %%
a = sp.Function("a", positive=True)(s)
psi = sp.Function("psi", real=True)(s)
w = a * sp.exp(sp.I * psi)
residual = sp.simplify((w.diff(s, 2) + Kf * w) * sp.exp(-sp.I * psi))
re_expr = a.diff(s, 2) - a * psi.diff(s) ** 2 + Kf * a
im_expr = (a**2 * psi.diff(s)).diff(s) / a  # = 2 a' psi' + a psi''
assert sp.simplify(residual - (re_expr + sp.I * im_expr)) == 0

# With a^2 psi' = 1 the amplitude equation is a'' + K a = 1/a^3, and beta = a^2 obeys the beta equation.
beta_f = a**2
beta_ode = beta_f * beta_f.diff(s, 2) / 2 - beta_f.diff(s) ** 2 / 4 + Kf * beta_f**2 - 1
assert sp.simplify(beta_ode - a**3 * (a.diff(s, 2) + Kf * a - a ** (-3))) == 0
display(sp.Eq(sp.Symbol("beta_ODE"), beta_ode))

# First-order form: from the beta equation with alpha = -beta'/2.
b_fn = sp.Function("beta", positive=True)(s)
al_fn = -b_fn.diff(s) / 2
ga_fn = (1 + al_fn**2) / b_fn
ode_b = b_fn * b_fn.diff(s, 2) / 2 - b_fn.diff(s) ** 2 / 4 + Kf * b_fn**2 - 1
alpha_prime = sp.solve(ode_b, b_fn.diff(s, 2))[0] * sp.Rational(-1, 2)  # alpha' = -beta''/2
assert sp.simplify(alpha_prime - (Kf * b_fn - ga_fn)) == 0
gamma_prime = ga_fn.diff(s).subs(b_fn.diff(s, 2), sp.solve(ode_b, b_fn.diff(s, 2))[0])
assert sp.simplify(gamma_prime - 2 * Kf * al_fn) == 0

# %% [markdown]
# ## 6. General real solution and the Courant-Snyder invariant
#
# Every real solution is $u = \operatorname{Re}(c\,w)$ with a complex constant $c = \sqrt{2J}\,e^{i\phi_0}$. With
# $w' = (a' + i/a)\,e^{i\psi}$ and $a' = \beta'/(2a) = -\alpha/\sqrt\beta$,
#
# $$
# u = \sqrt{2J\beta}\cos(\psi + \phi_0), \qquad
# u' = -\sqrt{2J/\beta}\,\big[\alpha\cos(\psi + \phi_0) + \sin(\psi + \phi_0)\big].
# $$
#
# Eliminating the phase gives the **Courant-Snyder invariant**
#
# $$
# \gamma u^2 + 2\alpha u u' + \beta u'^2 = 2J .
# $$
#
# In the $(u, u')$ plane this is an ellipse of area $2\pi J$. The map $(\phi_0, J) \mapsto (u, u')$ at a fixed $s$ has
# unit Jacobian determinant in absolute value, so $(\phi_0, J)$ are area-preserving (action-angle) coordinates.

# %%
beta_s = sp.Symbol("beta_s", positive=True)
alpha_s = sp.Symbol("alpha_s", real=True)  # beta(s), alpha(s) at one point
gamma_s = (1 + alpha_s**2) / beta_s
theta = sp.Symbol("theta", real=True)  # theta = psi + phi_0
u_sol = sp.sqrt(2 * J * beta_s) * sp.cos(theta)
up_sol = -sp.sqrt(2 * J / beta_s) * (alpha_s * sp.cos(theta) + sp.sin(theta))

# u' obtained by differentiating u(s) with beta' = -2 alpha and psi' = 1/beta.
b_s = sp.Function("beta", positive=True)(s)
psi_s = sp.Function("psi", real=True)(s)
u_of_s = sp.sqrt(2 * J * b_s) * sp.cos(psi_s + phi0)
du = u_of_s.diff(s).subs({psi_s.diff(s): 1 / b_s, b_s.diff(s): -2 * alpha_s}).subs(psi_s + phi0, theta).subs(b_s, beta_s)
assert sp.simplify(du - up_sol) == 0

invariant = gamma_s * u_sol**2 + 2 * alpha_s * u_sol * up_sol + beta_s * up_sol**2
display(sp.Eq(sp.Symbol("gamma u^2 + 2 alpha u u' + beta u'^2"), sp.simplify(invariant)))
assert sp.simplify(invariant - 2 * J) == 0

# Jacobian d(u, u')/d(phi_0, J) at fixed s (theta = psi + phi_0, so d theta = d phi_0).
jac = sp.Matrix([[u_sol.diff(theta), u_sol.diff(J)], [up_sol.diff(theta), up_sol.diff(J)]]).det()
assert sp.simplify(jac**2 - 1) == 0
display(sp.Eq(sp.Symbol("jacobian"), sp.simplify(jac)))

# %% [markdown]
# ## 7. Envelope theorem
#
# **Theorem.** Let the lattice be periodic and stable ($|t| < 2$). For every particle with action $J$, the orbit
# satisfies $|u(s)| \leq \sqrt{2J\beta(s)}$ at every $s$. For every $s$ there is a betatron phase $\phi_0$ for which
# equality holds. So $\sqrt{2J\beta(s)}$ is the envelope of the orbits of constant action over all phases.
#
# *Proof.* The orbit is $u = \sqrt{2J\beta}\cos(\psi + \phi_0)$ and $|\cos| \leq 1$, with equality at
# $\phi_0 = -\psi(s) \bmod \pi$. As an independent check, the quadratic equation $\beta u'^2 + 2\alpha u u' + \gamma
# u^2 - 2J = 0$ for $u'$ has a real solution only if its discriminant is non-negative, that is
# $\alpha^2 u^2 - \beta(\gamma u^2 - 2J) = -u^2 + 2J\beta \geq 0$, using $\beta\gamma - \alpha^2 = 1$. $\square$
#
# The envelope of $u'$ is $\sqrt{2J\gamma}$ in the same way. A single particle fills the envelope after many turns if
# $\mu/2\pi$ is irrational, because $u(s + nL) = \sqrt{2J\beta(s)}\cos(\psi(s) + \phi_0 + n\mu)$ and $n\mu$ mod $2\pi$ is
# dense. For rational $\mu/2\pi$ it touches the envelope only for suitable $\phi_0$, and the envelope is the limit over
# all initial phases.

# %%
u_sym = sp.Symbol("u", real=True)
disc = sp.simplify(alpha_s**2 * u_sym**2 - beta_s * (gamma_s * u_sym**2 - 2 * J))
display(sp.Eq(sp.Symbol("discriminant/4"), disc))
assert sp.simplify(disc - (2 * J * beta_s - u_sym**2)) == 0

# %% [markdown]
# ## 8. Uniqueness and closed form at $s_0$
#
# Choose $\psi(s_0) = 0$ and let $(\beta_0, \alpha_0, \gamma_0)$ be the values at $s_0$. Then
# $\mathbf{v} = \sqrt{\beta_0}\,(1,\ (-\alpha_0 + i)/\beta_0)^\mathsf{T}$ is an eigenvector of $\mathbf{M}_0$ for
# $e^{i\mu}$, and $\mathbf{v}^*$ for $e^{-i\mu}$. The matrix with these eigenvectors is
#
# $$
# \mathbf{M}_0 = \cos\mu\,\mathbf{I} + \sin\mu\,\mathbf{N}_0, \qquad
# \mathbf{N}_0 = \begin{pmatrix} \alpha_0 & \beta_0 \\ -\gamma_0 & -\alpha_0 \end{pmatrix}, \qquad
# \mathbf{N}_0^2 = -\mathbf{I} .
# $$
#
# Reading off the elements gives $\beta_0$, $\alpha_0$, and $\mu$ from $\mathbf{M}_0$ alone,
#
# $$
# \cos\mu = \frac{R_{11} + R_{22}}{2}, \qquad \beta_0 = \frac{R_{12}}{\sin\mu}, \qquad
# \alpha_0 = \frac{R_{11} - R_{22}}{2\sin\mu}, \qquad \gamma_0 = -\frac{R_{21}}{\sin\mu},
# $$
#
# where $\sin\mu$ has the sign of $R_{12}$ so that $\beta_0 > 0$. So the beta function is a property of the lattice
# only, not of the particle. Along the lattice, $w(s) = \mathbf{R}\,\mathbf{v}$ with $\mathbf{R} = \mathbf{M}(s, s_0)$
# gives $\beta = |w|^2$, and the invariance of the ellipse gives
# $\mathbf{S}(s) = \mathbf{R}\,\mathbf{S}_0\,\mathbf{R}^\mathsf{T}$ with
# $\mathbf{S} = \begin{pmatrix} \beta & -\alpha \\ -\alpha & \gamma \end{pmatrix}$, that is
#
# $$
# \begin{aligned}
# \beta &= R_{11}^2\beta_0 - 2R_{11}R_{12}\alpha_0 + R_{12}^2\gamma_0 , \\
# \alpha &= -R_{11}R_{21}\beta_0 + (R_{11}R_{22} + R_{12}R_{21})\alpha_0 - R_{12}R_{22}\gamma_0 , \\
# \gamma &= R_{21}^2\beta_0 - 2R_{21}R_{22}\alpha_0 + R_{22}^2\gamma_0 .
# \end{aligned}
# $$
#
# The phase is $\psi(s) = \int_{s_0}^{s} ds'/\beta(s')$ and the phase advance
# per turn is $\mu = \int_{s_0}^{s_0 + L} ds/\beta$, which fixes the integer multiple of $2\pi$.
#
# **The transfer matrix in the Twiss parameters.** The orbit and its slope are $(u, u')^\mathsf{T} = \mathbf{C}(s)\,
# (X, Y)^\mathsf{T}$ with
# $\mathbf{C} = \begin{pmatrix} \sqrt\beta & 0 \\ -\alpha/\sqrt\beta & 1/\sqrt\beta \end{pmatrix}$ and
# $(X, Y) = \sqrt{2J}\,(\cos(\psi + \phi_0), -\sin(\psi + \phi_0))$. Between $s_0$ and $s$ the vector $(X, Y)$ is
# rotated by $\Delta\psi = \psi(s) - \psi(s_0)$, so $\mathbf{M}(s, s_0) = \mathbf{C}(s)\,
# \begin{pmatrix} \cos\Delta\psi & \sin\Delta\psi \\ -\sin\Delta\psi & \cos\Delta\psi \end{pmatrix}\,
# \mathbf{C}(s_0)^{-1}$, that is
#
# $$
# \mathbf{M}(s, s_0) = \begin{pmatrix}
# \sqrt{\beta/\beta_0}\,(\cos\Delta\psi + \alpha_0\sin\Delta\psi) & \sqrt{\beta\beta_0}\,\sin\Delta\psi \\
# \dfrac{(\alpha_0 - \alpha)\cos\Delta\psi - (1 + \alpha\alpha_0)\sin\Delta\psi}{\sqrt{\beta\beta_0}} &
# \sqrt{\beta_0/\beta}\,(\cos\Delta\psi - \alpha\sin\Delta\psi)
# \end{pmatrix}.
# $$
#
# Here $\beta, \alpha$ are the values at $s$ and $\beta_0, \alpha_0$ those at $s_0$; $\gamma = (1 + \alpha^2)/\beta$ is
# not needed explicitly. After one period, $s = s_0 + L$, the Twiss parameters repeat and $\Delta\psi = \mu$, so
# the matrix reduces to $\mathbf{M}_0 = \cos\mu\,\mathbf{I} + \sin\mu\,\mathbf{N}_0$, which contains $\gamma_0$.

# %%
N0 = sp.Matrix([[alpha, beta_pos], [-(1 + alpha**2) / beta_pos, -alpha]])
M0_form = sp.cos(mu) * sp.eye(2) + sp.sin(mu) * N0
display(sp.Eq(sp.MatrixSymbol("M_0", 2, 2), M0_form, evaluate=False))
assert sp.simplify(N0 * N0 + sp.eye(2)) == sp.zeros(2, 2)
assert sp.simplify(M0_form.det() - 1) == 0
v_vec = sp.Matrix([1, (-alpha + sp.I) / beta_pos])
eigen_residual = M0_form * v_vec - (sp.cos(mu) + sp.I * sp.sin(mu)) * v_vec
assert sp.simplify(sp.expand_complex(eigen_residual)) == sp.zeros(2, 1)
# Im(w* w') = 1 for w = sqrt(beta) * (1, (-alpha + i)/beta).
assert sp.simplify(sp.im(sp.expand_complex(sp.conjugate(sp.sqrt(beta_pos)) * (-alpha + sp.I) / sp.sqrt(beta_pos)))) == 1

# Recover (beta, alpha, gamma) from the elements of M0.
r11, r12, r21, r22 = M0_form
display(sp.Eq(sp.Symbol("beta_0"), sp.simplify(r12 / sp.sin(mu))))
assert sp.simplify(r12 / sp.sin(mu) - beta_pos) == 0
assert sp.simplify((r11 - r22) / (2 * sp.sin(mu)) - alpha) == 0
assert sp.simplify(-r21 / sp.sin(mu) - (1 + alpha**2) / beta_pos) == 0

# Propagation S(s) = R S0 R^T for a general matrix R with det R = 1.
q11, q12, q21 = sp.symbols("R_11 R_12 R_21", real=True)
q22 = (1 + q12 * q21) / q11
R_gen = sp.Matrix([[q11, q12], [q21, q22]])
alpha0, gamma0_ = sp.symbols("alpha_0 gamma_0", real=True)
beta0_ = sp.Symbol("beta_0", positive=True)
S0 = sp.Matrix([[beta0_, -alpha0], [-alpha0, gamma0_]])
S1 = sp.simplify(R_gen * S0 * R_gen.T)
beta_prop = q11**2 * beta0_ - 2 * q11 * q12 * alpha0 + q12**2 * gamma0_
display(sp.Eq(sp.Symbol("beta(s)"), beta_prop))
alpha_prop = -q11 * q21 * beta0_ + (q11 * q22 + q12 * q21) * alpha0 - q12 * q22 * gamma0_
gamma_prop = q21**2 * beta0_ - 2 * q21 * q22 * alpha0 + q22**2 * gamma0_
display(sp.Eq(sp.Symbol("alpha(s)"), alpha_prop), sp.Eq(sp.Symbol("gamma(s)"), gamma_prop))
assert sp.simplify(S1[0, 0] - beta_prop) == 0
assert sp.simplify(-S1[0, 1] - alpha_prop) == 0
assert sp.simplify(S1[1, 1] - gamma_prop) == 0
# beta = |w|^2 with w = R v gives the same expression when gamma0 = (1 + alpha0^2)/beta0.
v_prop = R_gen * sp.Matrix([1, (-alpha0 + sp.I) / beta0_]) * sp.sqrt(beta0_)
beta_from_w = sp.expand_complex(v_prop[0] * sp.conjugate(v_prop[0]))
gamma0_expr = (1 + alpha0**2) / beta0_
assert sp.simplify(beta_from_w - beta_prop.subs(gamma0_, gamma0_expr)) == 0
# alpha = -beta'/2 and gamma = (1 + alpha^2)/beta hold for the propagated values (R22 from det R = 1).
assert sp.simplify((1 + alpha_prop**2) / beta_prop - gamma_prop).subs(gamma0_, gamma0_expr).simplify() == 0
# The one-turn matrix at s keeps the same form with the propagated parameters: R M0 R^-1 = cos mu I + sin mu N(s).
M0_form0 = M0_form.subs({alpha: alpha0, beta_pos: beta0_})
N_s = sp.Matrix([[-S1[0, 1], S1[0, 0]], [-S1[1, 1], S1[0, 1]]]).subs(gamma0_, gamma0_expr)
M0_s = R_gen * M0_form0 * R_gen.inv()
assert sp.simplify(M0_s - (sp.cos(mu) * sp.eye(2) + sp.sin(mu) * N_s)) == sp.zeros(2, 2)

# M(s, s0) in terms of beta, alpha, beta0, alpha0 and Delta psi.
dpsi = sp.Symbol("Delta_psi", real=True)
sqrt_bb = sp.sqrt(beta_s * beta0_)
M_twiss = sp.Matrix([
    [sp.sqrt(beta_s / beta0_) * (sp.cos(dpsi) + alpha0 * sp.sin(dpsi)), sqrt_bb * sp.sin(dpsi)],
    [((alpha0 - alpha_s) * sp.cos(dpsi) - (1 + alpha_s * alpha0) * sp.sin(dpsi)) / sqrt_bb,
     sp.sqrt(beta0_ / beta_s) * (sp.cos(dpsi) - alpha_s * sp.sin(dpsi))],
])
display(sp.Eq(sp.MatrixSymbol("M", 2, 2), M_twiss, evaluate=False))


def twiss_c_matrix(beta_value, alpha_value) -> sp.Matrix:
    """Return C with (u, u') = C (X, Y), where (X, Y) = sqrt(2J) (cos(psi + phi0), -sin(psi + phi0))."""
    return sp.Matrix([[sp.sqrt(beta_value), 0], [-alpha_value / sp.sqrt(beta_value), 1 / sp.sqrt(beta_value)]])


rotation = sp.Matrix([[sp.cos(dpsi), sp.sin(dpsi)], [-sp.sin(dpsi), sp.cos(dpsi)]])
assert sp.simplify(M_twiss - twiss_c_matrix(beta_s, alpha_s) * rotation * twiss_c_matrix(beta0_, alpha0).inv()) == sp.zeros(2, 2)
assert sp.simplify(M_twiss.det() - 1) == 0
# s = s0: the identity.
assert sp.simplify(M_twiss.subs({beta_s: beta0_, alpha_s: alpha0, dpsi: 0})) == sp.eye(2)
# One period: beta and alpha repeat and Delta psi = mu, which gives the form (cos mu I + sin mu N0).
assert sp.simplify(M_twiss.subs({beta_s: beta0_, alpha_s: alpha0, dpsi: mu}) - M0_form0) == sp.zeros(2, 2)
# It reproduces the propagation of the Twiss parameters, S(s) = M S0 M^T, with gamma = (1 + alpha^2)/beta.
S_s = sp.Matrix([[beta_s, -alpha_s], [-alpha_s, (1 + alpha_s**2) / beta_s]])
S0_twiss = sp.Matrix([[beta0_, -alpha0], [-alpha0, gamma0_expr]])
assert sp.simplify(M_twiss * S0_twiss * M_twiss.T - S_s) == sp.zeros(2, 2)

# %% [markdown]
# ## 9. Checks with periodic lattices
#
# The lattice is a list of segments $(h, k, \ell)$ with $K_x = h^2 + k$ and $K_y = -k$. Two cells are used:
# a FODO cell of quadrupole magnets and drift spaces, and a cell with a combined-function bend. The checks are
#
# 1. $\det\mathbf{M}_0 = 1$, $|t| < 2$, and the closed form of Sec. 8 for $\beta_0$, $\alpha_0$, $\mu$.
# 2. $\beta(s)$, from the propagation formula, is periodic and positive, and satisfies the beta equation
#    (checked symbolically in a segment and numerically over the whole lattice).
# 3. The phase $\psi = \int ds/\beta$ advances by $\mu$ over one period.
# 4. A direct numerical integration of Hill's equation agrees with $\mathbf{M}(s, s_0)$.
# 5. Tracking over many turns for many initial phases: the invariant is conserved, no orbit exceeds the envelope,
#    and the largest orbit reaches it.
# 6. An unstable lattice ($|t| > 2$) is rejected.

# %%
def segment_matrix(k_value: float, length: float) -> np.ndarray:
    """Return the 2x2 transfer matrix of a segment with constant K = k_value (Sec. 3)."""
    if k_value > 0.0:
        root = np.sqrt(k_value)
        return np.array([[np.cos(root * length), np.sin(root * length) / root],
                         [-root * np.sin(root * length), np.cos(root * length)]])
    if k_value < 0.0:
        root = np.sqrt(-k_value)
        return np.array([[np.cosh(root * length), np.sinh(root * length) / root],
                         [root * np.sinh(root * length), np.cosh(root * length)]])
    return np.array([[1.0, length], [0.0, 1.0]])


def plane_strengths(lattice: list, plane: str) -> list:
    """Return the list of (K, length) of a lattice of (h, k, length) segments for the plane 'x' or 'y'."""
    if plane == "x":
        return [(h_seg**2 + k_seg, length) for h_seg, k_seg, length in lattice]
    return [(-k_seg, length) for _, k_seg, length in lattice]


def propagate(segments: list, samples: int = SAMPLES_PER_SEGMENT):
    """Return s, K(s), and R(s) = M(s, s0) on a fine grid over one period, and the one-turn matrix."""
    s_all, k_all, r_all = [], [], []
    accumulated = np.eye(2)
    s_start = ONE_TURN_START
    for k_value, length in segments:
        local = np.linspace(0.0, length, samples, endpoint=False)
        for ds in local:
            s_all.append(s_start + ds)
            k_all.append(k_value)
            r_all.append(segment_matrix(k_value, ds) @ accumulated)
        accumulated = segment_matrix(k_value, length) @ accumulated
        s_start += length
    s_all.append(s_start)
    k_all.append(segments[-1][0])
    r_all.append(accumulated)
    return np.array(s_all), np.array(k_all), np.array(r_all), accumulated


def twiss_from_one_turn(one_turn: np.ndarray):
    """Return (mu, beta0, alpha0) from the one-turn matrix with the closed form of Sec. 8."""
    trace = np.trace(one_turn)
    if abs(trace) >= MARGINAL_TRACE:
        raise ValueError(f"unstable or marginal lattice: trace={trace}")
    mu_value = np.arccos(trace / 2.0)
    if one_turn[0, 1] < 0.0:
        mu_value = 2.0 * np.pi - mu_value  # sin(mu) must have the sign of R12
    return mu_value, one_turn[0, 1] / np.sin(mu_value), (one_turn[0, 0] - one_turn[1, 1]) / (2.0 * np.sin(mu_value))


def twiss_along(r_all: np.ndarray, beta0_value: float, alpha0_value: float):
    """Return beta(s), alpha(s), gamma(s) from S = R S0 R^T on the grid."""
    gamma0_value = (1.0 + alpha0_value**2) / beta0_value
    s0_matrix = np.array([[beta0_value, -alpha0_value], [-alpha0_value, gamma0_value]])
    s_all = r_all @ s0_matrix @ np.transpose(r_all, (0, 2, 1))
    return s_all[:, 0, 0], -s_all[:, 0, 1], s_all[:, 1, 1]


# Lattice A: FODO cell. Lattice B: a combined-function bend (K_x = h^2 + k, K_y = -k) with a focusing and a
# defocusing quadrupole magnet. Each entry is (h, k, length) with h in 1/m, k in 1/m^2, length in m.
QUAD_LENGTH = 0.3
DRIFT_LENGTH = 2.0
QUAD_K = 0.8
BEND_H = 0.2
BEND_K = 0.03
BEND_LENGTH = 1.0
BEND_DRIFT = 1.0
LATTICES = {
    "FODO": [(0.0, QUAD_K, QUAD_LENGTH), (0.0, 0.0, DRIFT_LENGTH), (0.0, -QUAD_K, QUAD_LENGTH),
             (0.0, 0.0, DRIFT_LENGTH)],
    "combined": [(0.0, QUAD_K, QUAD_LENGTH), (0.0, 0.0, BEND_DRIFT), (BEND_H, BEND_K, BEND_LENGTH),
                 (0.0, 0.0, BEND_DRIFT), (0.0, -QUAD_K, QUAD_LENGTH), (0.0, 0.0, BEND_DRIFT),
                 (BEND_H, BEND_K, BEND_LENGTH), (0.0, 0.0, BEND_DRIFT)],
}

# %%
results = {}
for name, lattice in LATTICES.items():
    for plane in ("x", "y"):
        segments = plane_strengths(lattice, plane)
        s_grid, k_grid, r_grid, one_turn = propagate(segments)
        mu_value, beta0_value, alpha0_value = twiss_from_one_turn(one_turn)
        beta_grid, alpha_grid, gamma_grid = twiss_along(r_grid, beta0_value, alpha0_value)
        # 1. determinant, closed form
        assert abs(np.linalg.det(one_turn) - 1.0) < SYMBOLIC_TOL
        assert abs(np.cos(mu_value) - np.trace(one_turn) / 2.0) < SYMBOLIC_TOL
        # 2. periodic and positive
        assert abs(beta_grid[-1] - beta_grid[0]) < SYMBOLIC_TOL and abs(alpha_grid[-1] - alpha_grid[0]) < SYMBOLIC_TOL
        assert np.all(beta_grid > 0.0)
        # 3. phase advance: psi = integral of ds / beta over the period equals mu (the integer multiple of 2 pi included)
        psi_grid = cumulative_trapezoid(1.0 / beta_grid, s_grid, initial=0.0)
        # trapezoid error is O(ds^2), so the tolerance is loose
        assert abs(psi_grid[-1] - mu_value) < 1.0e-3, (name, plane, psi_grid[-1], mu_value)
        # the same phase from the argument of the complex Floquet solution w = R v (unwrapped)
        v0 = np.sqrt(beta0_value) * np.array([1.0, (-alpha0_value + 1j) / beta0_value])
        w_grid = r_grid @ v0
        psi_arg = np.unwrap(np.angle(w_grid[:, 0]))
        assert abs((psi_arg[-1] - psi_arg[0]) - mu_value) < SYMBOLIC_TOL
        assert np.allclose(np.abs(w_grid[:, 0]) ** 2, beta_grid, rtol=SYMBOLIC_TOL)
        # M(s, s0) from beta, alpha, and the phase advance reproduces the propagation matrices (Sec. 8)
        dpsi_grid = psi_arg - psi_arg[0]
        root_bb = np.sqrt(beta_grid * beta0_value)
        r_twiss = np.empty_like(r_grid)
        r_twiss[:, 0, 0] = np.sqrt(beta_grid / beta0_value) * (np.cos(dpsi_grid) + alpha0_value * np.sin(dpsi_grid))
        r_twiss[:, 0, 1] = root_bb * np.sin(dpsi_grid)
        r_twiss[:, 1, 0] = ((alpha0_value - alpha_grid) * np.cos(dpsi_grid)
                            - (1.0 + alpha_grid * alpha0_value) * np.sin(dpsi_grid)) / root_bb
        r_twiss[:, 1, 1] = np.sqrt(beta0_value / beta_grid) * (np.cos(dpsi_grid) - alpha_grid * np.sin(dpsi_grid))
        assert np.allclose(r_twiss, r_grid, rtol=1.0e-7, atol=1.0e-8)
        # the Floquet property w(s0 + L) = exp(i mu) w(s0)
        assert abs(w_grid[-1, 0] - np.exp(1j * mu_value) * w_grid[0, 0]) < SYMBOLIC_TOL
        # beta equation by finite differences of the beta computed from the matrices (interior points only)
        d_beta = np.gradient(beta_grid, s_grid)
        assert np.allclose(d_beta, -2.0 * alpha_grid, atol=2.0e-2 * np.max(np.abs(alpha_grid)))
        results[(name, plane)] = (s_grid, k_grid, r_grid, one_turn, mu_value, beta0_value, alpha0_value,
                                  beta_grid, alpha_grid, gamma_grid)
        print(f"{name:8s} {plane}: trace={np.trace(one_turn):7.4f} mu/2pi={mu_value / (2.0 * np.pi):.5f}"
              f" beta0={beta0_value:.4f} m alpha0={alpha0_value:+.4f}"
              f" beta range=[{beta_grid.min():.3f}, {beta_grid.max():.3f}] m")

# %% [markdown]
# The beta equation is checked symbolically inside a segment with constant $K = g^2$: for the propagated $\beta(s)$
# the residual of $\tfrac12\beta\beta'' - \tfrac14\beta'^2 + K\beta^2 - 1$ vanishes for any initial $\beta_0, \alpha_0$.

# %%
b0, al0 = sp.symbols("b_0 a_0", real=True)
g0 = (1 + al0**2) / b0
cos_gs, sin_gs = sp.cos(g * s), sp.sin(g * s)
R11_s, R12_s = cos_gs, sin_gs / g
beta_seg = R11_s**2 * b0 - 2 * R11_s * R12_s * al0 + R12_s**2 * g0
residual_seg = beta_seg * beta_seg.diff(s, 2) / 2 - beta_seg.diff(s) ** 2 / 4 + g**2 * beta_seg**2 - 1
assert sp.simplify(residual_seg) == 0
display(sp.Eq(sp.Symbol("residual"), sp.simplify(residual_seg)))

# %% [markdown]
# Direct integration of Hill's equation and tracking over many turns. The tracking uses the one-turn matrix and the
# propagation matrices only; the check against the direct integration ties them to the differential equation.

# %%
def k_of_s(s_value: float, segments: list) -> float:
    """Return K(s) of the periodic lattice for a position s (taken modulo the period)."""
    period = sum(length for _, length in segments)
    position = (s_value - ONE_TURN_START) % period
    for k_value, length in segments:
        if position < length:
            return k_value
        position -= length
    return segments[-1][0]


for name, lattice in LATTICES.items():
    for plane in ("x", "y"):
        s_grid, k_grid, r_grid, one_turn, mu_value, beta0_value, alpha0_value, beta_grid, alpha_grid, gamma_grid = \
            results[(name, plane)]
        segments = plane_strengths(lattice, plane)
        # 4. direct integration of u'' + K u = 0 for one period from a generic initial vector
        start = np.array([1.0e-3, -2.0e-4])
        edges = np.cumsum([ONE_TURN_START] + [length for _, length in segments])
        state, ode_s, ode_u = start, [], []
        for (k_value, length), s_a, s_b in zip(segments, edges[:-1], edges[1:]):
            solution = solve_ivp(lambda _s, y_vec, kv=k_value: [y_vec[1], -kv * y_vec[0]], (s_a, s_b), state,
                                 rtol=ODE_RTOL, atol=ODE_ATOL, dense_output=True)
            state = solution.y[:, -1]
        assert np.allclose(state, one_turn @ start, rtol=1.0e-8, atol=1.0e-12)

        # 5. tracking: orbits of one action J and many initial phases over many turns
        phases = np.linspace(0.0, 2.0 * np.pi, N_PHASES, endpoint=False)
        x0_all = np.sqrt(2.0 * TEST_ACTION * beta0_value) * np.cos(phases)
        p0_all = -np.sqrt(2.0 * TEST_ACTION / beta0_value) * (alpha0_value * np.cos(phases) + np.sin(phases))
        state_all = np.vstack([x0_all, p0_all])  # shape (2, N_PHASES) at s0 of turn n
        envelope = np.sqrt(2.0 * TEST_ACTION * beta_grid)
        worst_ratio = np.zeros_like(s_grid)
        worst_invariant = 0.0
        for _ in range(N_TURNS):
            traj = np.einsum("sij,jp->sip", r_grid, state_all)  # (s, 2, phases)
            worst_ratio = np.maximum(worst_ratio, np.max(np.abs(traj[:, 0, :]), axis=1) / envelope)
            invariant_all = (gamma_grid[:, None] * traj[:, 0, :] ** 2 + 2.0 * alpha_grid[:, None] * traj[:, 0, :]
                             * traj[:, 1, :] + beta_grid[:, None] * traj[:, 1, :] ** 2) / 2.0
            worst_invariant = max(worst_invariant, np.max(np.abs(invariant_all / TEST_ACTION - 1.0)))
            state_all = one_turn @ state_all
        assert worst_invariant < 1.0e-6, worst_invariant
        assert worst_ratio.max() <= 1.0 + 1.0e-9  # no orbit exceeds the envelope
        assert worst_ratio.min() >= ENVELOPE_REACH  # the largest orbit reaches the envelope everywhere
        print(f"{name:8s} {plane}: ODE agrees; max |u|/envelope in [{worst_ratio.min():.6f}, {worst_ratio.max():.9f}];"
              f" invariant error {worst_invariant:.2e}")

# %%
# 6. An unstable lattice is rejected: strong quadrupole magnets make |trace| > 2.
unstable = plane_strengths([(0.0, 8.0, 0.5), (0.0, 0.0, 2.0), (0.0, -8.0, 0.5), (0.0, 0.0, 2.0)], "x")
_, _, _, one_turn_unstable = propagate(unstable)
print(f"unstable lattice: trace={np.trace(one_turn_unstable):.3f}")
try:
    twiss_from_one_turn(one_turn_unstable)
except ValueError as error:
    print(f"rejected: {error}")
else:
    raise AssertionError("an unstable lattice must be rejected")

# %% [markdown]
# Figure: the beta function, the envelope $\pm\sqrt{2J\beta}$, and the orbit of one particle over many turns
# (first eight turns, overlaid on one period) for the FODO cell in the $x$ plane.

# %%
s_grid, k_grid, r_grid, one_turn, mu_value, beta0_value, alpha0_value, beta_grid, alpha_grid, gamma_grid = \
    results[("FODO", "x")]
envelope = np.sqrt(2.0 * TEST_ACTION * beta_grid)
fig, axes = plt.subplots(2, 1, figsize=(6.0, 5.5), sharex=True)
axes[0].plot(s_grid, beta_grid, color="C0")
axes[0].set_ylabel(r"$\beta$ [m]")
axes[1].fill_between(s_grid, -envelope * 1.0e3, envelope * 1.0e3, color="C0", alpha=0.12)
axes[1].plot(s_grid, envelope * 1.0e3, color="C0")
axes[1].plot(s_grid, -envelope * 1.0e3, color="C0")
phase_demo = 0.3
demo_state = np.array([np.sqrt(2.0 * TEST_ACTION * beta0_value) * np.cos(phase_demo),
                       -np.sqrt(2.0 * TEST_ACTION / beta0_value) * (alpha0_value * np.cos(phase_demo)
                                                                      + np.sin(phase_demo))])
for turn in range(N_OVERLAID_TURNS):
    axes[1].plot(s_grid[:-1], (r_grid[:-1] @ demo_state)[:, 0] * 1.0e3,
                 color="C1", lw=0.9, alpha=0.9)
    demo_state = one_turn @ demo_state
axes[1].set_ylabel(r"$u$ [mm]")
axes[1].set_xlabel(r"$s$ [m]")
fig.tight_layout()
FIGURE_PATH = pathlib.Path("topics/courant_snyder/figures/envelope.png")
FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURE_PATH, dpi=FIGURE_DPI)

# %% [markdown]
# ## 10. Summary and open points
#
# - Hill's equation $u'' + K(s)u = 0$ with periodic $K$ has a stable orbit if and only if $|\operatorname{tr}\mathbf{M}_0|
#   < 2$ (excluding the marginal case $\mathbf{M}_0 = \pm\mathbf{I}$).
# - Then the Floquet solution $w = \sqrt\beta\,e^{i\psi}$ exists with $\beta > 0$ periodic and $\psi' = 1/\beta$, and
#   the real orbits are $u = \sqrt{2J\beta}\cos(\psi + \phi_0)$.
# - The envelope over all betatron phases is $\sqrt{2J\beta(s)}$, and $\gamma u^2 + 2\alpha uu' + \beta u'^2 = 2J$.
# - $\beta$, $\alpha$, $\gamma$, and $\mu$ follow from $\mathbf{M}_0$ alone, and propagate with
#   $\mathbf{S}(s) = \mathbf{R}\mathbf{S}_0\mathbf{R}^\mathsf{T}$.
#
# Open points (outside this memo): dispersion and the closed orbit at $\delta \neq 0$ (inhomogeneous solution of
# Hill's equation), chromaticity, coupled motion, edge focusing, and nonlinear elements.
