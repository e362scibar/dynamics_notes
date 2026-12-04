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
# - File: `topics/exact_second_order_eom/exact_second_order_eom.py`
# - Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
# - SPDX-License-Identifier: GPL-3.0-or-later
# - Licensed under GPL-3.0-or-later; see LICENSE. Provided WITHOUT ANY WARRANTY.

# %% [markdown]
# # Exact solution of the equations of motion for the Hamiltonian truncated at third order ($H_2 + H_3$)
#
# Memo 2026-010
#
# [2026-006] expanded the Hamiltonian to $H_4$ and showed that the flow of any truncated Hamiltonian is symplectic.
# Truncating the *map* is what breaks symplecticity ([2026-007], [2026-008]). This memo integrates the equations of
# motion (EOM) of $H_2 + H_3$ without any further truncation, so that the transfer map is exactly symplectic. The
# EOM of $H_2 + H_3$ are those of [2026-003] through second order in the phase-space variables.
#
# Result: the drift space and the quadrupole magnet are solved by elementary functions, and the sector dipole magnet is
# solved by Jacobi elliptic functions.
#
# Scope: the assumptions and conventions of [2026-004], $\mathbf{u} = (x, p_x, y, p_y, z, \delta)^\mathsf{T}$, static
# fields, $\grave{k} = 0$, no sextupole or octupole, hard-edge model. A bend has $h \ne 0$ and $k = 0$; a quadrupole has $h = 0$ and $k \ne 0$.
# The combined-function magnet ($h \ne 0$ and $k \ne 0$) is not solved.

# %%
import numpy as np
import sympy as sp
from IPython.display import display
from scipy.integrate import quad, solve_ivp
from scipy.special import ellipe, ellipeinc, ellipj, ellipk, ellipkinc

h, k, gamma0 = sp.symbols("h k gamma_0", positive=True)
x_, px, y_, py, z_s, d, E = sp.symbols("x p_x y p_y z delta E", real=True)

# Numerical constants of the checks.
GAMMA0_NUM = 2.3
H_NUM = 0.2
K_NUM = 2.3
LENGTH_NUM = 1.5
ENTRANCE_DIRECTION = np.array([1.0, -0.7, 0.5, 0.3, 0.2, 0.8])
AMPLITUDES = (1.0e-3, 1.0e-2, 5.0e-2)
ODE_RTOL = 1.0e-13
ODE_ATOL = 1.0e-17
CLOSED_FORM_TOLERANCE = 1.0e-13
N_RANDOM_POINTS = 20
RNG_SEED = 20261203
RANDOM_SCALE = 5.0e-2
SYMPLECTIC_TOLERANCE = 1.0e-8
FD_STEP = 1.0e-3  # step of the five-point finite difference of the Jacobian
FD_WEIGHTS = (1.0 / 12.0, -2.0 / 3.0, 2.0 / 3.0, -1.0 / 12.0)  # weights at -2, -1, +1, +2 steps

# %% [markdown]
# ## 1. Reduction of the equations of motion
#
# With $p_\perp^2 = p_x^2 + p_y^2$, the Hamiltonian up to third order is
#
# $$
# H_2 + H_3 = \frac{1}{2}(1 + hx - \delta)\,p_\perp^2 + V(x), \qquad
# V(x) = \frac{h^2x^2}{2} - hx\delta + \frac{\delta^2}{2\gamma_0^2}(1 + hx - \delta) + \frac{k}{2}(x^2 - y^2),
# $$
#
# where the $k$ term is kept for $h = 0$ only. The variable $z$ does not appear, so
# $\delta$ is conserved. Hence $a \equiv 1 + hx - \delta$ is the only $x$-dependent factor in front of $p_\perp^2$, and
#
# $$
# x' = a\,p_x, \qquad y' = a\,p_y, \qquad z' = -\frac{p_\perp^2}{2} + W(x), \qquad
# W = -hx + \frac{\delta}{\gamma_0^2} + \frac{hx\delta}{\gamma_0^2} - \frac{3\delta^2}{2\gamma_0^2}.
# $$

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

# %% [markdown]
# ## 2. Drift space
#
# With $h = k = 0$, $p_x$, $p_y$ and $\delta$ are constant and
#
# $$
# x = x_0 + L(1 - \delta)p_{x0}, \quad y = y_0 + L(1 - \delta)p_{y0}, \quad
# z = z_0 + L\Big(\frac{\delta}{\gamma_0^2} - \frac{3\delta^2}{2\gamma_0^2} - \frac{p_\perp^2}{2}\Big).
# $$

# %%
def exact_drift(u: np.ndarray, length: float, gamma: float) -> np.ndarray:
    """Exact flow of H_2 + H_3 through a drift space."""
    x0, p0, y0, q0, z0, dl = u
    z_new = z0 + length * (dl / gamma**2 - 1.5 * dl**2 / gamma**2 - 0.5 * (p0**2 + q0**2))
    return np.array([x0 + length * (1 - dl) * p0, p0, y0 + length * (1 - dl) * q0, q0, z_new, dl])

# %% [markdown]
# ## 3. Quadrupole magnet
#
# With $h = 0$ the third-order term has no $x$ or $y$ dependence, and each plane obeys
# $q' = \mu p$, $p' = -\kappa q$ with $\mu = 1 - \delta$, where $\kappa = k$ for $x$ and $\kappa = -k$ for $y$.
# The frequency is $\omega = \sqrt{|\kappa|\mu}$ and, for $\kappa > 0$ (focusing),
#
# $$
# q = q_0\cos\omega t + \frac{\mu p_0}{\omega}\sin\omega t, \qquad
# p = p_0\cos\omega t - \frac{\omega q_0}{\mu}\sin\omega t,
# $$
#
# and for $\kappa < 0$ (defocusing) the circular functions become hyperbolic ones with
# $p = p_0\cosh\omega t + (\omega q_0/\mu)\sinh\omega t$. The variable $z$ follows from
# $z' = -p_\perp^2/2 + \delta/\gamma_0^2 - 3\delta^2/(2\gamma_0^2)$ and the closed form of $\int_0^L p^2\,dt$.

# %%
t_s, om, mu_s, q0s, p0s, Ls = sp.symbols("t omega mu q_0 p_0 L", positive=True)
p_trig = p0s * sp.cos(om * t_s) - om / mu_s * q0s * sp.sin(om * t_s)
p_hyp = p0s * sp.cosh(om * t_s) + om / mu_s * q0s * sp.sinh(om * t_s)
I_TRIG = sp.simplify(sp.integrate(sp.expand(p_trig**2), (t_s, 0, Ls)))
I_HYP = sp.simplify(sp.integrate(sp.expand(p_hyp**2), (t_s, 0, Ls)))
display(sp.Eq(sp.Symbol(r"\int p^2 dt\ (\mathrm{trig})"), I_TRIG))
display(sp.Eq(sp.Symbol(r"\int p^2 dt\ (\mathrm{hyp})"), I_HYP))
I_TRIG_F = sp.lambdify([q0s, p0s, om, mu_s, Ls], I_TRIG, "numpy")
I_HYP_F = sp.lambdify([q0s, p0s, om, mu_s, Ls], I_HYP, "numpy")


def plane_flow(q0: float, p0: float, mu: float, kappa: float, length: float) -> tuple:
    """Exact flow of one transverse plane of a quadrupole: returns (q, p, integral of p^2 dt)."""
    omega = np.sqrt(abs(kappa) * mu)
    if kappa > 0.0:
        c, s_ = np.cos(omega * length), np.sin(omega * length)
        return q0 * c + mu * p0 * s_ / omega, p0 * c - omega * q0 * s_ / mu, I_TRIG_F(q0, p0, omega, mu, length)
    c, s_ = np.cosh(omega * length), np.sinh(omega * length)
    return q0 * c + mu * p0 * s_ / omega, p0 * c + omega * q0 * s_ / mu, I_HYP_F(q0, p0, omega, mu, length)


def exact_quad(u: np.ndarray, length: float, kval: float, gamma: float) -> np.ndarray:
    """Exact flow of H_2 + H_3 through a quadrupole (h = 0)."""
    x0, p0, y0, q0, z0, dl = u
    mu = 1.0 - dl
    xl, pl, ix = plane_flow(x0, p0, mu, kval, length)
    yl, ql, iy = plane_flow(y0, q0, mu, -kval, length)
    z_new = z0 + length * (dl / gamma**2 - 1.5 * dl**2 / gamma**2) - 0.5 * (ix + iy)
    return np.array([xl, pl, yl, ql, z_new, dl])

# %% [markdown]
# ## 4. Sector dipole magnet
#
# With $k = 0$, $y$ is cyclic and $p_y$ is a second constant of motion. The energy $E = H(\mathbf{u}_0)$ is
# conserved, so $p_x$ is eliminated:
#
# $$
# \tfrac{1}{2}a\,p_x^2 = E - V(x) - \tfrac{1}{2}a\,p_y^2 \;\Rightarrow\;
# (x')^2 = a^2 p_x^2 = a\,Q(x), \quad Q(x) = 2(E - V(x)) - a\,p_y^2 .
# $$
#
# $Q$ is quadratic in $x$ and $a = h(x - r_1)$ is linear, with $r_1 = (\delta - 1)/h$. So $(x')^2 = P(x)$ is a cubic
# $P = h^3 (x - r_1)(x - r_2)(r_3 - x)$, where $r_2 < r_3$ are the roots of $Q$ (the turning points of the betatron
# oscillation), and $r_1 < r_2$ for $a > 0$. This is the Weierstrass / Jacobi problem. With the modulus
# $m = (r_3 - r_2)/(r_3 - r_1)$ and $\kappa = \tfrac{1}{2}\sqrt{h^3(r_3 - r_1)}$,
#
# $$
# x(t) = r_3 - (r_3 - r_2)\,\mathrm{sn}^2(\kappa t + u_0 \,|\, m), \qquad
# x' = -2(r_3 - r_2)\,\kappa\,\mathrm{sn}\,\mathrm{cn}\,\mathrm{dn}, \qquad p_x = x'/a(x),
# $$
#
# with $u_0 = F(\arcsin\sqrt{(r_3 - x_0)/(r_3 - r_2)}\,|\,m)$, taken with a negative sign when $a_0 p_{x0} > 0$
# (i.e. $x_0' > 0$). The other variables follow by quadrature:
#
# $$
# \int_0^L x\,dt = r_3 L - \frac{r_3 - r_2}{\kappa}\big[S(u_1) - S(u_0)\big], \quad S(u) = \frac{u - \mathcal{E}(u|m)}{m},
# $$
#
# with $u_1 = \kappa L + u_0$, $\mathcal{E}$ the Jacobi epsilon function, and
#
# $$
# y = y_0 + p_y\Big[(1 - \delta)L + h\int_0^L x\,dt\Big], \qquad
# z = z_0 + (w_1 - A_1)\int_0^L x\,dt + (w_0 - A_0)L - R_0\int_0^L\frac{dt}{a},
# $$
#
# where $W = w_1 x + w_0$ and $E - V = a(A_1 x + A_0) + R_0$ (polynomial division), and
#
# $$
# \int_0^L\frac{dt}{a} = \frac{D(u_1) - D(u_0)}{h(r_3 - r_1)\kappa}, \qquad
# D(u) = \frac{\mathcal{E}(u|m) - m\,\mathrm{sn}\,\mathrm{cn}/\mathrm{dn}}{1 - m}.
# $$
#
# The derivation of $z$ uses the energy relation $a\,p_\perp^2/2 = E - V$, so that $z' = -(E - V)/a + W$.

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
# ### Weierstrass form
#
# Writing the cubic as $P(x) = a_3x^3 + a_2x^2 + a_1x + a_0$ and $c = a_2/3$, the substitution
# $x = (4\wp(t + t_0) - c)/a_3$ turns $(x')^2 = P(x)$ into $(\wp')^2 = 4\wp^3 - g_2\wp - g_3$ with
# $g_2 = (3c^2 - a_1a_3)/4$ and $g_3 = -(2c^3 - a_1a_3c + a_0a_3^2)/16$. The Jacobi form above is the real-period
# case of this solution.

# %%
a3, a2, a1, a0, wp = sp.symbols("a_3 a_2 a_1 a_0 wp")
c_s = a2 / 3
xw = (4 * wp - c_s) / a3
P_cubic = a3 * xw**3 + a2 * xw**2 + a1 * xw + a0
g2 = (3 * c_s**2 - a1 * a3) / 4
g3 = -(2 * c_s**3 - a1 * a3 * c_s + a0 * a3**2) / 16
display(sp.Eq(sp.Symbol("g_2"), sp.expand(g2)))
display(sp.Eq(sp.Symbol("g_3"), sp.expand(g3)))
assert sp.simplify(P_cubic - 16 * (4 * wp**3 - g2 * wp - g3) / a3**2) == 0

# %% [markdown]
# ## 5. Checks against direct integration of the EOM of $H_2 + H_3$
#
# The EOM are obtained from the Hamiltonian by sympy and integrated with DOP853 at tight tolerances. The
# closed forms must agree to rounding error, for entrance vectors with both signs of $p_x$, of $\delta$, and for
# a focusing and defocusing quadrupole ($k > 0$ and $k < 0$).

# %%
H_QUAD = sp.expand(H2 + H3.subs(h, 0) + k * (x_**2 - y_**2) / 2).subs(h, 0)


def make_rhs(hamiltonian: sp.Expr, params: list):
    """Lambdify Hamilton's equations for the pairs (x, p_x), (y, p_y), (z, delta)."""
    rhs = [sp.diff(hamiltonian, px), -sp.diff(hamiltonian, x_), sp.diff(hamiltonian, py),
           -sp.diff(hamiltonian, y_), sp.diff(hamiltonian, d), -sp.diff(hamiltonian, z_s)]
    return sp.lambdify([x_, px, y_, py, z_s, d, *params], rhs, "numpy")


RHS_BEND = make_rhs(H_BEND, [h, gamma0])
RHS_QUAD = make_rhs(H_QUAD, [k, gamma0])
RHS_DRIFT = make_rhs(H_BEND.subs(h, 0), [gamma0])


def integrate_ode(rhs, u: np.ndarray, length: float, *params: float) -> np.ndarray:
    """Integrate the EOM numerically from 0 to length."""
    sol = solve_ivp(lambda t, w: rhs(*w, *params), (0.0, length), u, rtol=ODE_RTOL, atol=ODE_ATOL, method="DOP853")
    return sol.y[:, -1]


element_cases = {
    "drift": (exact_drift, RHS_DRIFT, ()),
    "bend": (exact_bend, RHS_BEND, (H_NUM,)),
    "quad k>0": (exact_quad, RHS_QUAD, (K_NUM,)),
    "quad k<0": (exact_quad, RHS_QUAD, (-K_NUM,)),
}


def closed_form(name: str, u: np.ndarray) -> np.ndarray:
    """Evaluate the closed form of the named element."""
    func, _, params = element_cases[name]
    return func(u, LENGTH_NUM, *params, GAMMA0_NUM)


def ode_form(name: str, u: np.ndarray) -> np.ndarray:
    """Integrate the EOM of the named element."""
    _, rhs, params = element_cases[name]
    return integrate_ode(rhs, u, LENGTH_NUM, *params, GAMMA0_NUM)


for name in element_cases:
    errors = [np.max(np.abs(closed_form(name, a * ENTRANCE_DIRECTION) - ode_form(name, a * ENTRANCE_DIRECTION)))
              for a in AMPLITUDES]
    print(f"{name:9s} max error at amplitudes {AMPLITUDES}: " + ", ".join(f"{e:.1e}" for e in errors))
    assert max(errors) < CLOSED_FORM_TOLERANCE

rng = np.random.default_rng(RNG_SEED)
worst = {name: 0.0 for name in element_cases}
for _ in range(N_RANDOM_POINTS):
    u_rand = RANDOM_SCALE * rng.uniform(-1.0, 1.0, size=6)
    for name in element_cases:
        worst[name] = max(worst[name], np.max(np.abs(closed_form(name, u_rand) - ode_form(name, u_rand))))
print("random entrance vectors, worst error:", {n: f"{v:.1e}" for n, v in worst.items()})
assert max(worst.values()) < CLOSED_FORM_TOLERANCE

# %% [markdown]
# ## 6. Symplecticity of the exact map
#
# The Jacobian $\mathbf{M} = \partial\mathbf{u}(L)/\partial\mathbf{u}_0$ is computed by a five-point finite
# difference of the closed forms and the defect $\|\mathbf{M}^\mathsf{T}\mathbf{J}\mathbf{M} - \mathbf{J}\|_{\max}$ is
# evaluated, with $\mathbf{J}$ the standard symplectic matrix of the pairs $(x, p_x)$, $(y, p_y)$, $(z, \delta)$.
# The finite-difference error ($\sim 10^{-12}$ for the step used) is the noise floor; a map truncated at third order
# ([2026-007]) has a defect of order $a^3$ and would be far above it.

# %%
J_MAT = np.zeros((6, 6))
for i in range(3):
    J_MAT[2 * i, 2 * i + 1] = 1.0
    J_MAT[2 * i + 1, 2 * i] = -1.0


def jacobian(name: str, u: np.ndarray) -> np.ndarray:
    """Five-point finite-difference Jacobian of the closed form."""
    jac = np.zeros((6, 6))
    for j in range(6):
        for weight, shift in zip(FD_WEIGHTS, (-2.0, -1.0, 1.0, 2.0)):
            u_shift = u.copy()
            u_shift[j] += shift * FD_STEP
            jac[:, j] += weight * closed_form(name, u_shift)
    return jac / FD_STEP


for name in element_cases:
    u_test = AMPLITUDES[-1] * ENTRANCE_DIRECTION
    jac = jacobian(name, u_test)
    defect = np.max(np.abs(jac.T @ J_MAT @ jac - J_MAT))
    print(f"{name:9s} symplectic defect at amplitude {AMPLITUDES[-1]}: {defect:.1e}")
    assert defect < SYMPLECTIC_TOLERANCE

# %% [markdown]
# ## 7. Summary and open points
#
# 1. The Hamiltonian $H_2 + H_3$ has the constants of motion $\delta$ (since $z$ is cyclic), and for the bend $p_y$
#    (since $y$ is cyclic) and the energy $E$.
# 2. Drift space: elementary closed form. Quadrupole: elementary closed form with $\omega = \sqrt{k(1 - \delta)}$ for
#    the focusing plane and the hyperbolic counterpart for the defocusing plane; $z$ from the closed form of
#    $\int p^2 dt$.
# 3. Sector dipole magnet: $(x')^2$ is a cubic in $x$, and $x(t)$ is a Jacobi $\mathrm{sn}^2$ (equivalently a
#    Weierstrass $\wp$ function). $y$ and $z$ follow from the incomplete elliptic integrals of the second kind.
# 4. The closed forms agree with direct integration of the EOM to rounding error ($\sim 10^{-16}$), and the maps are
#    symplectic to the accuracy of the finite-difference Jacobian.
#
# Open points (not covered here): the combined-function magnet ($h \ne 0$ and $k \ne 0$); the validity conditions
# $1 - \delta > 0$ and real turning points $r_2 < r_3$; the fourth-order Hamiltonian $H_4$, which has no closed form.

# %% [markdown]
# ## License
#
# The narrative text in this notebook is licensed under
# [CC BY 4.0](../../LICENSES/CC-BY-4.0.txt). Code is licensed under GPL-3.0-or-later.
# See [LICENSING.md](../../LICENSING.md).
