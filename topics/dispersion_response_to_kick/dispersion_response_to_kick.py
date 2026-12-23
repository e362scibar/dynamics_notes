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
# - File: `topics/dispersion_response_to_kick/dispersion_response_to_kick.py`
# - Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
# - SPDX-License-Identifier: GPL-3.0-or-later
# - Licensed under GPL-3.0-or-later; see LICENSE. Provided WITHOUT ANY WARRANTY.

# %% [markdown]
# # Green function of the dispersion response to a single steering kick: kick, quadrupole, and sextupole contributions
#
# Memo 2026-018
#
# A thin steering kick $\theta$ at $s_0$ makes a closed-orbit distortion (COD) $x_c(s) = G(s;s_0)\,\theta$ [2026-015].
# It also changes the dispersion around the whole ring, $\Delta D(s) = G^{DC}(s;s_0)\,\theta$. Three effects contribute:
# (1) the kick itself depends on the momentum, $\Delta x' = \theta/(1+\delta)$; (2) the COD passes the focusing elements
# (quadrupole and bending magnets) off center, where the focusing depends on $\delta$; (3) the COD passes the sextupole
# magnets off center, which gives them a normal quadrupole component (horizontal COD) and a skew quadrupole component
# (vertical COD) that act on the dispersion. This memo derives $G^{DC}$ in two independent ways:
# (A) adding up the three effects, with the Green functions of [2026-015] and [2026-017]; (B) differentiating the COD
# Green function $G$ with respect to $\delta$, with the chromatic functions of [2026-016]. Both are checked against a
# direct closed-orbit calculation with sextupole magnets.
#
# Scope:
# - Static magnetic field (no RF), $\delta$ fixed. Ideal ring without coupling, $D_y = 0$. First order in $\theta$ and in the
#   sextupole strength seen by the COD. Horizontal kick $\to \Delta D_x$ and vertical kick $\to \Delta D_y$.
# - Dispersion equations at fixed $\delta$ of [2026-012]: $x'' + (h^2 + k)\,x/P = h(P-1)/P$ and $y'' - k\,y/P = 0$, $P = 1 + \delta$.
# - Not treated: $R_{56}$, the momentum compaction, the circumference change; second order in $\theta$; vertical dispersion of
#   the ideal ring; finite-length sextupole magnets with a varying orbit inside.

# %%
import numpy as np
import sympy as sp
from dataclasses import dataclass
from IPython.display import display

RNG = np.random.default_rng(7)

# %% [markdown]
# ## 1. The momentum dependence of the equations and the order $\delta\theta$
#
# Write the horizontal equation with a thin kick $\theta\,\delta(s - s_0)$ and a sextupole density $m(s)$ (strength $m\,l$ for a
# thin element), in terms of the slope $x' = p_x/P$,
# $$
# x'' = -\frac{K_x(s)}{P}\,x - \frac{m(s)}{2P}\,x^2 + \frac{h\,(P-1)}{P} + \frac{\theta}{P}\,\delta(s - s_0), \qquad K_x = h^2 + k .
# $$
# We expand $x = D\,\delta + \theta\,x_1 + \delta\theta\,x_{11}$ and pick the coefficient of $\delta\theta$ with sympy.

# %%
d, th = sp.symbols("delta theta")
Kx, m_s, h_s, src = sp.symbols("K_x m h source")  # src stands for delta(s - s0)
D_f, x1_f, x11_f = (sp.Function(n)(sp.Symbol("s")) for n in ("D", "x_1", "x_11"))
s_sym = sp.Symbol("s")
P = 1 + d
x_exp = D_f * d + th * x1_f + d * th * x11_f
rhs = -Kx / P * x_exp - m_s / (2 * P) * x_exp**2 + h_s * (P - 1) / P + th / P * src
residual = sp.diff(x_exp, s_sym, 2) - rhs
coeff = sp.series(sp.series(residual, d, 0, 2).removeO(), th, 0, 2).removeO()
c_dth = sp.expand(coeff).coeff(d, 1).coeff(th, 1)
display(sp.Eq(sp.Symbol(r"[\delta\theta]"), sp.simplify(c_dth), evaluate=False))
expected = x11_f.diff(s_sym, 2) + Kx * x11_f - (Kx * x1_f - m_s * D_f * x1_f - src)
assert sp.simplify(c_dth - expected) == 0
print("x11'' + Kx x11 = (Kx - m D) x1 - delta(s - s0)")

# %% [markdown]
# The orders $\theta$ and $\delta$ give $x_1'' + K_x x_1 = \delta(s - s_0)$ (so $x_1 = G$) and $D'' + K_x D = h$. The order
# $\delta\theta$ is
# $$
# x_{11}'' + K_x\,x_{11} = \kappa_x(s)\,x_1 - \delta(s - s_0), \qquad \kappa_x = K_x - m\,D_x ,
# $$
# so $x_{11} = \Delta D/\theta$ is the closed orbit for the distributed kick $\kappa_x x_1$ and the point kick $-1$:
# $$
# G^{DC}(s;s_0) = -G(s;s_0) + \oint G(s;s')\,\kappa(s')\,G(s';s_0)\,\mathrm{d}s'.
# $$
# The vertical plane obeys $y'' + K_y y/P - m\,x\,y/P = \theta_y\delta(s-s_0)/P$ with $K_y = -k$, so the same steps give
# $\kappa_y = K_y + m\,D_x$ with the sign of the sextupole term reversed.

# %%
Ky, y1_f, y11_f = sp.symbols("K_y"), sp.Function("y_1")(s_sym), sp.Function("y_11")(s_sym)
y_exp = th * y1_f + d * th * y11_f
x_dis = D_f * d  # horizontal orbit seen by the sextupole: the dispersive part (the vertical COD is O(theta))
rhs_y = -Ky / P * y_exp + m_s / P * x_dis * y_exp + th / P * src
res_y = sp.diff(y_exp, s_sym, 2) - rhs_y
coeff_y = sp.series(sp.series(res_y, d, 0, 2).removeO(), th, 0, 2).removeO()
c_y = sp.expand(coeff_y).coeff(d, 1).coeff(th, 1)
expected_y = y11_f.diff(s_sym, 2) + Ky * y11_f - ((Ky + m_s * D_f) * y1_f - src)
assert sp.simplify(c_y - expected_y) == 0
print("y11'' + Ky y11 = (Ky + m D) y1 - delta(s - s0)")

# %% [markdown]
# ## 2. The product of two Green functions and the prefix integrals
#
# With $G(s;s') = \sqrt{\beta(s)\beta(s')}\cos(|\psi(s) - \psi(s')| - \pi\nu)/(2\sin\pi\nu)$ and $\mu = 2\pi\nu$, the product
# $G(s;s')\,G(s';s_0)$ is $\beta(s')\sqrt{\beta(s)\beta_0}\cos a\cos b/(4\sin^2\pi\nu)$. For $\psi_0 < \psi$ it has three forms
# according to where $\psi' = \psi(s')$ is. We check the product-to-sum reductions.

# %%
ps_, ps0, ps1, mu_ = sp.symbols("psi psi_0 psi_p mu", real=True)
def cc(a, b):
    return sp.cos(a) * sp.cos(b)
low = cc(ps_ - ps1 - mu_ / 2, ps0 - ps1 - mu_ / 2) - sp.Rational(1, 2) * (sp.cos(ps_ - ps0) + sp.cos(ps_ + ps0 - 2 * ps1 - mu_))
mid = cc(ps_ - ps1 - mu_ / 2, ps1 - ps0 - mu_ / 2) - sp.Rational(1, 2) * (sp.cos(ps_ - ps0 - mu_) + sp.cos(ps_ + ps0 - 2 * ps1))
high = cc(ps1 - ps_ - mu_ / 2, ps1 - ps0 - mu_ / 2) - sp.Rational(1, 2) * (sp.cos(ps_ - ps0) + sp.cos(2 * ps1 - ps_ - ps0 - mu_))
for name, expr in (("psi' < psi0", low), ("psi0 < psi' < psi", mid), ("psi' > psi", high)):
    assert sp.simplify(sp.expand_trig(expr)) == 0, name
print("three reductions of cos(a)cos(b) verified")

# %% [markdown]
# Define, for an interval $[a, b]$ of the ring and the effective strength $\kappa$, the three weights
# $W^{(0)} = \int\kappa\beta\,\mathrm{d}s$, $W^{(c)} = \int\kappa\beta\cos2\psi\,\mathrm{d}s$,
# $W^{(s)} = \int\kappa\beta\sin2\psi\,\mathrm{d}s$ and $R(\varphi;a,b) = \cos\varphi\,W^{(c)} + \sin\varphi\,W^{(s)} = \int\kappa\beta\cos(2\psi' - \varphi)\,\mathrm{d}s'$.
# For $s_0 < s$ and $\Delta = \psi(s) - \psi(s_0)$ (otherwise exchange $s$ and $s_0$, the Green function is symmetric)
# $$
# \oint G\kappa G\,\mathrm{d}s' = \frac{\sqrt{\beta\beta_0}}{8\sin^2\pi\nu}\Bigl\{\cos\Delta\,[W^{(0)}_{0,s_0} + W^{(0)}_{s,L}] + \cos(\Delta - \mu)\,W^{(0)}_{s_0,s}
# + R(\psi + \psi_0 - \mu; 0, s_0) + R(\psi + \psi_0; s_0, s) + R(\psi + \psi_0 + \mu; s, L)\Bigr\}.
# $$
# The weights of each element are computed once for the ideal ring. They are the parameters of the Green function.

# %% [markdown]
# ## 3. Method B: differentiate the COD Green function
#
# The closed orbit at momentum $\delta$ is $x_c = G_\delta(s;s_0)\,\theta/P$, so $\Delta D/\theta = \partial_\delta G - G$. With
# $\partial_\delta K = -\kappa$ the chromatic functions are
# $$
# \xi = \partial_\delta\nu = -\frac{W^{(0)}_{0,L}}{4\pi}, \qquad
# b(\psi) = \frac{\partial_\delta\beta}{\beta} = \frac{1}{2\sin\mu}\oint\kappa\beta'\cos(2|\psi - \psi'| - \mu)\,\mathrm{d}s',
# $$
# $$
# \Phi(\psi_{lo},\psi_{hi}) = \partial_\delta(\psi_{hi} - \psi_{lo}) = -\int_{\psi_{lo}}^{\psi_{hi}} b\,\mathrm{d}\psi
# = -\frac{1}{2\sin\mu}\oint\kappa\beta'\,F(\psi')\,\mathrm{d}s' ,
# $$
# with $F = \tfrac12[\sin(2\psi_{hi} - 2\psi' - \mu) - \sin(2\psi_{lo} - 2\psi' - \mu)]$ below $\psi_{lo}$,
# $\tfrac12[\sin(2\psi' - 2\psi_{lo} - \mu) - \sin(2\psi' - 2\psi_{hi} - \mu)]$ above $\psi_{hi}$, and
# $\tfrac12[\sin(2\psi_{hi} - 2\psi' - \mu) + \sin(2\psi' - 2\psi_{lo} - \mu) + 2\sin\mu]$ between. Then
# $$
# \partial_\delta G = \frac{b + b_0}{2}\,G - \frac{\sqrt{\beta\beta_0}}{2\sin\pi\nu}\sin(\Delta - \pi\nu)\,(\Phi - \pi\xi) - \pi\xi\cot(\pi\nu)\,G .
# $$
# Check the three integrals of $F$ with sympy.

# %%
pl, ph, p1 = sp.symbols("psi_lo psi_hi psi_p", real=True)
def piece(lower, upper, integrand):
    return sp.integrate(integrand, (p1, lower, upper))
# below psi_lo: only psi'' > psi' branch; above psi_hi: only psi'' < psi'; between: both
pp = sp.Symbol("psi_pp", real=True)
below = sp.integrate(sp.cos(2 * pp - 2 * p1 - mu_), (pp, pl, ph))
above = sp.integrate(sp.cos(2 * p1 - 2 * pp - mu_), (pp, pl, ph))
between = sp.integrate(sp.cos(2 * pp - 2 * p1 - mu_), (pp, p1, ph)) + sp.integrate(sp.cos(2 * p1 - 2 * pp - mu_), (pp, pl, p1))
F_below = (sp.sin(2 * ph - 2 * p1 - mu_) - sp.sin(2 * pl - 2 * p1 - mu_)) / 2
F_above = (sp.sin(2 * p1 - 2 * pl - mu_) - sp.sin(2 * p1 - 2 * ph - mu_)) / 2
F_between = (sp.sin(2 * ph - 2 * p1 - mu_) + sp.sin(2 * p1 - 2 * pl - mu_) + 2 * sp.sin(mu_)) / 2
for e1, e2 in ((below, F_below), (above, F_above), (between, F_between)):
    assert sp.simplify(sp.expand_trig(e1 - e2)) == 0
print("three forms of F verified")

# %% [markdown]
# ## 4. FODO ring with sector bends and sextupole magnets
#
# The ring is that of [2026-017] (16 cells, two sector bends of $\rho = 20$ m per cell, thin quadrupoles of focal length 4 m),
# with a thin sextupole magnet after each focusing and each defocusing quadrupole. The reference solution is a direct
# calculation: the elements are the exact maps at fixed $\delta$ ($x' = p_x/P$ in drifts, $g^2 = h^2/P$ in the bends, $\Delta p_x = \theta$
# for the kick, $\Delta p_x = -m l\,(x^2 - y^2)/2$ and $\Delta p_y = m l\,xy$ for the sextupole). The closed orbit is found by Newton
# iteration for the full $x$-$y$ nonlinear one-turn map at $\delta = \pm\epsilon$ and $\theta = \pm\theta_0$, and
# $\Delta D = [D(\theta_0) - D(-\theta_0)]/(2\theta_0)$ with $D = [x_c(\epsilon) - x_c(-\epsilon)]/(2\epsilon)$.

# %%
N_CELLS = 16
RHO = 20.0
FOCAL_LENGTH = 4.0
DRIFT_LENGTH = 1.5
BEND_ANGLE = np.pi / N_CELLS
EPS_DELTA = 1.0e-5
NEWTON_TOL = 1.0e-15
JAC_STEP = 1.0e-6
MAX_NEWTON = 20
M_SEXT_F, M_SEXT_D = 0.8, -1.5  # integrated sextupole strengths m l [m^-2]


@dataclass(frozen=True)
class Element:
    """A ring element: kind in {drift, bend, quad, sext}; `value` is the length (drift), the angle (bend), or k l / m l."""

    kind: str
    value: float


def build_ring(n_sub: int, m_sext: tuple = (M_SEXT_F, M_SEXT_D)) -> list:
    """Return the element list: per cell QF, SF, drift, bend, drift, QD, SD, drift, bend, drift (drift and bend sliced)."""
    ds, ba = DRIFT_LENGTH / n_sub, BEND_ANGLE / n_sub
    half = [Element("drift", ds)] * n_sub + [Element("bend", ba)] * n_sub + [Element("drift", ds)] * n_sub
    cell = [Element("quad", 1.0 / FOCAL_LENGTH), Element("sext", m_sext[0])] + half
    cell += [Element("quad", -1.0 / FOCAL_LENGTH), Element("sext", m_sext[1])] + half
    return cell * N_CELLS


def lin_matrix(el: Element) -> np.ndarray:
    """Return the 5x5 affine matrix on (x, x', y, y', 1) at delta = 0 (the sextupole is the identity)."""
    m = np.eye(5)
    if el.kind == "drift":
        m[0, 1] = m[2, 3] = el.value
    elif el.kind == "bend":
        c, s = np.cos(el.value), np.sin(el.value)
        m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, RHO * s, -s / RHO, c
        m[2, 3] = RHO * el.value
        m[0, 4], m[1, 4] = RHO * (1.0 - c), s
    elif el.kind == "quad":
        m[1, 0], m[3, 2] = -el.value, el.value
    return m


def apply_element(el: Element, u: np.ndarray, delta: float) -> np.ndarray:
    """Return the canonical state (x, p_x, y, p_y) after the element at a fixed momentum deviation."""
    x, px, y, py = u
    pp = 1.0 + delta
    if el.kind == "drift":
        return np.array([x + el.value * px / pp, px, y + el.value * py / pp, py])
    if el.kind == "bend":
        h = 1.0 / RHO
        g = h / np.sqrt(pp)
        length = el.value * RHO
        x_eq = delta / h
        c, s = np.cos(g * length), np.sin(g * length)
        q = px / pp
        return np.array([x_eq + (x - x_eq) * c + q * s / g, pp * (-g * (x - x_eq) * s + q * c), y + length * py / pp, py])
    if el.kind == "quad":
        return np.array([x, px - el.value * x, y, py + el.value * y])
    if el.kind == "sext":
        return np.array([x, px - 0.5 * el.value * (x * x - y * y), y, py + el.value * x * y])
    raise ValueError(el.kind)


def track_turn(ring: list, u: np.ndarray, delta: float, kick_at: int, kick: tuple, record: bool = False):
    """Track one turn; the kick (d p_x, d p_y) is applied before element `kick_at`. Optionally return all boundary states."""
    out = [u]
    for i, el in enumerate(ring):
        if i == kick_at:
            u = u + np.array([0.0, kick[0], 0.0, kick[1]])
        u = apply_element(el, u, delta)
        if record:
            out.append(u)
    return (u, np.array(out)) if record else u


def closed_orbit(ring: list, delta: float, kick_at: int, kick: tuple) -> np.ndarray:
    """Return the closed-orbit state at the start of the ring by Newton iteration (numerical Jacobian)."""
    u = np.zeros(4)
    for _ in range(MAX_NEWTON):
        f = track_turn(ring, u, delta, kick_at, kick) - u
        if np.max(np.abs(f)) < NEWTON_TOL:
            break
        jac = np.zeros((4, 4))
        for j in range(4):
            e = np.zeros(4)
            e[j] = JAC_STEP
            jac[:, j] = (track_turn(ring, u + e, delta, kick_at, kick) - track_turn(ring, u - e, delta, kick_at, kick)) / (2.0 * JAC_STEP)
        u = u - np.linalg.solve(jac - np.eye(4), f)
    return u


def dispersion_direct(ring: list, kick_at: int, kick: tuple) -> np.ndarray:
    """Return (x, y) derivatives with respect to delta at every boundary, shape (n+1, 4), from the exact closed orbits."""
    recs = []
    for delta in (+EPS_DELTA, -EPS_DELTA):
        u = closed_orbit(ring, delta, kick_at, kick)
        recs.append(track_turn(ring, u, delta, kick_at, kick, record=True)[1])
    return (recs[0] - recs[1]) / (2.0 * EPS_DELTA)


def response_direct(ring: list, kick_at: int, plane: int, theta0: float) -> np.ndarray:
    """Return Delta D / theta at every boundary for a kick of the given plane (0: x, 1: y) from the direct calculation."""
    kp = (theta0, 0.0) if plane == 0 else (0.0, theta0)
    km = (-kp[0], -kp[1])
    dd = (dispersion_direct(ring, kick_at, kp) - dispersion_direct(ring, kick_at, km)) / (2.0 * theta0)
    return dd[:, 0 if plane == 0 else 2]


def twiss(ring: list, plane: int):
    """Return beta, alpha, psi at every boundary from the uncoupled 2x2 blocks of plane 0 (x) or 1 (y)."""
    sl = slice(2 * plane, 2 * plane + 2)
    blocks = [lin_matrix(e)[sl, sl] for e in ring]
    m0 = np.eye(2)
    for blk in blocks:
        m0 = blk @ m0
    cos_mu = 0.5 * np.trace(m0)
    sin_mu = np.sign(m0[0, 1]) * np.sqrt(1.0 - cos_mu**2)
    b, a = m0[0, 1] / sin_mu, (m0[0, 0] - m0[1, 1]) / (2.0 * sin_mu)
    betas, alphas, psis = [b], [a], [0.0]
    for blk in blocks:
        r11, r12, r21, r22 = blk[0, 0], blk[0, 1], blk[1, 0], blk[1, 1]
        dpsi = np.arctan2(r12, b * r11 - a * r12)
        if dpsi < 0.0:
            dpsi += np.pi
        b, a = ((r11 * b - r12 * a) ** 2 + r12**2) / b, -((r11 * b - r12 * a) * (r21 * b - r22 * a) + r12 * r22) / b
        betas.append(b)
        alphas.append(a)
        psis.append(psis[-1] + dpsi)
    return np.array(betas), np.array(alphas), np.array(psis)


def linear_dispersion(ring: list) -> np.ndarray:
    """Return (D_x, D_x', D_y, D_y') at every boundary of the ideal ring (periodic solution of the affine map)."""
    m = np.eye(5)
    for e in ring:
        m = lin_matrix(e) @ m
    v = np.linalg.solve(np.eye(4) - m[:4, :4], m[:4, 4])
    out = [v]
    for e in ring:
        mm = lin_matrix(e)
        v = mm[:4, :4] @ v + mm[:4, 4]
        out.append(v)
    return np.array(out)


# %% [markdown]
# ### Weights of the elements and the closed-form Green function
#
# The effective strengths per plane are $\kappa_x = h^2 + k - mD_x$ and $\kappa_y = -k + mD_x$. The weights of a thin quadrupole
# or sextupole are lumped at its position; a sector-bend slice has $\kappa = h^2$ (horizontal only) and its weights use the trapezoid
# rule over the slice. The functions below evaluate method A and method B from these weights, the optics of the ideal ring, and the
# tune only.

# %%
def element_weights(ring: list, plane: int, optics_x: tuple, dispersion: np.ndarray) -> np.ndarray:
    """Return the weights (W0, Wc, Ws) of every element for the plane (0: x, 1: y), shape (n, 3)."""
    bx, ax, px = optics_x if plane == 0 else twiss(ring, plane)
    del ax
    w = np.zeros((len(ring), 3))
    for i, el in enumerate(ring):
        if el.kind == "quad":
            lumps = [(i, el.value if plane == 0 else -el.value)]
        elif el.kind == "sext":
            lumps = [(i, (-1.0 if plane == 0 else 1.0) * el.value * dispersion[i, 0])]
        elif el.kind == "bend" and plane == 0:
            half = 0.5 * el.value * RHO / RHO**2  # trapezoid half-weight: kappa = h^2, length = RHO * angle
            lumps = [(i, half), (i + 1, half)]
        else:
            continue
        for j, strength in lumps:
            ww = strength * bx[j]
            w[i] += [ww, ww * np.cos(2.0 * px[j]), ww * np.sin(2.0 * px[j])]
    return w


def prefix(w: np.ndarray) -> np.ndarray:
    """Return cumulative weights at the boundaries, shape (n+1, 3): sum over the elements upstream of each boundary."""
    return np.vstack([np.zeros(3), np.cumsum(w, axis=0)])


def green_closed_orbit(b: np.ndarray, ps: np.ndarray, nu: float, i0: int) -> np.ndarray:
    """Return G(s_k; s_i0) of [2026-015] at every boundary."""
    return np.sqrt(b * b[i0]) * np.cos(np.abs(ps - ps[i0]) - np.pi * nu) / (2.0 * np.sin(np.pi * nu))


def response_method_a(cum: np.ndarray, b: np.ndarray, ps: np.ndarray, nu: float, i0: int) -> np.ndarray:
    """Return Delta D / theta at every boundary from -G + (convolution of G kappa G), in the closed form with weights."""
    mu = 2.0 * np.pi * nu
    tot = cum[-1]
    out = np.zeros(len(b))

    def rng(phi: float, j1: int, j2: int) -> float:
        return np.cos(phi) * (cum[j2, 1] - cum[j1, 1]) + np.sin(phi) * (cum[j2, 2] - cum[j1, 2])

    for k in range(len(b)):
        lo, hi = (i0, k) if i0 <= k else (k, i0)
        delta_psi = ps[hi] - ps[lo]
        sump = ps[hi] + ps[lo]
        pref = np.sqrt(b[k] * b[i0]) / (8.0 * np.sin(np.pi * nu) ** 2)
        braces = (
            np.cos(delta_psi) * (cum[lo, 0] + tot[0] - cum[hi, 0])
            + np.cos(delta_psi - mu) * (cum[hi, 0] - cum[lo, 0])
            + rng(sump - mu, 0, lo)
            + rng(sump, lo, hi)
            + rng(sump + mu, hi, len(b) - 1)
        )
        out[k] = -green_closed_orbit(b, ps, nu, i0)[k] + pref * braces
    return out


def response_method_b(cum: np.ndarray, b: np.ndarray, ps: np.ndarray, nu: float, i0: int) -> np.ndarray:
    """Return Delta D / theta at every boundary from -G + d(G)/d(delta) with the chromatic functions xi, b, Phi."""
    mu = 2.0 * np.pi * nu
    tot = cum[-1]
    xi = -tot[0] / (4.0 * np.pi)
    n = len(b)

    def beat(j: int) -> float:
        p2 = 2.0 * ps[j]
        below = np.cos(p2 - mu) * cum[j, 1] + np.sin(p2 - mu) * cum[j, 2]
        above = np.cos(p2 + mu) * (tot[1] - cum[j, 1]) + np.sin(p2 + mu) * (tot[2] - cum[j, 2])
        return (below + above) / (2.0 * np.sin(mu))

    def sin_int(c: float, j1: int, j2: int) -> float:  # integral of kappa beta sin(c - 2 psi')
        return np.sin(c) * (cum[j2, 1] - cum[j1, 1]) - np.cos(c) * (cum[j2, 2] - cum[j1, 2])

    def phase_change(jl: int, jh: int) -> float:
        pl, ph = 2.0 * ps[jl], 2.0 * ps[jh]
        below = 0.5 * (sin_int(ph - mu, 0, jl) - sin_int(pl - mu, 0, jl))
        above = 0.5 * (-sin_int(pl + mu, jh, n - 1) + sin_int(ph + mu, jh, n - 1))
        between = 0.5 * (sin_int(ph - mu, jl, jh) - sin_int(pl + mu, jl, jh) + 2.0 * np.sin(mu) * (cum[jh, 0] - cum[jl, 0]))
        return -(below + above + between) / (2.0 * np.sin(mu))

    out = np.zeros(n)
    b0 = beat(i0)
    for k in range(n):
        lo, hi = (i0, k) if i0 <= k else (k, i0)
        delta_psi = ps[hi] - ps[lo]
        amp = np.sqrt(b[k] * b[i0]) / (2.0 * np.sin(np.pi * nu))
        g = amp * np.cos(delta_psi - np.pi * nu)
        dg = (
            0.5 * (beat(k) + b0) * g
            - amp * np.sin(delta_psi - np.pi * nu) * (phase_change(lo, hi) - np.pi * xi)
            - np.pi * xi / np.tan(np.pi * nu) * g
        )
        out[k] = -g + dg
    return out


# %% [markdown]
# ### Check 1: the three methods on the ring with sextupoles

# %%
N_SUB = 20
THETA0 = 1.0e-6
ring = build_ring(N_SUB)
n_el = len(ring)
optics = {pl: twiss(ring, pl) for pl in (0, 1)}
nus = {pl: optics[pl][2][-1] / (2.0 * np.pi) for pl in (0, 1)}
disp = linear_dispersion(ring)
print(f"elements={n_el} nu_x={nus[0]:.4f} nu_y={nus[1]:.4f} max D_x={disp[:, 0].max():.3f} max|D_y|={np.abs(disp[:, 2]).max():.1e}")
assert np.abs(disp[:, 2]).max() < 1.0e-12

KICK_POSITIONS = (3, 3 * 60 + 1, 700)
rows = []
for plane in (0, 1):
    b, _, ps = optics[plane]
    cum = prefix(element_weights(ring, plane, optics[0], disp))
    for i0 in KICK_POSITIONS:
        direct = response_direct(ring, i0, plane, THETA0)
        a_ = response_method_a(cum, b, ps, nus[plane], i0)
        b_ = response_method_b(cum, b, ps, nus[plane], i0)
        scale = np.max(np.abs(direct))
        rows.append((plane, i0, np.max(np.abs(a_ - direct)) / scale, np.max(np.abs(b_ - direct)) / scale, np.max(np.abs(a_ - b_)) / scale))
print("plane  kick-index  |A-direct|/max   |B-direct|/max   |A-B|/max")
for r in rows:
    print(f"{'xy'[r[0]]:>5}  {r[1]:10d}  {r[2]:.3e}        {r[3]:.3e}        {r[4]:.3e}")
    assert r[2] < 1.0e-5 and r[3] < 1.0e-5 and r[4] < 1.0e-12  # A and B are algebraically identical

# %% [markdown]
# The difference between A or B and the direct calculation is the quadrature error of the weights of the bend slices
# (trapezoid rule) and the $O(\theta_0^2)$ nonlinearity; A and B agree to rounding error. We check both next.

# %%
print("N_SUB   |A-direct|/max (no sextupole, plane x)")
prev = None
for n_sub in (5, 10, 20, 40):
    r_ = build_ring(n_sub, (0.0, 0.0))
    opt = {pl: twiss(r_, pl) for pl in (0, 1)}
    ds = linear_dispersion(r_)
    i0 = 3 * n_sub // 2 + 1
    cum = prefix(element_weights(r_, 0, opt[0], ds))
    direct = response_direct(r_, i0, 0, THETA0)
    err = np.max(np.abs(response_method_a(cum, opt[0][0], opt[0][2], opt[0][2][-1] / (2.0 * np.pi), i0) - direct)) / np.max(np.abs(direct))
    print(f"{n_sub:5d}   {err:.3e}" + ("" if prev is None else f"   ratio {prev / err:.2f}"))
    if prev is not None:
        assert 3.0 < prev / err < 5.0  # second order in the slice length
    prev = err

print("theta0   |A-direct|/max (plane x, sextupoles on)")
b, _, ps = optics[0]
cum = prefix(element_weights(ring, 0, optics[0], disp))
i0 = KICK_POSITIONS[1]
pred = response_method_a(cum, b, ps, nus[0], i0)
errs = []
for theta0 in (1.0e-4, 1.0e-5, 1.0e-6):
    direct = response_direct(ring, i0, 0, theta0)
    errs.append(np.max(np.abs(pred - direct)) / np.max(np.abs(direct)))
    print(f"{theta0:7.0e}  {errs[-1]:.3e}")
assert errs[0] > 10.0 * errs[1]  # the nonlinear residual scales as theta0^2

# %% [markdown]
# The agreement of A and B does not depend on the ring: the two closed forms are functions of $\beta$, $\psi$, $\nu$ and the
# prefix sums of the weights only, and they coincide for arbitrary values of these inputs (random numbers, not tied to any ring).

# %%
max_diff = 0.0
for _ in range(20):
    n_b = 9
    nu_r = RNG.uniform(1.0, 7.0)
    ps_r = np.sort(RNG.uniform(0.0, 2.0 * np.pi * nu_r, n_b))
    ps_r[0], ps_r[-1] = 0.0, 2.0 * np.pi * nu_r
    b_r = RNG.uniform(1.0, 10.0, n_b)
    cum_r = RNG.normal(size=(n_b, 3))
    cum_r[0] = 0.0
    i_r = int(RNG.integers(0, n_b))
    a_r = response_method_a(cum_r, b_r, ps_r, nu_r, i_r)
    bb_r = response_method_b(cum_r, b_r, ps_r, nu_r, i_r)
    max_diff = max(max_diff, np.max(np.abs(a_r - bb_r)) / np.max(np.abs(a_r)))
print(f"random inputs: max relative difference between the closed forms A and B = {max_diff:.2e}")
assert max_diff < 1.0e-10

# %% [markdown]
# Method B written with the weights (Sec. "Method B written with the weights"): $b(\psi)$, $\Phi$, and the substituted
# $\partial_\delta G$ (with the $W^{(0)}_{0,L}$ terms combined) are built directly from the prefix sums and compared with method A
# for random inputs.

# %%
def response_b_substituted(cum: np.ndarray, b: np.ndarray, ps: np.ndarray, nu: float, i0: int) -> np.ndarray:
    """Return Delta D / theta from the substituted forms b_weights, Phi_weights, and dG_subst2 of the memo."""
    mu = 2.0 * np.pi * nu
    n = len(b)
    w0_total = cum[-1, 0]

    def interval(j1: int, j2: int) -> np.ndarray:
        return cum[j2] - cum[j1]

    def r_comb(phi: float, j1: int, j2: int) -> float:
        w = interval(j1, j2)
        return np.cos(phi) * w[1] + np.sin(phi) * w[2]

    def s_comb(phi: float, j1: int, j2: int) -> float:
        w = interval(j1, j2)
        return np.sin(phi) * w[1] - np.cos(phi) * w[2]

    def beat(j: int) -> float:
        return (r_comb(2.0 * ps[j] - mu, 0, j) + r_comb(2.0 * ps[j] + mu, j, n - 1)) / (2.0 * np.sin(mu))

    out = np.zeros(n)
    for k in range(n):
        lo, hi = (i0, k) if i0 <= k else (k, i0)
        delta_psi = ps[hi] - ps[lo]
        phi_change = -(
            s_comb(2.0 * ps[hi] - mu, 0, hi)
            + s_comb(2.0 * ps[hi] + mu, hi, n - 1)
            - s_comb(2.0 * ps[lo] - mu, 0, lo)
            - s_comb(2.0 * ps[lo] + mu, lo, n - 1)
            + 2.0 * np.sin(mu) * interval(lo, hi)[0]
        ) / (4.0 * np.sin(mu))
        amp = np.sqrt(b[k] * b[i0]) / (2.0 * np.sin(np.pi * nu))
        dg = amp * (
            0.5 * (beat(k) + beat(i0)) * np.cos(delta_psi - np.pi * nu) - phi_change * np.sin(delta_psi - np.pi * nu)
        ) + np.sqrt(b[k] * b[i0]) / (8.0 * np.sin(np.pi * nu) ** 2) * w0_total * np.cos(delta_psi)
        out[k] = dg - green_closed_orbit(b, ps, nu, i0)[k]
    return out


max_diff = 0.0
for _ in range(20):
    n_b = 9
    nu_r = RNG.uniform(1.0, 7.0)
    ps_r = np.sort(RNG.uniform(0.0, 2.0 * np.pi * nu_r, n_b))
    ps_r[0], ps_r[-1] = 0.0, 2.0 * np.pi * nu_r
    b_r = RNG.uniform(1.0, 10.0, n_b)
    cum_r = RNG.normal(size=(n_b, 3))
    cum_r[0] = 0.0
    i_r = int(RNG.integers(0, n_b))
    a_r = response_method_a(cum_r, b_r, ps_r, nu_r, i_r)
    s_r = response_b_substituted(cum_r, b_r, ps_r, nu_r, i_r)
    max_diff = max(max_diff, np.max(np.abs(a_r - s_r)) / np.max(np.abs(a_r)))
print(f"random inputs: max relative difference between method A and the substituted method B = {max_diff:.2e}")
assert max_diff < 1.0e-10


# %% [markdown]
# The double-angle form of $\partial_\delta G$ with $R(\Theta \mp \pi\nu, \Theta \mp 3\pi\nu)$ (equation `dG_half_W` of the memo).

# %%
def response_b_half_angle(cum: np.ndarray, b: np.ndarray, ps: np.ndarray, nu: float, i0: int) -> np.ndarray:
    """Return Delta D / theta from the half-angle form dG_half_W of the memo."""
    pn = np.pi * nu
    n = len(b)

    def r_comb(phi: float, j1: int, j2: int) -> float:
        return np.cos(phi) * (cum[j2, 1] - cum[j1, 1]) + np.sin(phi) * (cum[j2, 2] - cum[j1, 2])

    out = np.zeros(n)
    for k in range(n):
        lo, hi = (i0, k) if i0 <= k else (k, i0)
        delta_psi = ps[hi] - ps[lo]
        theta_sum = ps[hi] + ps[lo]
        braces = (
            r_comb(theta_sum - pn, 0, hi)
            + r_comb(theta_sum + 3.0 * pn, hi, n - 1)
            + r_comb(theta_sum - 3.0 * pn, 0, lo)
            + r_comb(theta_sum + pn, lo, n - 1)
            + 4.0 * np.sin(pn) * np.cos(pn) * (cum[hi, 0] - cum[lo, 0]) * np.sin(delta_psi - pn)
            + 2.0 * np.cos(pn) * cum[-1, 0] * np.cos(delta_psi)
        )
        out[k] = np.sqrt(b[k] * b[i0]) / (16.0 * np.sin(pn) ** 2 * np.cos(pn)) * braces - green_closed_orbit(b, ps, nu, i0)[k]
    return out


max_diff = 0.0
for _ in range(20):
    n_b = 9
    nu_r = RNG.uniform(1.0, 7.0)
    ps_r = np.sort(RNG.uniform(0.0, 2.0 * np.pi * nu_r, n_b))
    ps_r[0], ps_r[-1] = 0.0, 2.0 * np.pi * nu_r
    b_r = RNG.uniform(1.0, 10.0, n_b)
    cum_r = RNG.normal(size=(n_b, 3))
    cum_r[0] = 0.0
    i_r = int(RNG.integers(0, n_b))
    a_r = response_method_a(cum_r, b_r, ps_r, nu_r, i_r)
    h_r = response_b_half_angle(cum_r, b_r, ps_r, nu_r, i_r)
    max_diff = max(max_diff, np.max(np.abs(a_r - h_r)) / np.max(np.abs(a_r)))
print(f"random inputs: max relative difference between method A and the half-angle form = {max_diff:.2e}")
assert max_diff < 1.0e-10

# %% [markdown]
# ### Check 2: the three contributions

# %%
# Contribution 1 (kick itself) is -G; contribution 2 (focusing elements) and 3 (sextupoles) differ by the weights used.
plane = 0
b, _, ps = optics[plane]
i0 = KICK_POSITIONS[1]
w_all = element_weights(ring, plane, optics[0], disp)
is_sext = np.array([e.kind == "sext" for e in ring])
w_sext = np.where(is_sext[:, None], w_all, 0.0)
w_foc = w_all - w_sext
g_ = green_closed_orbit(b, ps, nus[plane], i0)
part1 = -g_
part2 = response_method_a(prefix(w_foc), b, ps, nus[plane], i0) - part1
part3 = response_method_a(prefix(w_sext), b, ps, nus[plane], i0) - part1
total = response_method_a(prefix(w_all), b, ps, nus[plane], i0)
assert np.max(np.abs(part1 + part2 + part3 - total)) < 1.0e-9 * np.max(np.abs(total))  # linear in kappa
direct_total = response_direct(ring, i0, plane, THETA0)
ring_nosext = build_ring(N_SUB, (0.0, 0.0))
direct_nosext = response_direct(ring_nosext, i0, plane, THETA0)
direct_sext_part = direct_total - direct_nosext
direct_kick_foc = direct_nosext
scale = np.max(np.abs(direct_total))
print(f"max|part1|={np.max(np.abs(part1)):.1f}  max|part2|={np.max(np.abs(part2)):.1f}  max|part3|={np.max(np.abs(part3)):.1f}  [m/rad]")
print(f"sextupole part: analytic vs direct difference  {np.max(np.abs(part3 - direct_sext_part)) / scale:.2e}")
print(f"kick + focusing: analytic vs direct without sextupoles  {np.max(np.abs(part1 + part2 - direct_kick_foc)) / scale:.2e}")
assert np.max(np.abs(part3 - direct_sext_part)) / scale < 1.0e-5
assert np.max(np.abs(part1 + part2 - direct_kick_foc)) / scale < 1.0e-5

# Response of a thin sextupole through 2026-017: K_j = m l x_c(s_j), Delta D = sum_j -D_x(s_j) G(s;s_j) K_j  (same as part3).
x_c = g_
pred_sext = np.zeros(len(b))
for j, el in enumerate(ring):
    if el.kind == "sext":
        pred_sext += -disp[j, 0] * green_closed_orbit(b, ps, nus[plane], j) * el.value * x_c[j]
print(f"sextupole part vs [2026-017] superposition: {np.max(np.abs(part3 - pred_sext)) / scale:.2e}")
assert np.max(np.abs(part3 - pred_sext)) / scale < 1.0e-12

# %% [markdown]
# ### Check 3: structure
#
# A horizontal kick must not change $D_y$ and a vertical kick must not change $D_x$ at first order. The response is symmetric
# in $s$ and $s_0$ except through the weights; the dependence on the tune is $\nu \to \nu + n$ invariant.

# %%
for plane, col_other in ((0, 2), (1, 0)):
    kp = (1.0e-6, 0.0) if plane == 0 else (0.0, 1.0e-6)
    dd = (dispersion_direct(ring, KICK_POSITIONS[1], kp) - dispersion_direct(ring, KICK_POSITIONS[1], (-kp[0], -kp[1]))) / 2.0e-6
    print(f"kick plane {'xy'[plane]}: max|response in the other plane| = {np.max(np.abs(dd[:, col_other])):.2e}")
    assert np.max(np.abs(dd[:, col_other])) < 1.0e-6 * np.max(np.abs(dd[:, 2 - col_other]))

# Symmetry of the closed-form response in (s, s0) for the same weights.
b, _, ps = optics[0]
cum = prefix(element_weights(ring, 0, optics[0], disp))
ia, ib = 100, 600
assert abs(response_method_a(cum, b, ps, nus[0], ib)[ia] + green_closed_orbit(b, ps, nus[0], ib)[ia] - (response_method_a(cum, b, ps, nus[0], ia)[ib] + green_closed_orbit(b, ps, nus[0], ia)[ib])) < 1.0e-9 * np.max(np.abs(cum))
print("symmetry in (s, s0) of the convolution term checked")

# %% [markdown]
# ## Summary
#
# $$
# G^{DC}(s;s_0) = -G(s;s_0) + \oint G(s;s')\,\kappa(s')\,G(s';s_0)\,\mathrm{d}s', \qquad
# \kappa_x = h^2 + k - m D_x, \quad \kappa_y = -k + m D_x ,
# $$
# with the closed form of the convolution in terms of the weights $W^{(0)}$, $W^{(c)}$, $W^{(s)}$ of the elements of the ideal ring.

# %% [markdown]
# This notebook is licensed under GPL-3.0-or-later; its narrative text is licensed under CC BY 4.0.
# See [LICENSING.md](../../LICENSING.md).
