#!/usr/bin/env python3
"""srm.py: particle size distribution from SAXS by the statistical regularization method.

The script is written from scratch, only from three papers by A.V. Kuchko and A.V. Smirnov:

  [1] Nanosystems: Phys. Chem. Math., 2012, 3(3), 76-91. The statistical regularization
      method (SRM). Plain equation numbers such as (22) refer to this paper.
  [2] Sci. Tech. J. Inf. Technol. Mech. Opt., 2015, 15(2), 267-274. SAXSEV 2.1: criteria
      for choosing the regularization parameter, numbered [2](2)...[2](11).
  [3] Nanosystems: Phys. Chem. Math., 2022, 13(1), 62-70. Iterative method that takes the
      interference contribution into account, numbered [3](1)...[3](13), [3](A1)...[3](A18).

Wherever the papers leave a decision open, the comment says "CHOICE:" and explains it.
Where a formula of a paper is corrected, the comment says "ERRATUM:".

Usage
  python srm.py list                         presets and what they do
  python srm.py run PRESET [--data FILE] [--out DIR] [--set key=value ...]
  python srm.py selftest                     form factors against adaptive quadrature

Units: q in nm^-1, radii of gyration Rg in nm. The input file has columns q, I and,
optionally, S (the r.m.s. error of I); lines starting with # are skipped.

Requires numpy and scipy.
"""
import argparse
import copy
import functools
import json
import math
import os
import sys

import numpy as np
from scipy import integrate, optimize, special

# -------------------------------------------------------------------------------------------
# Presets. A preset is a plain dictionary; any key can be overridden from the command line,
# e.g. --set method.grid.M=60 --set method.alpha.n=81 --set data.noise=false.
# -------------------------------------------------------------------------------------------

COMMON_METHOD = {
    "shape": "ell", "eps": 1.0,                        # particle shape and anisometry for K
    # CHOICE: the papers do not fix the Rg range. It is set from the q range:
    # Rg_min = k_min * c / q_max, Rg_max = k_max * c / q_min, c = pi / sqrt(5/3) being the Rg
    # of a sphere of radius pi/q. Factors 0.5 and 1.5 are those of the SAXSEV grid generator:
    # pi/q_max is the resolution limit of the data, and a sphere with R = pi/q_min has its
    # first minimum at about 1.43 q_min, i.e. it is still resolved by the data.
    # Explicit limits can be given with grid.rg_min and grid.rg_max.
    "grid": {"k_min": 0.5, "k_max": 1.5, "rg_min": None, "rg_max": None, "M": 50,
             "kind": "log"},                           # [1] p.84: the log grid is preferable
    # [1] p.82: alpha from 1e-10 to 1e10 on a log grid.
    "alpha": {"lg_min": -10.0, "lg_max": 10.0, "n": 41},
    # CHOICE: an alpha is unreliable when the solution of (20) loses more than six digits:
    # cond(B + alpha*Omega) * u > 1e-6, u = 2^-53 the unit roundoff.
    "max_lost_digits": 1e-6,
    # [1] sect. 4: region of characteristic behaviour of Phi, Phi0, X. The papers describe it in
    # words; CHOICE of the thresholds: Phi "about 1" is 0.1 <= Phi <= 10, "changes weakly" is
    # |d lg Phi / d lg alpha| <= 0.1 on at least 3 consecutive alpha, an inflection of F(alpha)
    # in log-log scale is a local minimum of |d lg F / d lg alpha| deeper than 1e-4, and
    # "negative values are insignificant", (26), is |Phi - Phi0| / Phi <= 0.1.
    "region": {"phi_lo": 0.1, "phi_hi": 10.0, "flat": 0.1, "min_run": 3, "depth": 1e-4,
               "neg": 0.1},
    # [2](10): Nerr counts points with |I_alpha - I_src| above twice (or three times) S.
    "errdev_k": 2.0,
    # [2](6) and (9) use the symbol Phi of [2](2), the mean square of the normalized residuals.
    # CHOICE: "rms" takes there its root sqrt(Phi). Read literally, (6) would be
    # sqrt(Phi^2 - Phi0^2) of mean squares, a fourth power of the residuals, and its expected
    # value a = 0.7 would lose the meaning it has with root mean squares (sqrt(1 - 0.7^2) = 0.71
    # for 1 at the chosen alpha and 0.7 at the smallest one). SAXSEV computes both criteria from
    # root mean squares. "mean_square" follows (2) literally.
    "criteria_phi": "rms",
    # [2](11): the expected values a, widths c and weights w are "set by default" in SAXSEV;
    # the paper gives no numbers. CHOICE: the defaults of SAXSEV 2.1 (setup.py).
    "total": {
        "a": {"DISCRP": 0.7, "OSCIL": 0.3, "STABIL": 0.0, "SYSDEV": 1.0, "POSITIV": 1.0,
              "VALCEN": 1.0, "ERRDEV": 0.0, "IMPMIN": 0.0},
        "c": {"DISCRP": 0.2, "OSCIL": 1.3, "STABIL": 0.02, "SYSDEV": 0.2, "POSITIV": 0.01,
              "VALCEN": 0.01, "ERRDEV": 0.1, "IMPMIN": 0.2},
        "w": {"DISCRP": 3.0, "OSCIL": 1.0, "STABIL": 1.0, "SYSDEV": 2.0, "POSITIV": 1.0,
              "VALCEN": 1.0, "ERRDEV": 6.0, "IMPMIN": 6.0},
    },
}

KS2012_MODEL = {"kind": "model", "distribution": "schulz_zimm", "n": 5.0, "beta": 0.4,
                "shape": "ell", "eps": 1.0, "q_min": 0.02, "q_max": 2.0, "N": 100,
                "noise": True, "seed": 1}


def model_method(**change):
    """Method settings for the model curves: the Rg range 0.5...50 nm of Fig. 2 of [1]
    (the rule from the q range would give 0.6...183 nm, far beyond the distribution)."""
    m = copy.deepcopy(COMMON_METHOD)
    m["grid"].update(rg_min=0.5, rg_max=50.0)
    m.update(change)
    return m


PRESETS = {
    "ks2012": {
        "about": "[1] sect. 5: Schulz-Zimm (30), n=5, beta=0.4 nm^-1, spheres, q=0.02..2 nm^-1, "
                 "S=sqrt(I), noise (31)",
        "data": dict(KS2012_MODEL),
        "method": model_method(),
    },
    "ks2012-exact": {
        "about": "as ks2012, without noise",
        "data": dict(KS2012_MODEL, noise=False),
        "method": model_method(),
    },
    "ks2012-ell2": {
        "about": "as ks2012, prolate ellipsoids eps=2 in the model and in K",
        "data": dict(KS2012_MODEL, eps=2.0),
        "method": model_method(eps=2.0),
    },
    "ks2012-cil05": {
        "about": "as ks2012, cylinders eps=0.5 in the model and in K",
        "data": dict(KS2012_MODEL, shape="cil", eps=0.5),
        "method": model_method(shape="cil", eps=0.5),
    },
    # [3] does not say which alpha the iterations use. CHOICE for the model of [3]: alpha = 1e3;
    # for alpha from 10 to 1e3 the error without the interference correction is 70.8 % (phi 0.3)
    # and 99 % (phi 0.4), as in Table 1 of [3] (71 % and 98 %). [3] averages for phi > 0.3; at
    # phi = 0.3 the plain iterations oscillate (here and in SAXSEV), so averaging is on there too.
    "ks2022-phi03": {
        "about": "[3] sect. 4.1: gamma (1), k=6, theta=2.5, hard spheres with volume fraction 0.3, "
                 "iterations at alpha=1e3 with averaging after every 4",
        "data": {"kind": "model_py", "distribution": "gamma", "k": 6.0, "theta": 2.5, "phi": 0.3,
                 "q_min": 0.02, "q_max": 2.0, "N": 100, "noise": False, "seed": 1},
        "method": model_method(),
        "iterate": {"phi": 0.3, "n_iter": 40, "average_every": 4, "tol": 1e-3, "alpha": 1e3},
    },
    "ks2022-phi04": {
        "about": "[3] sect. 4.1: as ks2022-phi03 with volume fraction 0.4",
        "data": {"kind": "model_py", "distribution": "gamma", "k": 6.0, "theta": 2.5, "phi": 0.4,
                 "q_min": 0.02, "q_max": 2.0, "N": 100, "noise": False, "seed": 1},
        "method": model_method(),
        "iterate": {"phi": 0.4, "n_iter": 40, "average_every": 4, "tol": 1e-3, "alpha": 1e3},
    },
    "experiment": {
        "about": "measured curve from --data (q in nm^-1, I[, S]); S = sqrt(I) unless the file "
                 "has S; spheres",
        "data": {"kind": "file", "path": None, "sigma": "auto"},
        "method": copy.deepcopy(COMMON_METHOD),
    },
    "experiment-iter": {
        "about": "measured curve, preprocessing of [3] sect. 3 (set prep.q1..q4), iterations "
                 "with volume fraction 0.4 and averaging",
        "data": {"kind": "file", "path": None, "sigma": "auto"},
        "prep": {"q1": None, "q2": None, "q3": None, "q4": None},
        "method": copy.deepcopy(COMMON_METHOD),
        "iterate": {"phi": 0.4, "n_iter": 20, "average_every": 4, "tol": 1e-3, "alpha": None},
    },
}

U_ROUNDOFF = np.finfo(float).eps / 2.0
C_SPHERE = math.pi / math.sqrt(5.0 / 3.0)
CRITERIA = ("POSITIV", "SYSDEV", "STABIL", "DISCRP", "VALCEN", "OSCIL", "IMPMIN", "ERRDEV")


# -------------------------------------------------------------------------------------------
# Elementary functions
# -------------------------------------------------------------------------------------------

def sphere_amplitude(x):
    """3 (sin x - x cos x) / x^3; its square is Phi(x) of Table 1 [1] and of [3](3)."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = np.abs(x) < 0.5
    t = x[small] ** 2
    # Taylor series 3 sum_k (-1)^(k+1) 2k x^(2k-2) / (2k+1)!, the direct formula cancels here
    out[small] = (1.0 - t / 10.0 + t ** 2 / 280.0 - t ** 3 / 15120.0 + t ** 4 / 1330560.0
                  - t ** 5 / 172972800.0 + t ** 6 / 31135104000.0)
    y = x[~small]
    out[~small] = 3.0 * (np.sin(y) - y * np.cos(y)) / y ** 3
    return out


def sinc(x):
    """sin(x)/x, Psi of [3](A15); its square is S(t) of Table 1 [1]."""
    return np.sinc(np.asarray(x, dtype=float) / math.pi)


def bessel_ratio(t):
    """J1(t)/t; its square is G(t) of Table 1 [1]."""
    t = np.asarray(t, dtype=float)
    out = np.full(t.shape, 0.5)
    nz = np.abs(t) > 1e-8
    out[nz] = special.j1(t[nz]) / t[nz]
    return out


@functools.lru_cache(maxsize=None)
def gauss_legendre01(n):
    """Gauss-Legendre nodes and weights on [0, 1]."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def node_count(phase, per_rad=1.0, base=32, step=16):
    """Nodes for an integrand whose argument runs over `phase` radians.

    Gauss-Legendre integrates such an oscillating integrand to about 1e-12 with roughly one
    node per radian plus a few dozen; rounded up to multiples of `step` to group the work.
    """
    n = base + np.ceil(per_rad * np.asarray(phase, dtype=float))
    return (np.ceil(n / step) * step).astype(int)


def by_node_count(Q, n, func, max_elements=4e6):
    """func(Q[subset], n) evaluated for groups of Q needing the same number of nodes,
    in chunks of at most max_elements (Q values times nodes)."""
    out = np.empty(Q.shape)
    for m in np.unique(n):
        idx = np.flatnonzero(n == m)
        step = max(1, int(max_elements // m))
        for k in range(0, idx.size, step):
            sel = idx[k:k + step]
            out[sel] = func(Q[sel], int(m))
    return out


# -------------------------------------------------------------------------------------------
# Particles: Table 1 of [1] (dimensions, normalized intensities (2)-(4)) and Table 3 (K_ft)
# -------------------------------------------------------------------------------------------

SHAPES = ("ell", "cil", "par")


def dimension(shape, rg, eps):
    """Dimension that multiplies q in the form factor: R for the ellipsoid, D for the
    cylinder, a for the parallelepiped (Table 1 [1])."""
    rg = np.asarray(rg, dtype=float)
    if shape == "ell":
        return rg * math.sqrt(5.0 / (2.0 + eps ** 2))
    if shape == "cil":
        return rg * math.sqrt(24.0 / (2.0 * eps ** 2 + 3.0))
    if shape == "par":
        return rg * math.sqrt(12.0 / (2.0 + eps ** 2))
    raise ValueError(f"unknown shape {shape!r}")


def volume(shape, rg, eps):
    """V_ft(Rg, eps) from the dimensions of Table 1 [1]."""
    d = dimension(shape, rg, eps)
    if shape == "ell":                     # semi-axes R, R, eps*R
        return 4.0 / 3.0 * math.pi * eps * d ** 3
    if shape == "cil":                     # diameter D, height eps*D
        return math.pi / 4.0 * eps * d ** 3
    return eps * d ** 3                    # edges a, a, eps*a


def form_factor(shape, eps, Q):
    """Normalized intensity F_ft as a function of Q = q * dimension, (2)-(4) of [1]."""
    Q = np.abs(np.asarray(Q, dtype=float))
    shape_in = Q.shape
    Q = Q.ravel()
    if shape == "ell":
        if eps == 1.0:                     # sphere: the integrand of (2) does not depend on x
            out = sphere_amplitude(Q) ** 2
        else:
            # (2): the argument runs from Q to Q*eps, Phi oscillates twice per pi of it
            out = by_node_count(Q, node_count(2.0 * Q * abs(eps - 1.0)),
                                lambda Qs, n: _ff_ell(Qs, eps, n))
    elif shape == "cil":
        out = by_node_count(Q, node_count(Q * (1.0 + eps)), lambda Qs, n: _ff_cil(Qs, eps, n))
    elif shape == "par":
        out = by_node_count(Q, node_count(Q * (1.0 + eps)), lambda Qs, n: _ff_par(Qs, eps, n))
    else:
        raise ValueError(f"unknown shape {shape!r}")
    return out.reshape(shape_in)


def _ff_ell(Q, eps, n):
    x, w = gauss_legendre01(n)
    u = Q[:, None] * np.sqrt(1.0 + x ** 2 * (eps ** 2 - 1.0))[None, :]
    return (sphere_amplitude(u) ** 2) @ w


def _ff_cil(Q, eps, n):
    # (3) with x = sin(theta): sqrt(1 - x^2) = cos(theta), dx = cos(theta) d theta; the
    # substitution removes the square-root endpoint singularity of the integrand.
    t, w = gauss_legendre01(n)
    th = 0.5 * math.pi * t
    wt = 0.5 * math.pi * w * np.cos(th)
    g = bessel_ratio(0.5 * Q[:, None] * np.cos(th)[None, :]) ** 2
    s = sinc(0.5 * eps * Q[:, None] * np.sin(th)[None, :]) ** 2
    return 4.0 * ((g * s) @ wt)


def _ff_par(Q, eps, n, n_inner=None):
    # (4) with x = sin(theta) as for the cylinder; the inner integral over y is computed for
    # every node of the outer one.
    t, w = gauss_legendre01(n)
    th = 0.5 * math.pi * t
    wt = 0.5 * math.pi * w * np.cos(th)
    m = int(node_count(1.5 * float(np.max(Q))))
    y, wy = gauss_legendre01(m)
    y = 0.5 * math.pi * y
    wy = 0.5 * math.pi * wy
    out = np.empty(Q.size)
    chunk = max(1, int(4e6 // (n * m)))
    for k in range(0, Q.size, chunk):
        Qk = Q[k:k + chunk]
        a = 0.5 * Qk[:, None, None] * np.cos(th)[None, :, None]
        inner = (sinc(a * np.cos(y)) ** 2 * sinc(a * np.sin(y)) ** 2) @ wy
        outer = sinc(0.5 * eps * Qk[:, None] * np.sin(th)[None, :]) ** 2 * inner
        out[k:k + chunk] = 2.0 / math.pi * (outer @ wt)
    return out


def surface_coefficient(shape, eps):
    """K_ft(eps) of Table 3 [1]: S/V = K_ft(eps)/Rg, (35)."""
    if shape == "ell":
        e2 = eps * eps
        den = 2.0 * eps * math.sqrt(5.0 / (2.0 + e2))
        if abs(eps - 1.0) < 1e-12:
            # ERRATUM: Table 3 gives K_e for eps < 1 and eps > 1 only; both tend to 3/sqrt(5/3)
            return 3.0 / math.sqrt(5.0 / 3.0)
        if eps < 1.0:
            s = math.sqrt(1.0 - e2)
            return 3.0 * (1.0 + e2 / s * math.log((1.0 + s) / eps)) / den
        s = math.sqrt(e2 - 1.0)
        return 3.0 * (1.0 + e2 / s * math.asin(s / eps)) / den
    if shape == "par":
        return 2.0 * (2.0 * eps + 1.0) / (eps * math.sqrt(12.0 / (2.0 + eps ** 2)))
    if shape == "cil":
        return 2.0 * (2.0 * eps + 1.0) / (eps * math.sqrt(24.0 / (3.0 + 2.0 * eps ** 2)))
    raise ValueError(shape)


# -------------------------------------------------------------------------------------------
# Discretization: grid, quadrature coefficients (9), K (8), D (14), Omega (15), norm (29)
# -------------------------------------------------------------------------------------------

def rg_grid(q, grid):
    """Nodes Rg_1 < ... < Rg_M (see the CHOICE on the range in COMMON_METHOD)."""
    lo = grid.get("rg_min") or grid["k_min"] * C_SPHERE / float(np.max(q))
    hi = grid.get("rg_max") or grid["k_max"] * C_SPHERE / float(np.min(q))
    if grid.get("kind", "log") == "log":
        return np.geomspace(lo, hi, int(grid["M"]))
    return np.linspace(lo, hi, int(grid["M"]))


def quad_coefficients(x):
    """C_i of (9): trapezoid rule on the nodes x."""
    c = np.empty_like(x)
    c[0] = 0.5 * (x[1] - x[0])
    c[-1] = 0.5 * (x[-1] - x[-2])
    c[1:-1] = 0.5 * (x[2:] - x[:-2])
    return c


def kernel(q, rg, shape, eps):
    """K_{j,i} = V_ft(Rg_i, eps) F_ft(q_j, Rg_i, eps) C_i, (8)."""
    Q = np.outer(q, dimension(shape, rg, eps))
    return form_factor(shape, eps, Q) * (volume(shape, rg, eps) * quad_coefficients(rg))[None, :]


def second_derivative(rg):
    """D_{k,i} of (14): the second derivative at Rg'_k = Rg_{k+1}, k = 1..M-2."""
    m = rg.size
    d = np.diff(rg)
    h0, h1 = d[:-1], d[1:]
    k = np.arange(m - 2)
    D = np.zeros((m - 2, m))
    D[k, k] = 2.0 / ((h0 + h1) * h0)
    D[k, k + 1] = -2.0 / (h1 * h0)
    D[k, k + 2] = 2.0 / ((h0 + h1) * h1)
    return D


def omega(rg):
    """Omega_{i,t} of (15): sum_m D_{m,i} D_{m,t} C'_m, C' being (9) on the nodes Rg'."""
    D = second_derivative(rg)
    return D.T @ (quad_coefficients(rg[1:-1])[:, None] * D)


def norm(rg, f):
    """||f|| of (29) with the coefficients (9); works on the last axis."""
    return np.sqrt(np.sum(quad_coefficients(rg) * np.asarray(f) ** 2, axis=-1))


def relative_difference(rg, f_ref, f, same_scale=True):
    """delta(f_ref, f) = ||f_ref - f|| / ||f_ref||, (32) of [1] and (4) of [3].

    CHOICE: when the two functions have no common scale (the model with interference), both
    are normalized to unit area sum_i C_i f_i first.
    """
    if not same_scale:
        c = quad_coefficients(rg)
        f_ref = f_ref / np.sum(c * f_ref)
        f = f / np.sum(c * f)
    return float(norm(rg, f_ref - f) / norm(rg, f_ref))


# -------------------------------------------------------------------------------------------
# Statistical regularization: (12), (20)-(25), (27), (28)
# -------------------------------------------------------------------------------------------

def alpha_grid(spec):
    return np.logspace(spec["lg_min"], spec["lg_max"], int(spec["n"]))


def solve(K, J, S, Om, alpha):
    """f^alpha (22) and Delta f (23) for one alpha; returns (f, df, cond)."""
    w = 1.0 / S ** 2
    B = K.T @ (K * w[:, None])
    a = K.T @ (w * J)
    A = B + alpha * Om
    inv = np.linalg.inv(A)
    f = np.linalg.solve(A, a)
    d = np.diag(inv)
    df = np.where(d > 0, np.sqrt(np.abs(d)), np.nan)
    return f, df, float(np.linalg.cond(A)), inv


def scan(K, J, S, Om, alphas, max_lost_digits=1e-6):
    """Solutions and estimating functions for every alpha.

    Returns a dict of arrays indexed by alpha: f (22), df (23), Phi (24), X (25), Phi0 (27),
    pos (28) is computed by `criteria`, cond, and `reliable` (see the CHOICE in COMMON_METHOD).
    """
    w = 1.0 / S ** 2
    B = K.T @ (K * w[:, None])                         # (12)
    a = K.T @ (w * J)                                   # (12)
    A = B[None, :, :] + alphas[:, None, None] * Om[None, :, :]
    with np.errstate(all="ignore"):
        cond = np.linalg.cond(A)
        f = np.linalg.solve(A, np.broadcast_to(a, (alphas.size, a.size))[..., None])[..., 0]
        d = np.diagonal(np.linalg.inv(A), axis1=1, axis2=2)
        df = np.where(d > 0, np.sqrt(np.abs(d)), np.nan)
        fit = f @ K.T                                   # I^alpha_j = sum_i K_ji f_i, (8)
        fit0 = np.maximum(f, 0.0) @ K.T                 # I_0^alpha: negative f replaced by zeros
        phi = np.mean(((fit - J) / S) ** 2, axis=1)     # (24)
        phi0 = np.mean(((fit0 - J) / S) ** 2, axis=1)   # (27)
        x = np.einsum("ai,it,at->a", f, Om, f)          # (25)
    reliable = (cond * U_ROUNDOFF <= max_lost_digits) & np.all(np.isfinite(f), axis=1)
    return {"alpha": alphas, "f": f, "df": df, "fit": fit, "fit0": fit0, "phi": phi,
            "phi0": phi0, "x": x, "cond": cond, "reliable": reliable}


# -------------------------------------------------------------------------------------------
# Choice of alpha 1: region of characteristic behaviour of Phi, Phi0 and X, [1] sect. 4
# -------------------------------------------------------------------------------------------

def _runs(mask, min_len):
    """[(start, stop)] of runs of True of length >= min_len."""
    out, i = [], 0
    while i < mask.size:
        if mask[i]:
            j = i
            while j < mask.size and mask[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def _inflections(slope, lo, hi, depth):
    """Local minima of |slope| at i in [lo, hi), deeper than `depth` than both neighbours."""
    a = np.abs(slope)
    return [i for i in range(max(lo, 1), min(hi, a.size - 1))
            if a[i - 1] - a[i] > depth and a[i + 1] - a[i] > depth]


def choose_region(res, p):
    """alpha_opt by [1] sect. 4.

    In the region where Phi is about 1, has an inflection and changes weakly, alpha_opt is
    refined by the inflection of X(alpha) (25); negative values must be insignificant (26).
    Returns (index of alpha_opt or None, reason).
    """
    idx = np.flatnonzero(res["reliable"] & (res["phi"] > 0) & (res["phi0"] > 0) & (res["x"] > 0))
    if idx.size < p["min_run"]:
        return None, "too few reliable alpha"
    la = np.log10(res["alpha"][idx])
    s_phi = np.gradient(np.log10(res["phi"][idx]), la)
    s_x = np.gradient(np.log10(res["x"][idx]), la)
    phi = res["phi"][idx]
    plateau = (phi >= p["phi_lo"]) & (phi <= p["phi_hi"]) & (np.abs(s_phi) <= p["flat"])
    reason = "no plateau of Phi ~ 1"
    for lo, hi in _runs(plateau, p["min_run"]):
        if not _inflections(s_phi, lo, hi, p["depth"]):
            reason = "no inflection of Phi in the plateau"
            continue
        ix = _inflections(s_x, lo, hi, p["depth"])
        if not ix:
            reason = "no inflection of X in the plateau"
            continue
        k = idx[ix[-1]]
        if abs(res["phi"][k] - res["phi0"][k]) / res["phi"][k] <= p["neg"]:     # (26)
            return int(k), "ok"
        reason = "negative values are significant, (26)"
    return None, reason


# -------------------------------------------------------------------------------------------
# Choice of alpha 2: criteria [2](3)-(10) and the generalized criterion TOTAL [2](11)
# -------------------------------------------------------------------------------------------

def criteria(res, rg, J, S, errdev_k=2.0, criteria_phi="rms"):
    """Criteria of [2] for every alpha of the scan (arrays indexed by alpha).

    Norms are (29) with the coefficients (9). The scan must be in increasing alpha.
    criteria_phi: what Phi means in (6) and (9), see the CHOICE in COMMON_METHOD.
    """
    f, fit, fit0 = res["f"], res["fit"], res["fit0"]
    alpha, phi, phi0 = res["alpha"], res["phi"], res["phi0"]
    if criteria_phi == "rms":
        phi, phi0 = np.sqrt(phi), np.sqrt(phi0)
    n_f = norm(rg, f)
    with np.errstate(all="ignore"):
        out = {"POSITIV": norm(rg, np.maximum(f, 0.0)) / n_f}                    # [2](3)
        sign = np.sign(fit - J)                                                    # [2](4)
        out["SYSDEV"] = 2.0 * np.sum(sign[:, 1:] != sign[:, :-1], axis=1) / J.size
        stabil = np.full(alpha.size, np.nan)                                       # [2](5)
        stabil[:-1] = (norm(rg, f[1:] - f[:-1]) * alpha[:-1]
                       / (n_f[:-1] * (alpha[1:] - alpha[:-1])))
        out["STABIL"] = stabil
        # [2](6): Phi_0 there is Phi at the minimal alpha. CHOICE: the minimal reliable alpha.
        rel = np.flatnonzero(res["reliable"])
        phi_min_alpha = phi[rel[0]] if rel.size else np.nan
        out["DISCRP"] = np.sqrt(phi ** 2 - phi_min_alpha ** 2)
        # [2](7): f_trunc equals f in the 2nd and 3rd quarters of the radius range, else 0
        span = rg[-1] - rg[0]
        inner = (rg >= rg[0] + 0.25 * span) & (rg <= rg[0] + 0.75 * span)
        out["VALCEN"] = norm(rg, f * inner) / n_f
        # [2](8): CHOICE: ||f'|| of the piecewise linear f, sum_k (f_{k+1}-f_k)^2/(Rg_{k+1}-Rg_k)
        dnorm = np.sqrt(np.sum(np.diff(f, axis=1) ** 2 / np.diff(rg), axis=1))
        out["OSCIL"] = dnorm * span / (math.pi * n_f)
        out["IMPMIN"] = (phi0 - phi) / phi                                         # [2](9)
        out["ERRDEV"] = np.sum(np.abs(fit - J) > errdev_k * S, axis=1) / J.size    # [2](10)
    return out


def total(crit, params):
    """TOTAL of [2](11): sum_i w_i exp(-(criterion_i - a_i)^2 / c_i^2) / sum_i w_i."""
    a, c, w = params["a"], params["c"], params["w"]
    num = sum(w[k] * np.exp(-((crit[k] - a[k]) / c[k]) ** 2) for k in CRITERIA)
    return num / sum(w[k] for k in CRITERIA)


# -------------------------------------------------------------------------------------------
# Specific surface (36) and its uncertainty (37)
# -------------------------------------------------------------------------------------------

def specific_surface(rg, f, df, cov, shape, eps):
    """S_ud (36) of f_plus (negative values replaced by zeros, as in [1] sect. 5).

    ERRATUM: (37) misses the factor K_ft(eps) in the derivative; it is included here.
    Returns (S_ud, Delta S_ud by (37), Delta S_ud with the full covariance (B + alpha Omega)^-1).
    """
    fp = np.maximum(f, 0.0)
    c = quad_coefficients(rg)
    kft = surface_coefficient(shape, eps)
    den = np.sum(c * fp)
    s = kft * np.sum(c * fp / rg) / den
    grad = kft * c / den * (1.0 / rg - np.sum(c * fp / rg) / den)
    ds_diag = math.sqrt(np.sum((grad * df) ** 2))
    ds_full = math.sqrt(max(float(grad @ cov @ grad), 0.0))
    return s, ds_diag, ds_full


# -------------------------------------------------------------------------------------------
# Interference: hard spheres in the Percus-Yevick approximation, [3](A1)-(A18), (2), (3)
# -------------------------------------------------------------------------------------------

def number_distribution(rg, f):
    """Number distribution n(R) of sphere radii R = sqrt(5/3) Rg from the volume distribution
    f(Rg): n(R) dR ~ f(Rg) dRg / V(R) ([1] (6)), normalized by the quadrature (9) on the nodes.
    Returns (R, n) on the nodes."""
    r = math.sqrt(5.0 / 3.0) * rg
    n = np.maximum(f, 0.0) / (4.0 / 3.0 * math.pi * r ** 3) * math.sqrt(3.0 / 5.0)
    return r, n / np.sum(quad_coefficients(r) * n)


def py_intensity(q, r, n, phi):
    """I(q) of [3](A1) and I0(q), the sum of the particle intensities, in the same units.

    n(r) is the normalized number distribution of radii on the nodes r, phi the volume
    fraction. CHOICE: the averages (A17), (A18) are computed with the quadrature (9) on the
    same nodes, as the integral (7) is discretized in K (8); a smooth interpolant of n on a
    fine grid gives the same accuracy for the model of [3] (both about 1e-3 in S(q) with 50
    nodes), linear interpolation is ten times worse. I0 is the limit of (A1) for phi -> 0,
    (phi/V_m) <V^2 Phi^2>, so S = I/I0 of [3](2) tends to 1 at large q without rescaling.
    Returns (I, I0).
    """
    c = quad_coefficients(r)
    w = c * n / np.sum(c * n)
    v = 4.0 / 3.0 * math.pi * r ** 3
    vm = np.sum(w * v)                                                 # (A18)
    pref = math.pi * phi / (6.0 * vm)                                  # (A17)

    def avg(y):                                                        # <y> of (A17), last axis
        return pref * np.sum(w * y, axis=-1)

    d = 2.0 * r
    xi2, xi3 = avg(d ** 2), avg(d ** 3)                                # (A16)
    I = np.empty(q.size)
    I0 = np.empty(q.size)
    chunk = max(1, int(2e6 // r.size))
    for k in range(0, q.size, chunk):
        qk = q[k:k + chunk, None]
        X = qk * r[None, :]
        fa = sphere_amplitude(X)                                       # Phi of (A15)
        ps = sinc(X)                                                   # Psi of (A15)
        e = np.exp(1j * X)
        F11 = 1.0 - xi3 + avg(d ** 3 * fa * e)                         # (A11)
        F12 = avg(d ** 4 * fa * e)                                     # (A12)
        F21 = 0.5 * (1.0 - xi3) * 1j * qk[:, 0] - 3.0 * xi2 + 3.0 * avg(d ** 2 * ps * e)   # (A13)
        F22 = 1.0 - xi3 + 3.0 * avg(d ** 3 * ps * e)                   # (A14)
        vfe = avg(v * fa * e)
        dvfe = avg(d * v * fa * e)
        T1 = F11 * F22 - F12 * F21                                     # (A8)
        T2 = F21 * dvfe - F22 * vfe                                    # (A9)
        T3 = F12 * vfe - F11 * dvfe                                    # (A10)
        C = (avg(v ** 2 * fa ** 2) * np.abs(T1) ** 2                   # (A2)
             + avg(d ** 6 * fa ** 2) * np.abs(T2) ** 2                 # (A3)
             + 9.0 * avg(d ** 4 * ps ** 2) * np.abs(T3) ** 2           # (A4)
             + 2.0 * avg(v * d ** 3 * fa ** 2) * np.real(T1 * np.conj(T2))     # (A5)
             + 6.0 * avg(v * d ** 2 * fa * ps) * np.real(T1 * np.conj(T3))     # (A6)
             + 6.0 * avg(d ** 5 * fa * ps) * np.real(T2 * np.conj(T3)))        # (A7)
        I[k:k + chunk] = 6.0 * C / (math.pi * np.abs(T1) ** 2)        # (A1)
        I0[k:k + chunk] = 6.0 / math.pi * avg(v ** 2 * fa ** 2)
    return I, I0


def structure_factor(q, rg, f, phi):
    """S(q) = I(q)/I0(q), [3](2) and (6), for the volume distribution f on the nodes rg."""
    r, n = number_distribution(rg, f)
    I, I0 = py_intensity(q, r, n, phi)
    return I / I0


def iterate(q, J, S, K, Om, rg, alpha, it):
    """Iterative method of [3] sect. 2.2 at a fixed alpha.

    f_plus^(1) is the solution for the measured curve; then for i = 1, 2, ...:
    S^(i) from f_plus^(i) (6), I_iter = I_src / S^(i) (7) and f_plus^(i+1) for I_iter.
    CHOICE: the errors of I_iter are S / S^(i) (the structure factor is a known divisor;
    it["errors"] = "sqrt" takes sqrt(I_iter) instead), and alpha is kept fixed. With average_every = m > 0, after every m iterations the mean of the
    last m solutions replaces the current one ([3] sect. 2.2, used there for phi > 0.3).
    Convergence is delta(f_plus^(i-1), f_plus^(i)) of [3](4) with the norm [3](5) = (29).
    """
    f = np.maximum(solve(K, J, S, Om, alpha)[0], 0.0)
    history, steps = [f], []
    for i in range(1, int(it["n_iter"]) + 1):
        sq = structure_factor(q, rg, f, it["phi"])
        j_it = J / sq                                                   # (7)
        s_it = np.sqrt(np.abs(j_it)) if it.get("errors") == "sqrt" else S / sq
        f_new = np.maximum(solve(K, j_it, s_it, Om, alpha)[0], 0.0)
        delta = float(norm(rg, f_new - f) / norm(rg, f))
        history.append(f_new)
        f = f_new
        averaged = bool(it.get("average_every")) and i % int(it["average_every"]) == 0
        if averaged:
            f = np.mean(history[-int(it["average_every"]):], axis=0)
        steps.append({"iteration": i, "delta": delta, "averaged": averaged})
        if it.get("tol") and delta < it["tol"] and not averaged:
            break
    return f, structure_factor(q, rg, f, it["phi"]), steps


# -------------------------------------------------------------------------------------------
# Preprocessing of measured curves, [3] sect. 3: constant A0 (8) and fractal factor (9)-(13)
# -------------------------------------------------------------------------------------------

def fractal_factor(q, D, xi, r0):
    """S_f(q, D, xi, r0) of [3](9) (volume fractal)."""
    return 1.0 + (D * special.gamma(D - 1.0) / ((q * r0) ** D * (1.0 + (q * xi) ** -2) ** ((D - 1.0) / 2.0))
                  * np.sin((D - 1.0) * np.arctan(q * xi)))


def preprocess(q, I, prep):
    """I''(q) of [3](13) and the fitted parameters.

    A0 is the slope of I q^4 against q^4 on (q1, q2), (8); then D, xi, r0, a, b minimize (12)
    on (q3, q4). CHOICE: least squares in log scale, start D = 2.5, xi = 1/q3, r0 = 0.1/q4.
    """
    sel = (q >= prep["q1"]) & (q <= prep["q2"])
    A0, A1 = np.polyfit(q[sel] ** 4, I[sel] * q[sel] ** 4, 1)
    I1 = I - A0                                                        # I'(q)
    sel = (q >= prep["q3"]) & (q <= prep["q4"]) & (I1 > 0)
    qs, ls = q[sel], np.log(I1[sel])

    def resid(p):
        D, lxi, lr0, a, b = p
        sf = fractal_factor(qs, D, math.exp(lxi), math.exp(lr0))
        return ls - (np.log(np.maximum(sf, 1e-300)) + a + b * qs ** 2)   # (12)

    p0 = [2.5, math.log(1.0 / prep["q3"]), math.log(0.1 / prep["q4"]), float(ls[-1]), 0.0]
    fit = optimize.least_squares(resid, p0, bounds=([1.01, -10, -10, -np.inf, -np.inf],
                                                    [3.0, 10, 10, np.inf, np.inf]))
    D, lxi, lr0, a, b = fit.x
    sf = fractal_factor(q, D, math.exp(lxi), math.exp(lr0))
    return I1 / sf, {"A0": float(A0), "D": float(D), "xi": math.exp(lxi), "r0": math.exp(lr0),
                     "a": float(a), "b": float(b)}


# -------------------------------------------------------------------------------------------
# Model data: [1](7), (30), (31); [3](1) with the intensity (A1)
# -------------------------------------------------------------------------------------------

def model_distribution(d):
    """Volume distribution f(Rg) of the model, a callable."""
    if d["distribution"] == "schulz_zimm":              # (30), C such that max f = 1
        n, beta = d["n"], d["beta"]
        c = (beta / n) ** n * math.exp(n)
        return lambda rg: c * rg ** n * np.exp(-beta * rg)
    if d["distribution"] == "gamma":                    # [3](1)
        k, th = d["k"], d["theta"]
        return lambda rg: rg ** (k - 1) * np.exp(-rg / th) / (th ** k * math.gamma(k))
    raise ValueError(d["distribution"])


def model_intensity(q, fdist, shape, eps, rg_hi=120.0, nodes=16):
    """I(q) of (7) with A = 1, composite Gauss-Legendre on (0, rg_hi]."""
    width = min(1.0, math.pi / (4.0 * float(np.max(q)) * float(dimension(shape, 1.0, eps))
                                 * max(1.0, eps)))
    edges = np.linspace(0.0, rg_hi, int(math.ceil(rg_hi / width)) + 1)
    x, w = gauss_legendre01(nodes)
    h = np.diff(edges)
    rg = (edges[:-1, None] + h[:, None] * x[None, :]).ravel()
    wr = (h[:, None] * w[None, :]).ravel() * fdist(rg) * volume(shape, rg, eps)
    I = np.empty(q.size)
    for j in range(q.size):
        I[j] = form_factor(shape, eps, q[j] * dimension(shape, rg, eps)) @ wr
    return I


def model_intensity_py(q, fdist, phi, rg_hi=120.0, m=40001):
    """I(q) of [3](A1) for the volume distribution f(Rg) of spheres (fine uniform grid)."""
    rg = np.linspace(1e-6, rg_hi, m)
    r, n = number_distribution(rg, fdist(rg))
    return py_intensity(q, r, n, phi)[0]


def load_data(d, path=None):
    """q, I, S and the true f(Rg) (callable) for a model, or None for measured data."""
    if d["kind"] == "file":
        path = path or d.get("path")
        if not path:
            raise SystemExit("this preset needs --data FILE")
        a = np.loadtxt(path, comments="#")
        q, I = a[:, 0], a[:, 1]
        if d.get("sigma", "auto") in ("auto", "file") and a.shape[1] > 2 and np.all(a[:, 2] > 0):
            S = a[:, 2]
        else:
            S = np.sqrt(np.abs(I))                      # (31): S_j = sqrt(I_j)
        return q, I, S, None
    q = np.linspace(d["q_min"], d["q_max"], int(d["N"]))
    fdist = model_distribution(d)
    if d["kind"] == "model":
        I = model_intensity(q, fdist, d["shape"], d["eps"])
    elif d["kind"] == "model_py":
        I = model_intensity_py(q, fdist, d["phi"])
    else:
        raise ValueError(d["kind"])
    S = np.sqrt(I)                                      # (31)
    if d.get("noise"):
        I = I + S * np.random.default_rng(int(d.get("seed", 1))).standard_normal(q.size)   # (31)
    return q, I, S, fdist


# -------------------------------------------------------------------------------------------
# Run a preset
# -------------------------------------------------------------------------------------------

def run(preset, data_path=None, out_dir=None, verbose=True):
    """Full calculation for a preset dictionary; returns a dict with everything computed."""
    m = preset["method"]
    q, J, S, fdist = load_data(preset["data"], data_path)
    # (7) with A = 1 gives the model f in the scale of K; the model with interference does not
    same_scale = preset["data"]["kind"] == "model"
    prep_info = None
    if preset.get("prep") and preset["prep"].get("q1") is not None:
        J, prep_info = preprocess(q, J, preset["prep"])
        S = np.sqrt(np.abs(J))
    rg = rg_grid(q, m["grid"])
    K = kernel(q, rg, m["shape"], m["eps"])
    Om = omega(rg)
    alphas = alpha_grid(m["alpha"])
    res = scan(K, J, S, Om, alphas, m["max_lost_digits"])
    crit = criteria(res, rg, J, S, m["errdev_k"], m.get("criteria_phi", "rms"))
    tot = total(crit, m["total"])
    i_reg, why = choose_region(res, m["region"])
    ok = res["reliable"] & np.isfinite(tot)
    i_tot = int(np.flatnonzero(ok)[np.argmax(tot[ok])]) if ok.any() else None
    out = {"q": q, "J": J, "S": S, "rg": rg, "K": K, "omega": Om, "scan": res, "criteria": crit,
           "total": tot, "i_region": i_reg, "region_reason": why, "i_total": i_tot,
           "prep": prep_info}
    summary = {"points": int(q.size), "nodes": int(rg.size), "rg_min": float(rg[0]),
               "rg_max": float(rg[-1]), "reliable_alpha": int(res["reliable"].sum()),
               "region": why, "prep": prep_info}
    for name, i in (("region", i_reg), ("total", i_tot)):
        if i is None:
            continue
        f, df, cnd, cov = solve(K, J, S, Om, alphas[i])
        s, ds, ds_full = specific_surface(rg, f, df, cov, m["shape"], m["eps"])
        item = {"alpha": float(alphas[i]), "phi": float(res["phi"][i]), "phi0": float(res["phi0"][i]),
                "S_ud": s, "dS_ud_37": ds, "dS_ud_full": ds_full, "TOTAL": float(tot[i])}
        if fdist is not None:                       # (32) against the model distribution
            item["delta_32"] = relative_difference(rg, fdist(rg), np.maximum(f, 0.0), same_scale)
        summary[f"alpha_{name}"] = item
        out[f"f_{name}"] = (f, df)
    if preset.get("iterate"):
        i = i_reg if i_reg is not None else i_tot
        alpha_it = preset["iterate"].get("alpha") or (alphas[i] if i is not None else None)
        if alpha_it is not None:
            f_it, sq, steps = iterate(q, J, S, K, Om, rg, alpha_it, preset["iterate"])
            out.update(f_iter=f_it, s_iter=sq, iter_steps=steps)
            summary["iterations"] = {"alpha": float(alpha_it), "steps": len(steps),
                                     "last_delta": steps[-1]["delta"] if steps else None}
            if fdist is not None:
                summary["iterations"]["delta_true"] = relative_difference(rg, fdist(rg), f_it, same_scale)
                f0 = np.maximum(solve(K, J, S, Om, alpha_it)[0], 0.0)
                summary["iterations"]["delta_true_before"] = relative_difference(rg, fdist(rg), f0, same_scale)
    out["summary"] = summary
    if out_dir:
        write_outputs(out, out_dir)
    if verbose:
        print(json.dumps(summary, indent=1, default=float))
    return out


def write_outputs(out, folder):
    os.makedirs(folder, exist_ok=True)
    res, crit = out["scan"], out["criteria"]
    cols = ["alpha", "phi", "phi0", "x", "cond", "reliable"]
    table = np.column_stack([res[c] for c in cols] + [crit[k] for k in CRITERIA] + [out["total"]])
    np.savetxt(os.path.join(folder, "alpha_scan.tsv"), table, delimiter="\t",
               header="\t".join(cols + list(CRITERIA) + ["TOTAL"]), fmt="%.10g")
    for name in ("region", "total"):
        if f"f_{name}" in out:
            f, df = out[f"f_{name}"]
            np.savetxt(os.path.join(folder, f"f_{name}.tsv"), np.c_[out["rg"], f, df], delimiter="\t",
                       header="Rg\tf\tdf", fmt="%.10g")
    if "f_iter" in out:
        np.savetxt(os.path.join(folder, "f_iterations.tsv"), np.c_[out["rg"], out["f_iter"]],
                   delimiter="\t", header="Rg\tf", fmt="%.10g")
        np.savetxt(os.path.join(folder, "structure_factor.tsv"), np.c_[out["q"], out["s_iter"]],
                   delimiter="\t", header="q\tS", fmt="%.10g")
    with open(os.path.join(folder, "summary.json"), "w") as fh:
        json.dump(out["summary"], fh, indent=1, default=float)


# -------------------------------------------------------------------------------------------
# Self-test of the form factors and command line
# -------------------------------------------------------------------------------------------

def selftest():
    """Compare form_factor with scipy.integrate.quad (adaptive, tight tolerances)."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for shape in SHAPES:
        for eps in (0.5, 1.0, 2.0):
            Qs = np.concatenate([[1e-3, 0.7, 3.0], rng.uniform(0, 60, 6)])
            if shape != "par":
                Qs = np.concatenate([Qs, rng.uniform(60, 300, 3)])
            got = form_factor(shape, eps, Qs)
            for Q, g in zip(Qs, got):
                ref = _form_factor_quad(shape, eps, Q)
                err = abs(g - ref) / max(abs(ref), 1e-300)
                worst = max(worst, err if ref > 1e-12 else 0.0)
                print(f"{shape} eps={eps:<4} Q={Q:8.3f} F={g:.12e} quad={ref:.12e} rel={err:.1e}")
    print("worst relative difference where F > 1e-12:", worst)


def _form_factor_quad(shape, eps, Q):
    kw = {"epsabs": 0.0, "epsrel": 1e-12, "limit": 5000}
    if shape == "ell":
        return integrate.quad(lambda x: sphere_amplitude(np.array([Q * math.sqrt(1 + x * x * (eps * eps - 1))]))[0] ** 2,
                              0, 1, **kw)[0]
    if shape == "cil":
        g = lambda x: (bessel_ratio(np.array([0.5 * Q * math.sqrt(1 - x * x)]))[0] ** 2       # noqa: E731
                       * sinc(np.array([0.5 * Q * eps * x]))[0] ** 2)
        return 4.0 * integrate.quad(g, 0, 1, **kw)[0]

    def inner(x):
        a = 0.5 * Q * math.sqrt(1 - x * x)
        return integrate.quad(lambda y: sinc(np.array([a * math.cos(y)]))[0] ** 2
                              * sinc(np.array([a * math.sin(y)]))[0] ** 2, 0, 0.5 * math.pi, **kw)[0]
    return 2.0 / math.pi * integrate.quad(lambda x: sinc(np.array([0.5 * Q * eps * x]))[0] ** 2 * inner(x),
                                          0, 1, **kw)[0]


def _set(d, key, value):
    *path, last = key.split(".")
    for p in path:
        d = d.setdefault(p, {})
    try:
        d[last] = json.loads(value)
    except json.JSONDecodeError:
        d[last] = value


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("preset", choices=sorted(PRESETS))
    r.add_argument("--data")
    r.add_argument("--out")
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    if args.cmd == "list":
        for name in sorted(PRESETS):
            print(f"{name:16s} {PRESETS[name]['about']}")
        return
    if args.cmd == "selftest":
        selftest()
        return
    preset = copy.deepcopy(PRESETS[args.preset])
    for kv in args.set:
        k, _, v = kv.partition("=")
        _set(preset, k, v)
    run(preset, args.data, args.out)


if __name__ == "__main__":
    main()
