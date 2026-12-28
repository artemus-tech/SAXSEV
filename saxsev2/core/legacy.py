# -*- coding: utf-8 -*-
"""Расчёты «как в старой программе» — только для сравнения со SAXSEV 2.x.

Здесь дословно повторены формулы и способы интегрирования старых модулей:
  single_body.py      — форм-факторы через scipy quad / dblquad (у параллелепипеда
                        допуск epsabs = 1.49e-3);
  res_vfdf.py         — ядро restore_ell / restore_cil / restore_par;
  surface_area.py     — S/V и её погрешность (с ошибками: нет множителя K(eps),
                        пропущен первый узел, вес последнего узла равен нулю);
  percept_criteria.py — IMPMIN из корней среднего квадрата с делителем N-1 и
                        sigma = sqrt|I|.
Новые расчёты этим модулем не пользуются.
"""
import numpy as np
import scipy.special as sps
from scipy.integrate import quad, dblquad


# ---------------------------------------------------------------- single_body.py

def _ell_value(q, c1f, c2):
    c1 = q * c1f
    return quad(lambda x: 9 * ((np.sin(c1 * (1 + c2 * x ** 2) ** 0.5) - c1 * (1 + c2 * x ** 2) ** 0.5 *
                                np.cos(c1 * (1 + c2 * x ** 2) ** 0.5)) / (c1 * (1 + c2 * x ** 2) ** 0.5) ** 3) ** 2,
                0, 1)


def _cil_value(q, k1, k2):
    c1 = q * k1
    c2 = q * k2
    return quad(lambda x: 4 * (sps.j1(c1 * (1 - x ** 2) ** 0.5) / (c1 * (1 - x ** 2) ** 0.5) *
                               np.sin(c2 * x) / (c2 * x)) ** 2, 0, 1)


def _par_value(q, k1, k2, k3, c4):
    c1 = q * k1
    c2 = q * k2
    c3 = q * k3
    return dblquad(lambda x, y: c4 * (np.sin(c1 * x) *
                                      np.sin(c2 * (1 - x ** 2) ** 0.5 * np.sin(y)) *
                                      np.sin(c3 * (1 - x ** 2) ** 0.5 * np.cos(y)) /
                                      (c1 * c2 * c3 * x * (1 - x ** 2) * np.sin(y) * np.cos(y))) ** 2,
                   0, 0.5 * np.pi, lambda x: 0, lambda x: 1, epsabs=1.49e-03)


def formfactor_legacy(shape, eps, q, rg):
    """F(q) для одного Rg, как SingleBody.get_scat_intens_from_* (значения без оценок ошибки)."""
    eps = float(eps)
    rg = float(rg)
    q = np.asarray(q, dtype=float)
    if shape == "ell":
        c1f = rg * (5 / (2.0 + eps ** 2)) ** 0.5
        c2 = eps ** 2 - 1
        return np.array([_ell_value(qq, c1f, c2)[0] for qq in q])
    if shape == "cil":
        k1 = (rg * (24 / (3.0 + 2 * eps ** 2)) ** 0.5) / 2
        k2 = k1 * eps
        return np.array([_cil_value(qq, k1, k2)[0] for qq in q])
    if shape == "par":
        k1 = 0.5 * rg * (12 / (2.0 + eps ** 2)) ** 0.5 * eps
        k2 = 0.5 * rg * (12 / (2.0 + eps ** 2)) ** 0.5
        k3 = 0.5 * rg * (12 / (2.0 + eps ** 2)) ** 0.5
        c4 = 2.0 / np.pi
        return np.array([_par_value(qq, k1, k2, k3, c4)[0] for qq in q])
    raise ValueError(shape)


# ---------------------------------------------------------------- res_vfdf.py

def coef_eval(rg):
    """res_vfdf.__coef_eval: трапеции по Rg (верные)."""
    n = len(rg)
    coef = [0.5 * (rg[1] - rg[0])]
    for j in range(1, n - 1):
        coef.append(0.5 * (rg[j + 1] - rg[j - 1]))
    coef.append(0.5 * (rg[n - 1] - rg[n - 2]))
    return np.array(coef)


def kernel_legacy(q, rg, shape, eps):
    """Ядро restore_ell / restore_cil / restore_par (N x M)."""
    eps = float(eps)
    rg = np.asarray(rg, dtype=float)
    if shape == "ell":
        vcoef = 4 * np.pi / 3.0 * (5.0 / (2.0 + eps ** 2)) ** 1.5
    elif shape == "cil":
        vcoef = np.pi / 4.0 * (24.0 / (3.0 + 2 * eps ** 2)) ** 1.5
    elif shape == "par":
        vcoef = (12.0 / (2.0 + eps ** 2)) ** 1.5
    else:
        raise ValueError(shape)
    cols = [eps * (vcoef * r ** 3 * formfactor_legacy(shape, eps, q, r)) for r in rg]
    K = np.array(cols).T
    coef = coef_eval(rg)
    for i in range(len(coef)):
        K[:, i] = coef[i] * K[:, i]
    return K


def gen_hessian(x, vect_coef):
    """cast.gen_hessian: Omega = D1 * D2, D — вторые разности на неравном шаге."""
    x = np.asarray(x, dtype=float)
    dx = np.diff(x)
    mcol = len(x)
    nrow = len(dx) - 1
    D = np.zeros((nrow, mcol))
    for k in range(nrow):
        D[k, k] = 2.0 / (dx[k] ** 2 + dx[k] * dx[k + 1])
        D[k, k + 1] = -2.0 / (dx[k] * dx[k + 1])
        D[k, k + 2] = 2.0 / (dx[k + 1] ** 2 + dx[k + 1] * dx[k])
    D2 = D * np.asarray(vect_coef, dtype=float)[:, None]
    return D.T @ D2


def d_coef_eval(rg):
    """res_vfdf.__d_coef_eval: трапеции по внутренним узлам."""
    n = len(rg)
    coef = [0.5 * (rg[2] - rg[1])]
    for j in range(2, n - 2):
        coef.append(0.5 * (rg[j + 1] - rg[j - 1]))
    coef.append(0.5 * (rg[n - 2] - rg[n - 3]))
    return np.array(coef)


def estimate_legacy(K, J, sigma, Om, alpha):
    """res_vfdf.__estimate без записи файлов: [alpha, Phi, Phi_plus, X, positivity], f, df."""
    S = np.diag(1.0 / np.asarray(sigma, dtype=float) ** 2)
    B = K.T @ S @ K
    A_inv = np.linalg.inv(B + alpha * Om)
    f = A_inv @ K.T @ S @ np.asarray(J, dtype=float)
    fpos = f.clip(min=0)
    positivity = 1 - np.linalg.norm(fpos) / np.linalg.norm(f)
    df = np.sqrt(np.diag(A_inv))
    n = len(J)
    fi = np.sum(((J - K @ f) / sigma) ** 2) / n
    fi0 = np.sum(((J - K @ fpos) / sigma) ** 2) / n
    sqd = f @ Om @ f
    return [alpha, fi, fi0, sqd, positivity], f, df


# ---------------------------------------------------------------- percept_criteria.py

def impmin_legacy(J, I_f, I_fpos):
    """IMPMIN старой программы: (n+ - n)/n, n = sqrt(sum((J-I)/sqrt|J|)^2/(N-1))."""
    J = np.asarray(J, dtype=float)
    amb = np.sqrt(np.abs(J))
    n0 = np.sqrt(np.sum(((J - I_f) / amb) ** 2) / float(len(J) - 1))
    n1 = np.sqrt(np.sum(((J - I_fpos) / amb) ** 2) / float(len(J) - 1))
    return (n1 - n0) / n0


# ---------------------------------------------------------------- surface_area.py, cast.py

def custom_trapezoid_coef_legacy(args):
    """cast.custom_trapezoid_coef с ошибкой: вес последнего узла равен нулю."""
    args = np.asarray(args, dtype=float)
    n = args.shape[0]
    a = min(args)
    b = max(args)
    C = np.zeros((n,))
    C[0] = 0.5 * (args[1] - a)
    for i in range(1, n - 1):
        C[i] = (args[i + 1] - args[i - 1]) * 0.5
    C[n - 1] = 0.5 * (b - args[n - 1])
    return C


def surface_legacy(rg, fpos, df, shape, eps):
    """Surface.ell / cil / par: (S/V по трапециям, погрешность как в старой программе)."""
    from .surface import k_surface
    rg = np.asarray(rg, dtype=float)
    fpos = np.asarray(fpos, dtype=float)
    df = np.asarray(df, dtype=float)
    trap = lambda y: np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(rg))
    sv = k_surface(shape, eps) * trap(fpos / rg) / trap(fpos)
    C = custom_trapezoid_coef_legacy(rg)
    n = rg.shape[0]
    S = C[0] * fpos[0] / rg[0] + C[n - 1] * fpos[n - 1] / rg[n - 1] + np.sum(C[1:n - 1] * fpos[1:n - 1] / rg[1:n - 1])
    V = C[0] * fpos[0] + C[n - 1] * fpos[n - 1] + np.sum(C[1:n - 1] * fpos[1:n - 1])
    amb = np.sqrt(np.sum((df[1:] * C[1:] / V * (1 / rg[1:] - S / V)) ** 2))
    return sv, amb
