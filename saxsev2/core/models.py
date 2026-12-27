# -*- coding: utf-8 -*-
"""Модельные распределения и модельная интенсивность для проверки и демо.

Основное — распределение Шульца–Зимма [КС2012, (30)]:
    f(Rg) = C * Rg^n * exp(-beta*Rg),  n = 5, beta = 0.4 нм^-1,
C выбрано так, что максимум (при Rg = n/beta = 12.5 нм) равен 1.
Шум — как (31): J_j = I_j + S_j x_j, S_j = k*sqrt(I_j), x_j ~ N(0, 1);
в статье k = 1.
"""
import numpy as np

from .shapes import formfactor, qfactor, volume, gauss01
from .py_vrij import number_distribution, py_intensity


def schulz_zimm(rg, n=5.0, beta=0.4):
    """f(Rg) = C Rg^n exp(-beta Rg), максимум = 1."""
    rg = np.asarray(rg, dtype=float)
    n = float(n)
    beta = float(beta)
    peak = n / beta
    return np.exp(n * np.log(np.maximum(rg, 1e-300) / peak) - beta * (rg - peak))


def lognormal(rg, rg0=12.5, s=0.3):
    """Логнормальное распределение с модой rg0 и шириной s (в ln Rg), максимум = 1."""
    rg = np.asarray(rg, dtype=float)
    mu = np.log(rg0) + s ** 2
    val = np.exp(-(np.log(np.maximum(rg, 1e-300)) - mu) ** 2 / (2 * s ** 2)) / rg
    peak = np.exp(-(np.log(rg0) - mu) ** 2 / (2 * s ** 2)) / rg0
    return val / peak


# Набор распределений для проверки автовыбора; все — функции от Rg (нм).
MODELS = {
    "sz2012": ("Шульц–Зимм n=5, beta=0.4 (статья 2012)", lambda r: schulz_zimm(r, 5.0, 0.4)),
    "narrow": ("узкое: Шульц–Зимм n=20, beta=1.6", lambda r: schulz_zimm(r, 20.0, 1.6)),
    "wide": ("широкое: Шульц–Зимм n=2, beta=0.16", lambda r: schulz_zimm(r, 2.0, 0.16)),
    "bimodal": ("двугорбое: 6 нм и 20 нм",
                lambda r: 0.6 * schulz_zimm(r, 12.0, 2.0) + schulz_zimm(r, 16.0, 0.8)),
}


def intensity_exact(q, fdist, shape, eps, rg_lo=0.05, rg_hi=200.0, n_panels=400, order=16, phi=0.0):
    """Интенсивность (7) от распределения fdist(Rg) точным интегрированием по Rg.

    Интеграл по [rg_lo, rg_hi] берётся составной квадратурой Гаусса–Лежандра
    (n_panels отрезков, равномерных по ln Rg, по order узлов). При phi > 0 (только
    для шаров: shape='ell', eps=1) — интенсивность с интерференцией по Перкусу–Йевику.
    """
    q = np.asarray(q, dtype=float)
    edges = np.exp(np.linspace(np.log(rg_lo), np.log(rg_hi), n_panels + 1))
    x, w = gauss01(order)
    rg = (edges[:-1, None] + (edges[1:] - edges[:-1])[:, None] * x[None, :]).ravel()
    wr = ((edges[1:] - edges[:-1])[:, None] * w[None, :]).ravel()
    f = np.asarray(fdist(rg), dtype=float)
    if phi and phi > 0:
        if shape != "ell" or float(eps) != 1.0:
            raise ValueError("интерференция (Перкус–Йевик) — только для шаров: эллипсоид с eps = 1")
        R = rg * np.sqrt(5.0 / 3.0)
        n = np.clip(f, 0, None) / (4.0 / 3.0 * np.pi * R ** 3) / np.sqrt(5.0 / 3.0)
        wR = wr * np.sqrt(5.0 / 3.0)
        I_py, I0 = py_intensity(q, R, n, phi, wR)
        I_dilute = (formfactor(shape, eps, q[:, None] * rg[None, :] * qfactor(shape, eps)) *
                    volume(shape, rg, eps)[None, :]) @ (wr * f)
        # та же частица без интерференции, умноженная на структурный фактор S = I_PY/I_0
        return I_dilute * (I_py / I0)
    F = formfactor(shape, eps, q[:, None] * rg[None, :] * qfactor(shape, eps))
    return (F * volume(shape, rg, eps)[None, :]) @ (wr * f)


def add_noise(I, k=1.0, seed=0):
    """(J, S): шум (31) с S_j = k*sqrt(I_j)."""
    I = np.asarray(I, dtype=float)
    S = float(k) * np.sqrt(np.abs(I))
    rng = np.random.RandomState(int(seed))
    return I + S * rng.standard_normal(I.size), S


def q_grid_2012(n=100):
    """q от 0.02 до 2 нм^-1 [КС2012, раздел 5]."""
    return np.linspace(0.02, 2.0, int(n))
