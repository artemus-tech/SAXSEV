# -*- coding: utf-8 -*-
"""Удельная поверхность [КС2012, (35)–(37), табл. 3].

    S/V = K(eps) * int f(Rg)/Rg dRg / int f(Rg) dRg                         (36)

K(eps) — коэффициент формы из табл. 3 (те же выражения, что в surface_area.py
SAXSEV). Распределение — f_+ (отрицательные значения f заменены нулями): и S/V,
и её погрешность считаются по нему.

Погрешность (37) — распространение неопределённостей Delta f_i (23), формулы —
в specific_surface. Сумма идёт по всем узлам i = 1..M, производная в узлах с
f_i <= 0 равна нулю (там f_+ = 0). В surface_area.py было три ошибки: не было
множителя K(eps), сумма шла с i = 2 и вес C_M последнего узла был равен нулю
(cast.custom_trapezoid_coef).

Единицы: если Rg в нм, то S/V в нм^-1; умножение на 1000 даёт м^2/см^3.
"""
import numpy as np

from .grids import quad_weights


def k_surface(shape, eps):
    """K(eps) из табл. 3 [КС2012]."""
    eps = float(eps)
    if shape == "ell":
        if eps == 1.0:
            return 3.0 * np.sqrt(3.0 / 5.0)
        base = 2.0 * eps * np.sqrt(5.0 / (2.0 + eps ** 2))
        if eps < 1.0:
            e = np.sqrt(1.0 - eps ** 2)
            return 3.0 * (1.0 + eps ** 2 / e * np.log((1.0 + e) / eps)) / base
        e = np.sqrt(eps ** 2 - 1.0)
        return 3.0 * (1.0 + eps ** 2 / e * np.arcsin(e / eps)) / base
    if shape == "cil":
        return 2.0 * (2.0 * eps + 1.0) / (eps * np.sqrt(24.0 / (3.0 + 2.0 * eps ** 2)))
    if shape == "par":
        return 2.0 * (2.0 * eps + 1.0) / (eps * np.sqrt(12.0 / (2.0 + eps ** 2)))
    raise ValueError(shape)


def specific_surface(rg, fpos, df, shape, eps, quad="spline"):
    """(S/V, Delta(S/V)) в единицах 1/[Rg]; fpos = f_+, df = Delta f.

    Всё считается по f_+ — распределению, в котором отрицательные значения f заменены нулями:
        V~ = sum_i W_i f+_i,   S~ = sum_i W'_i f+_i,   S/V = K S~/V~,
    W_i и W'_i — коэффициенты интегралов int f dRg и int f/Rg dRg выбранным способом
    (трапеции: W_i = C_i, W'_i = C_i/Rg_i; сплайн — см. grids.py).
    Погрешность (37) — распространение Delta f_i:
        Delta(S/V) = sqrt( sum_i [ d(S/V)/df_i * Delta f_i ]^2 ),
        d(S/V)/df_i = K (W'_i V~ - S~ W_i) / V~^2  там, где f_i > 0,
        d(S/V)/df_i = 0                            там, где f_i <= 0:
    в этих узлах f_+ = 0 и малое изменение f_i её не меняет."""
    rg = np.asarray(rg, dtype=float)
    fpos = np.asarray(fpos, dtype=float)
    df = np.asarray(df, dtype=float)
    W0 = quad_weights(rg, quad)
    W1 = quad_weights(rg, quad, g=lambda t: 1.0 / t)
    K = k_surface(shape, eps)
    V = np.sum(W0 * fpos)
    S = np.sum(W1 * fpos)
    if V <= 0:
        return np.nan, np.nan
    sv = K * S / V
    grad = K * (W1 * V - S * W0) / V ** 2 * (fpos > 0)
    dsv = np.sqrt(np.sum((grad * df) ** 2))
    return sv, dsv
