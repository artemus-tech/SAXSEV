# -*- coding: utf-8 -*-
"""Ядро интегрального уравнения [КС2012, (7)–(8)].

    I(q_j) = int V(Rg) F(q_j*Rg*c(eps)) f(Rg) dRg  ~  sum_i K_ji f_i.

f(Rg) — функция распределения объёмов частиц по радиусу инерции, V — объём
частицы, F — её форм-фактор (shapes.py), c(eps) — размер частицы в единицах Rg.

Два способа (параметр quad, см. grids.py):
  "trap"   — K_ji = V(Rg_i) F(q_j*Rg_i*c) C_i, C_i — трапеции; так же строит ядро
             res_vfdf.restore_* в SAXSEV;
  "spline" — f между узлами — естественный кубический сплайн s(Rg) = sum_i f_i b_i(Rg), и
             K_ji = int b_i(Rg) V(Rg) F(q_j*Rg*c) dRg
             считается квадратурой Гаусса–Лежандра на каждом отрезке сетки. F осциллирует
             по Rg: на отрезке длины h при данном q набег фазы не больше omega*q*h, где
             omega = 2*c*max(1, eps) — верхняя оценка наибольшего поперечника частицы в
             единицах Rg (шар: диаметр 2c; цилиндр и параллелепипед: диагональ меньше 2c*max(1, eps)).
             Число точек на отрезке n = 8 + omega*q_max*h/2 (не больше 400); удвоение n меняет
             ядро не больше чем на 1e-8 от его наибольшего элемента (проверка — tests/kernel_convergence.py).
"""
import numpy as np

from .shapes import formfactor, qfactor, volume
from .grids import quad_weights, spline_basis, gauss_points, DEFAULT_QUAD

N_MIN, N_MAX = 8, 400


def gauss_counts(q, rg, shape, eps, scale=1.0):
    """Число точек Гаусса на каждом отрезке сетки для ядра "spline"."""
    omega = 2.0 * qfactor(shape, eps) * max(1.0, float(eps))
    h = np.diff(np.asarray(rg, dtype=float))
    n = np.ceil(scale * (N_MIN + 0.5 * omega * float(np.max(q)) * h))
    return np.clip(n, N_MIN, N_MAX).astype(int)


def kernel(q, rg, shape, eps, quad=DEFAULT_QUAD, table=True, n_scale=1.0):
    """Матрица K размера N x M: N значений q, M узлов сетки Rg."""
    q = np.asarray(q, dtype=float)
    rg = np.asarray(rg, dtype=float)
    c = qfactor(shape, eps)
    if quad == "spline":
        t, w, _ = gauss_points(rg, gauss_counts(q, rg, shape, eps, n_scale))
        B = spline_basis(rg)(t)                                    # (точки) x M
        out = np.empty((q.size, rg.size))
        rows = max(1, int(2.0e6 // max(1, t.size)))                # не держать в памяти больше ~16 МБ
        vw = volume(shape, t, eps) * w
        for j0 in range(0, q.size, rows):
            F = formfactor(shape, eps, q[j0:j0 + rows, None] * t[None, :] * c, table=table)
            out[j0:j0 + rows] = (F * vw[None, :]) @ B
        return out
    Q = q[:, None] * rg[None, :] * c
    F = formfactor(shape, eps, Q, table=table)
    return F * volume(shape, rg, eps)[None, :] * quad_weights(rg, quad)[None, :]


def model_intensity(q, rg, f, shape, eps, quad=DEFAULT_QUAD, table=True):
    """Интенсивность (7) от распределения f, заданного в узлах rg (без шума)."""
    return kernel(q, rg, shape, eps, quad=quad, table=table) @ np.asarray(f, dtype=float)
