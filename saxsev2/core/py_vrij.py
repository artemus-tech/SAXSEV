# -*- coding: utf-8 -*-
"""Интенсивность рассеяния смесью твёрдых шаров в приближении Перкуса–Йевика
с учётом интерференции [КС2022, приложение (A1)–(A18)]; формулы те же, что в
sp_vrija_no_volumeComplex_2N200723.py SAXSEV (решение Врия, J. Chem. Phys. 1979).

Обозначения модуля: R — радиус шара, n(R) — числовое распределение радиусов
(нормировка любая), phi — объёмная доля шаров, d = 2R — диаметр.

Связь с функцией распределения объёмов по радиусу инерции f(Rg), которую
даёт метод статистической регуляризации (как res_vfdf.__estimate):
    R = Rg*sqrt(5/3),   n(R) ~ f(Rg) / V(R) * dRg/dR = f(Rg) / V(R) * sqrt(3/5).
"""
import numpy as np

from .shapes import amp_sphere
from .grids import quad_weights
from . import log as _log

LOG = _log.get("py_vrij")

SQRT53 = np.sqrt(5.0 / 3.0)


def number_distribution(rg, f, quad="trap"):
    """(R, n(R), веса по R) из f(Rg); n нормировано: sum w n = 1."""
    rg = np.asarray(rg, dtype=float)
    f = np.clip(np.asarray(f, dtype=float), 0.0, None)
    R = rg * SQRT53
    V = 4.0 / 3.0 * np.pi * R ** 3
    n = f / V / SQRT53
    w = quad_weights(R, quad)
    s = np.sum(w * n)
    if s <= 0:
        raise ValueError("распределение тождественно равно нулю")
    return R, n / s, w


def py_intensity(q, R, n, phi, w=None):
    """(I_PY, I_0): интенсивность с интерференцией и без неё, в одной нормировке.

    I_0 — интенсивность тех же шаров без интерференции (предел phi -> 0 при той же
    числовой концентрации), поэтому структурный фактор S = I_PY / I_0 -> 1 при
    больших q без дополнительной нормировки.
    """
    q = np.asarray(q, dtype=float)
    R = np.asarray(R, dtype=float)
    n = np.asarray(n, dtype=float)
    if w is None:
        w = quad_weights(R, "trap")
    n = n / np.sum(w * n)
    V = 4.0 / 3.0 * np.pi * R ** 3                       # (A16)
    Vm = np.sum(w * V * n)                               # (A18)
    pref = np.pi / 6.0 * float(phi) / Vm                 # (A17)
    d = 2.0 * R

    def avg(g):
        return pref * (g * n) @ w

    xi2 = avg(d ** 2)
    xi3 = avg(d ** 3)
    X = q[:, None] * R[None, :]
    Phi = amp_sphere(X)
    Psi = np.sinc(X / np.pi)
    E = np.exp(1j * X)
    F11 = 1 - xi3 + avg(d ** 3 * E * Phi)
    F12 = avg(d ** 4 * E * Phi)
    F21 = 0.5 * (1 - xi3) * 1j * q - 3 * xi2 + 3 * avg(d ** 2 * E * Psi)
    F22 = 1 - xi3 + 3 * avg(d ** 3 * E * Psi)
    VPE = avg(V * Phi * E)
    dVPE = avg(d * V * Phi * E)
    T1 = F11 * F22 - F12 * F21
    T2 = F21 * dVPE - F22 * VPE
    T3 = F12 * VPE - F11 * dVPE
    C1 = avg(V ** 2 * Phi ** 2) * np.abs(T1) ** 2
    C2 = avg(d ** 6 * Phi ** 2) * np.abs(T2) ** 2
    C3 = 9 * avg(d ** 4 * Psi ** 2) * np.abs(T3) ** 2
    C4 = 2 * avg(V * d ** 3 * Phi ** 2) * np.real(T1 * np.conj(T2))
    C5 = 6 * avg(V * d ** 2 * Phi * Psi) * np.real(T1 * np.conj(T3))
    C6 = 6 * avg(d ** 5 * Phi * Psi) * np.real(T2 * np.conj(T3))
    I = 6.0 * (C1 + C2 + C3 + C4 + C5 + C6) / (np.pi * np.abs(T1) ** 2)    # (A1)
    I0 = 6.0 / np.pi * avg(V ** 2 * Phi ** 2)
    return np.real(I), I0


def structure_factor(q, rg, f, phi, quad="trap", norm="paper"):
    """S(q) = I_PY/I_0 для распределения f(Rg) [КС2022, (6)].

    norm="paper": как в статье (обе интенсивности в одной нормировке);
    norm="tail5": как в fbrowser.calc_strfactor_and_reduce_intensity_from_vfdf —
                  дополнительно делится на среднее по пяти последним точкам q.
    Неположительные значения S заменяются единицей (как в старой программе).
    """
    R, n, w = number_distribution(rg, f, quad)
    I, I0 = py_intensity(q, R, n, phi, w)
    S = I / I0
    if norm == "tail5":
        S = S / np.mean(S[-5:])
    elif norm != "paper":
        raise ValueError("norm должен быть 'paper' или 'tail5'")
    bad = ~(S > 0)                                     # S <= 0 или нечисло
    if np.any(bad):
        _log.limited(LOG, "S<=0", "структурный фактор: S <= 0 или не число в %d точках (q = %s нм^-1, phi = %g) — "
                     "заменено единицей, как в SAXSEV 2.x. СПОРНО: в этих точках интерференция просто не учитывается; "
                     "обычно причина — странное f (несколько узлов, резкие пики) на ранних шагах итераций",
                     int(np.count_nonzero(bad)), _log.fmt_range(np.asarray(q, dtype=float)[bad]), phi)
    S = np.where(bad, 1.0, S)
    return S
