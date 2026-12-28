# -*- coding: utf-8 -*-
"""Точка перегиба квадратичной формы X(alpha) [КС2012, раздел 4; Гл1977, с. 417].

Правило Глаттера (метод точки перегиба): строится log X против log alpha;
оптимальное alpha — точка перегиба этой кривой, т.е. точка, где модуль первой
производной d log X / d log alpha минимален (кривая самая пологая). Ищется она
рядом с началом резкого роста оценочной функции Phi(alpha) (у Глаттера — средней
невязки), где Phi ~ 1.

Как это сделано здесь:
1. s(alpha) = d log10 X / d log10 alpha — производная по сетке alpha (центральные
   разности; X(alpha) — гладкая функция, сглаживание не нужно).
2. Кандидаты — локальные минимумы |s|. Чёткость кандидата — насколько кривая
   в нём положе, чем по бокам: clarity = p / min(L, R), где L и R — наибольшие
   |s| слева и справа до ближайшего более глубокого минимума, а p = min(L, R) - |s|
   («глубина» минимума). clarity = 1 — идеальная полка между крутыми участками,
   clarity около 0 — перегиб едва заметен.
3. Начало резкого роста Phi — первое alpha, где d log10 Phi / d log10 alpha
   превышает rise_slope (по умолчанию 0.5: Phi растёт втрое на декаду alpha).
4. Выбирается кандидат с наибольшим alpha не правее начала роста Phi (ближайший
   к нему слева); если таких нет — ближайший к началу роста.
5. Если минимумов |s| нет совсем («плечо» без перегиба), берётся точка левее начала
   роста Phi, где вторая производная по модулю ближе всего к нулю; тип такой точки —
   "shoulder", её чёткость 0, и программа предупреждает, что перегиб не выражен.
"""
import numpy as np
from scipy.signal import find_peaks, peak_prominences

_TINY = 1e-300


class Inflection(object):
    """Результат поиска перегиба."""

    def __init__(self, index, log_alpha, kind, clarity, slope, rise_index, candidates):
        self.index = int(index)                 # индекс ближайшего alpha на сетке
        self.log_alpha = float(log_alpha)       # уточнённое положение (параболой по |s|)
        self.alpha = 10.0 ** self.log_alpha
        self.kind = kind                        # "inflection" или "shoulder"
        self.clarity = float(clarity)
        self.slope = float(slope)               # d log X / d log alpha в точке
        self.rise_index = int(rise_index)       # индекс начала резкого роста Phi
        self.candidates = candidates            # [(index, clarity, |s|), ...]

    def __repr__(self):
        return "Inflection(alpha=%.3g, kind=%s, clarity=%.3f)" % (self.alpha, self.kind, self.clarity)


def log_derivatives(alphas, y):
    """(x, ly, s, c): x = log10 alpha, ly = log10 y, s = d ly/dx, c = d^2 ly/dx^2."""
    x = np.log10(np.asarray(alphas, dtype=float))
    ly = np.log10(np.maximum(np.asarray(y, dtype=float), _TINY))
    s = np.gradient(ly, x)
    c = np.gradient(s, x)
    return x, ly, s, c


def rise_index(alphas, phi, rise_slope=0.5):
    """Индекс начала резкого роста Phi(alpha)."""
    x, lp, sp, _ = log_derivatives(alphas, phi)
    above = np.nonzero(sp >= rise_slope)[0]
    if above.size == 0:
        return len(x) - 1
    # первый участок, где рост держится хотя бы две точки подряд
    for i in above:
        if i + 1 < len(x) and sp[i + 1] >= rise_slope:
            return int(i)
    return int(above[0])


def find_inflection(alphas, X, phi, rise_slope=0.5, min_clarity=0.0, shoulder_window=2.0):
    """Точка перегиба log X(log alpha) по Глаттеру (см. описание модуля)."""
    alphas = np.asarray(alphas, dtype=float)
    x, ly, s, c = log_derivatives(alphas, X)
    a = np.abs(s)
    k_rise = rise_index(alphas, phi, rise_slope)

    idx, _ = find_peaks(-a)
    cands = []
    Xa = np.asarray(X, dtype=float)
    reliable = Xa > np.nanmax(Xa) * 1e-13
    if idx.size:
        prom = peak_prominences(-a, idx)[0]
        for i, p in zip(idx, prom):
            if not reliable[i]:
                continue
            base = a[i] + p
            clarity = p / base if base > 0 else 0.0
            if clarity >= min_clarity:
                cands.append((int(i), float(clarity), float(a[i])))

    if cands:
        left = [cnd for cnd in cands if cnd[0] <= k_rise]
        if left:
            best = max(left, key=lambda cnd: cnd[0])
        else:
            best = min(cands, key=lambda cnd: abs(cnd[0] - k_rise))
        i = best[0]
        xr = x[i]
        if 0 < i < len(x) - 1:
            den = a[i + 1] - 2.0 * a[i] + a[i - 1]
            if den > 0:
                shift = 0.5 * (a[i - 1] - a[i + 1]) / den
                xr = x[i] + float(np.clip(shift, -1.0, 1.0)) * 0.5 * (x[i + 1] - x[i - 1])
        return Inflection(i, xr, "inflection", best[1], s[i], k_rise, cands)

    # перегиба нет: «плечо» — минимум |c| левее начала роста Phi
    dx = np.median(np.diff(x))
    lo = max(0, k_rise - int(round(shoulder_window / dx)))
    seg = np.arange(lo, k_rise + 1)
    i = int(seg[np.argmin(np.abs(c[seg]))])
    return Inflection(i, x[i], "shoulder", 0.0, s[i], k_rise, [])
