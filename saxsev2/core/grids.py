# -*- coding: utf-8 -*-
"""Сетки по радиусу инерции и интегрирование по Rg [КС2012, (8)–(9)].

Распределение f известно в узлах Rg_1 < ... < Rg_M. Интегралы по Rg (в ядре (8),
в норме (29), в удельной поверхности (36) и её погрешности (37)) считаются одним
из двух способов — параметр quad (в настройках: [quadrature] method):

  "spline" (по умолчанию) — между узлами f — естественный кубический сплайн
      через значения f_i (вторая производная на концах равна нулю: это самая
      гладкая кривая через узлы в смысле интеграла (f'')^2, того же, что
      ограничивает регуляризация). Сплайн линейно зависит от f_i:
          s(Rg) = sum_i f_i * b_i(Rg),
      где b_i — «базисный» сплайн узла i (сплайн через 1 в узле i и 0 в остальных).
      Поэтому любой интеграл int s(Rg) g(Rg) dRg = sum_i f_i * int b_i(Rg) g(Rg) dRg;
      коэффициенты считаются квадратурой Гаусса–Лежандра на каждом отрезке
      [Rg_k, Rg_{k+1}] с таким числом точек, чтобы g успевал меняться между ними
      (для ядра g = V*F осциллирует, см. kernel.py).
  "trap" — трапеции по Rg, как res_vfdf.__coef_eval и исправленный
      cast.custom_trapezoid_coef: C_1 = (Rg_2 - Rg_1)/2, C_i = (Rg_{i+1} - Rg_{i-1})/2,
      C_M = (Rg_M - Rg_{M-1})/2 (в старом коде C_M было 0 — ошибка в ΔS/V).

Сравнение на модельных данных статьи 2012 года (tests/quadrature_compare.py):
ошибка модельной интенсивности от замены интеграла суммой у сплайна в типичной точке
в сотни раз меньше, чем у трапеций.
Для сравнения в тестах остались ещё два способа с весами в узлах ("trap_ln" —
трапеции по ln Rg, "simpson" — Симпсон на неравном шаге); в настройки они не вынесены.
"""
import numpy as np
from scipy.interpolate import CubicSpline

QUAD_METHODS = ("spline", "trap")
QUAD_NAMES = {
    "spline": "кубический сплайн (точный интеграл)",
    "trap": "трапеции",
}
DEFAULT_QUAD = "spline"

GRID_KINDS = ("log", "lin", "pow")


def make_grid(rg_min, rg_max, m, kind="log", p=1.0):
    """Сетка из m узлов на [rg_min, rg_max].

    kind="log": равномерно логарифмическая (узлы гуще у малых Rg);
    kind="lin": равномерная;
    kind="pow": Rg = rg_min + (rg_max - rg_min) * t^p, t равномерно на [0, 1];
                p > 1 — узлы гуще у малых Rg, p < 1 — у больших.
    """
    rg_min = float(rg_min)
    rg_max = float(rg_max)
    m = int(m)
    if not (0.0 < rg_min < rg_max):
        raise ValueError("нужно 0 < Rg_min < Rg_max")
    if m < 5:
        raise ValueError("в сетке должно быть не меньше 5 узлов")
    t = np.linspace(0.0, 1.0, m)
    if kind == "log":
        g = rg_min * (rg_max / rg_min) ** t
    elif kind == "lin":
        g = rg_min + (rg_max - rg_min) * t
    elif kind == "pow":
        g = rg_min + (rg_max - rg_min) * t ** float(p)
    else:
        raise ValueError("неизвестный вид сетки: %r" % (kind,))
    g[0] = rg_min
    g[-1] = rg_max
    return g


def grid_label(kind, p=None, m=None):
    """Короткое имя сетки для таблиц и графиков."""
    if kind == "pow":
        s = "степень p=%g" % p
    else:
        s = {"log": "логарифм.", "lin": "равномерная"}.get(kind, kind)
    return s if m is None else "%s, M=%d" % (s, m)


def trap_weights(x):
    """Трапеции по x: C_1 = (x_2-x_1)/2, C_i = (x_{i+1}-x_{i-1})/2, C_M = (x_M-x_{M-1})/2."""
    x = np.asarray(x, dtype=float)
    c = np.empty_like(x)
    c[0] = 0.5 * (x[1] - x[0])
    c[-1] = 0.5 * (x[-1] - x[-2])
    c[1:-1] = 0.5 * (x[2:] - x[:-2])
    return c


def simpson_weights(x):
    """Симпсон для неравного шага: точен для многочленов до 2-й степени на каждой паре отрезков."""
    x = np.asarray(x, dtype=float)
    n = x.size
    w = np.zeros(n)
    nint = n - 1
    last = nint if nint % 2 == 0 else nint - 1   # число отрезков, покрытых парами
    for i in range(0, last, 2):
        h0 = x[i + 1] - x[i]
        h1 = x[i + 2] - x[i + 1]
        s = h0 + h1
        w[i] += s / 6.0 * (2.0 - h1 / h0)
        w[i + 1] += s ** 3 / (6.0 * h0 * h1)
        w[i + 2] += s / 6.0 * (2.0 - h0 / h1)
    if last < nint:
        # последний отрезок [x_{n-2}, x_{n-1}]: интеграл параболы через x_{n-3}, x_{n-2}, x_{n-1}
        h0 = x[n - 2] - x[n - 3]
        h1 = x[n - 1] - x[n - 2]
        w[n - 1] += (2.0 * h1 ** 2 + 3.0 * h0 * h1) / (6.0 * (h0 + h1))
        w[n - 2] += (h1 ** 2 + 3.0 * h0 * h1) / (6.0 * h0)
        w[n - 3] -= h1 ** 3 / (6.0 * h0 * (h0 + h1))
    return w


def spline_basis(x):
    """Базисные естественные кубические сплайны узлов x: b(t) -> массив (len(t), M), b_i(x_j) = [i == j]."""
    x = np.asarray(x, dtype=float)
    return CubicSpline(x, np.eye(x.size), axis=0, bc_type="natural")


def gauss_points(x, n):
    """Точки и веса Гаусса–Лежандра на всех отрезках [x_k, x_{k+1}]; n — число точек на отрезке
    (одно число или массив длины M-1). Возвращает (t, w, k): точки, веса и номер отрезка точки."""
    x = np.asarray(x, dtype=float)
    h = np.diff(x)
    n = np.broadcast_to(np.asarray(n, dtype=int), h.shape)
    ts, ws, ks = [], [], []
    cache = {}
    for k in range(h.size):
        nk = int(n[k])
        if nk not in cache:
            g, w = np.polynomial.legendre.leggauss(nk)
            cache[nk] = (0.5 * (g + 1.0), 0.5 * w)
        g, w = cache[nk]
        ts.append(x[k] + h[k] * g)
        ws.append(h[k] * w)
        ks.append(np.full(nk, k))
    return np.concatenate(ts), np.concatenate(ws), np.concatenate(ks)


def spline_weights(x, g=None, n=8):
    """W_i = int b_i(t) g(t) dt по [x_1, x_M] (g = 1, если не задана): интеграл сплайна через
    значения f_i, умноженного на гладкую функцию g, равен sum_i W_i f_i. n — точек Гаусса на отрезке
    (сплайн на отрезке — кубический многочлен, поэтому при гладкой g хватает 8)."""
    x = np.asarray(x, dtype=float)
    basis = spline_basis(x)
    if g is None:
        return np.asarray(basis.integrate(x[0], x[-1]), dtype=float)
    t, w, _ = gauss_points(x, n)
    return (w * g(t)) @ basis(t)


def quad_weights(x, quad=DEFAULT_QUAD, g=None):
    """Коэффициенты W_i: int s(Rg) g(Rg) dRg ~ sum_i W_i f_i выбранным способом (g = 1, если не задана).
    Для трапеций W_i = C_i * g(Rg_i)."""
    x = np.asarray(x, dtype=float)
    if quad == "spline":
        return spline_weights(x, g)
    if quad == "trap":
        c = trap_weights(x)
    elif quad == "trap_ln":
        c = x * trap_weights(np.log(x))
    elif quad == "simpson":
        c = simpson_weights(x)
    else:
        raise ValueError("неизвестный способ интегрирования: %r (допустимы: %s)" % (quad, ", ".join(QUAD_METHODS)))
    return c if g is None else c * g(x)


def norm(x, f, quad="trap"):
    """||f|| = sqrt(sum_i C_i f_i^2) [КС2012, (29)]."""
    c = quad_weights(x, quad)
    return np.sqrt(np.sum(c * np.asarray(f, dtype=float) ** 2, axis=-1))


def rel_deviation(x, f_true, f_est, quad="trap"):
    """delta(f, f~) = ||f - f~|| / ||f|| [КС2012, (32)], в долях (умножьте на 100 для %)."""
    f_true = np.asarray(f_true, dtype=float)
    return norm(x, f_true - np.asarray(f_est, dtype=float), quad) / norm(x, f_true, quad)
