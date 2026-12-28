# -*- coding: utf-8 -*-
"""Форма частиц: геометрия и форм-факторы трёх форм [КС2012, табл. 1].

Формулы взяты из single_body.py SAXSEV (get_scat_intens_from_ell / _cil / _par)
и res_vfdf.py (restore_ell / restore_cil / restore_par):

  эллипсоид вращения с полуосями a, a, eps*a:   a = Rg*sqrt(5/(2+eps^2))
  прямой цилиндр диаметра D и высоты eps*D:    D = Rg*sqrt(24/(3+2*eps^2))
  параллелепипед со сторонами a, a, eps*a:      a = Rg*sqrt(12/(2+eps^2))

Форм-фактор F нормирован на F(0) = 1 и зависит только от Q = q*Rg*c(eps),
где c(eps) = qfactor(shape, eps) — отношение характерного размера (a или D)
к радиусу инерции. Поэтому F можно один раз записать в таблицу
(FormFactorTable) и затем брать для любой сетки Rg без новых интегралов.

Интегралы по ориентации считаются квадратурой Гаусса–Лежандра с числом узлов,
растущим с Q; для параллелепипеда внутренний интеграл по азимуту сначала
записывается в таблицу P(u) (как в справочной реализации refsaxs.py).
"""
import numpy as np
from scipy import special
from scipy.interpolate import CubicSpline

SHAPES = ("ell", "cil", "par")
SHAPE_NAMES = {"ell": "эллипсоид вращения", "cil": "цилиндр", "par": "параллелепипед"}


# ------------------------------------------------------------------------------
# элементарные функции
# ------------------------------------------------------------------------------

def amp_sphere(x):
    """3(sin x - x cos x)/x^3 — амплитуда рассеяния однородного шара; устойчиво у нуля."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = np.abs(x) < 2e-2
    xs = x[small]
    out[small] = 1.0 - xs ** 2 / 10.0 + xs ** 4 / 280.0 - xs ** 6 / 15120.0
    xl = x[~small]
    out[~small] = 3.0 * (np.sin(xl) - xl * np.cos(xl)) / xl ** 3
    return out


def sinc2(t):
    """(sin t / t)^2."""
    return np.sinc(np.asarray(t, dtype=float) / np.pi) ** 2


def bes2(t):
    """(J1(t)/t)^2, предел 1/4 при t -> 0."""
    t = np.asarray(t, dtype=float)
    out = np.empty_like(t)
    small = np.abs(t) < 1e-3
    ts = t[small]
    out[small] = (0.5 - ts ** 2 / 16.0 + ts ** 4 / 384.0) ** 2
    tl = t[~small]
    out[~small] = (special.j1(tl) / tl) ** 2
    return out


def gauss01(n):
    """Узлы и веса Гаусса–Лежандра на отрезке [0, 1]."""
    x, w = np.polynomial.legendre.leggauss(int(n))
    return 0.5 * (x + 1.0), 0.5 * w


def _nodes(qmax):
    """Число узлов квадратуры по ориентации: подынтегральная функция осциллирует с частотой ~Q."""
    return int(48 + 1.5 * qmax)


# ------------------------------------------------------------------------------
# геометрия
# ------------------------------------------------------------------------------

def check_shape(shape):
    if shape not in SHAPES:
        raise ValueError("неизвестная форма частиц: %r (допустимы %s)" % (shape, ", ".join(SHAPES)))


def qfactor(shape, eps):
    """c(eps): характерный размер частицы, делённый на её радиус инерции."""
    check_shape(shape)
    eps = float(eps)
    if shape == "ell":
        return np.sqrt(5.0 / (2.0 + eps ** 2))
    if shape == "cil":
        return np.sqrt(24.0 / (3.0 + 2.0 * eps ** 2))
    return np.sqrt(12.0 / (2.0 + eps ** 2))


def vfactor(shape, eps):
    """V(Rg)/Rg^3 — объём частицы, делённый на куб радиуса инерции (как в restore_*)."""
    c = qfactor(shape, eps)
    eps = float(eps)
    if shape == "ell":
        return 4.0 * np.pi / 3.0 * eps * c ** 3
    if shape == "cil":
        return np.pi / 4.0 * eps * c ** 3
    return eps * c ** 3


def volume(shape, rg, eps):
    """Объём частицы с радиусом инерции rg."""
    return vfactor(shape, eps) * np.asarray(rg, dtype=float) ** 3


# ------------------------------------------------------------------------------
# форм-факторы: прямой расчёт квадратурой
# ------------------------------------------------------------------------------

class _AzimuthTable(object):
    """P(u) = int_0^{pi/2} sinc2(u cos y) sinc2(u sin y) dy — внутренний интеграл параллелепипеда."""

    def __init__(self):
        self.umax = -1.0
        self.spline = None

    def ensure(self, umax, h=0.004):
        if umax <= self.umax:
            return
        umax = max(umax * 1.2, 50.0)
        u = np.arange(0.0, umax + h, h)
        vals = np.empty_like(u)
        chunk = 2000
        for i in range(0, u.size, chunk):
            uu = u[i:i + chunk]
            y, w = gauss01(_nodes(2.0 * uu.max()))
            y = y * (np.pi / 2.0)
            w = w * (np.pi / 2.0)
            vals[i:i + chunk] = (sinc2(uu[:, None] * np.cos(y)[None, :]) *
                                 sinc2(uu[:, None] * np.sin(y)[None, :])) @ w
        self.spline = CubicSpline(u, vals)
        self.umax = u[-1]

    def __call__(self, u):
        return self.spline(u)


_PTAB = _AzimuthTable()


def formfactor_direct(shape, eps, Q, chunk=2000):
    """F(Q) квадратурой по ориентации частицы; Q — массив значений q*Rg*qfactor."""
    check_shape(shape)
    eps = float(eps)
    Q = np.asarray(Q, dtype=float)
    flat = Q.ravel()
    out = np.empty_like(flat)
    if shape == "par" and flat.size:
        _PTAB.ensure(0.5 * flat.max() + 1.0)
    for i in range(0, flat.size, chunk):
        qq = flat[i:i + chunk]
        x, w = gauss01(_nodes(qq.max() * max(1.0, eps)))
        if shape == "ell":
            # u = Q*sqrt(1 + (eps^2-1) x^2), x — косинус угла с осью вращения
            u = qq[:, None] * np.sqrt(1.0 + x[None, :] ** 2 * (eps ** 2 - 1.0))
            out[i:i + chunk] = amp_sphere(u) ** 2 @ w
        elif shape == "cil":
            # 4 [J1(qR sin)/(qR sin)]^2 [sin(qh cos)/(qh cos)]^2, R = D/2, h = eps*D/2
            t1 = 0.5 * qq[:, None] * np.sqrt(1.0 - x[None, :] ** 2)
            t2 = 0.5 * qq[:, None] * eps * x[None, :]
            out[i:i + chunk] = 4.0 * (bes2(t1) * sinc2(t2)) @ w
        else:
            # (2/pi) int dy int dx [sinc(c1 x) sinc(c2 s sin y) sinc(c3 s cos y)]^2, s = sqrt(1-x^2)
            t1 = 0.5 * qq[:, None] * eps * x[None, :]
            u = 0.5 * qq[:, None] * np.sqrt(1.0 - x[None, :] ** 2)
            out[i:i + chunk] = (2.0 / np.pi) * (sinc2(t1) * _PTAB(u)) @ w
    return out.reshape(Q.shape)


# ------------------------------------------------------------------------------
# форм-факторы: таблица
# ------------------------------------------------------------------------------

class FormFactorTable(object):
    """F(Q) для одной формы и анизометрии, записанный один раз в таблицу.

    В таблице хранится G(Q) = F(Q)*(1+Q^2)^2: эта величина ограничена и при
    больших Q (F ~ Q^-4), поэтому кубический сплайн по равномерной сетке с шагом
    h даёт относительную точность ~1e-7 во всём диапазоне. Таблица сама
    достраивается, если запрошено Q больше записанного.
    """

    def __init__(self, shape, eps, h=0.05):
        check_shape(shape)
        self.shape = shape
        self.eps = float(eps)
        self.h = float(h)
        self.qmax = -1.0
        self._spline = None

    def _build(self, qmax):
        qmax = max(qmax * 1.25, 64.0)
        Q = np.arange(0.0, qmax + self.h, self.h)
        F = formfactor_direct(self.shape, self.eps, Q)
        self._spline = CubicSpline(Q, F * (1.0 + Q ** 2) ** 2)
        self.qmax = Q[-1]

    def __call__(self, Q):
        Q = np.asarray(Q, dtype=float)
        if Q.size and Q.max() > self.qmax:
            self._build(Q.max())
        return self._spline(Q) / (1.0 + Q ** 2) ** 2


_TABLES = {}


def formfactor(shape, eps, Q, table=True):
    """F(Q): из таблицы (по умолчанию) или прямым интегрированием (table=False)."""
    if not table:
        return formfactor_direct(shape, eps, Q)
    key = (shape, float(eps))
    tab = _TABLES.get(key)
    if tab is None:
        tab = _TABLES[key] = FormFactorTable(shape, eps)
    return tab(Q)
