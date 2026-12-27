# -*- coding: utf-8 -*-
"""Проверка ядра «кубический сплайн» (kernel.py) и сравнение с трапециями.

1. Сходимость по числу точек Гаусса: ядро при n_k и при 2*n_k точках на отрезке; печатается
   наибольшая разница, делённая на наибольший элемент ядра (3 формы, eps = 0.2…5, две сетки).
2. Точность модельной интенсивности K*f для распределения (30) статьи 2012 года: сравнение
   с точным интегралом (7) того же распределения на том же отрезке [Rg_1, Rg_M]
   (models.intensity_exact), в единицах погрешности точки S = sqrt(I).

Запуск: python kernel_convergence.py
"""
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from saxsev2.core import models as MD, grids as G, kernel as KK      # noqa: E402


def main():
    q = MD.q_grid_2012()
    fd = MD.MODELS["sz2012"][1]
    print("1) сходимость по числу точек Гаусса")
    for sh, eps in (("ell", 1.0), ("cil", 1.0), ("par", 1.0), ("cil", 5.0), ("ell", 0.2)):
        for rg in (G.make_grid(0.61, 182.5, 40, "log"), G.make_grid(1.2, 48.1, 80, "lin")):
            t0 = time.time()
            K1 = KK.kernel(q, rg, sh, eps, "spline")
            dt = time.time() - t0
            K2 = KK.kernel(q, rg, sh, eps, "spline", n_scale=2.0)
            print("  %s eps=%g, %.2f-%.1f нм, M=%d: удвоение n меняет K на %.1e от max|K|, %.2f с" % (
                sh, eps, rg[0], rg[-1], rg.size, np.max(np.abs(K1 - K2)) / np.max(np.abs(K2)), dt))
    print("2) ошибка K*f относительно точного интеграла, в единицах S = sqrt(I)")
    for sh in ("ell", "cil", "par"):
        for m in (40, 80):
            rg = G.make_grid(1.2, 48.1, m, "log")
            Iex = MD.intensity_exact(q, fd, sh, 1.0, rg_lo=1.2, rg_hi=48.1, n_panels=800)
            sig = np.sqrt(Iex)
            parts = []
            for quad in ("trap", "spline"):
                e = np.abs(KK.kernel(q, rg, sh, 1.0, quad) @ fd(rg) - Iex) / sig
                parts.append("%s: худшая %.2e, медиана %.2e" % (quad, e.max(), np.median(e)))
            print("  %s M=%d: %s" % (sh, m, " | ".join(parts)))


if __name__ == "__main__":
    main()
