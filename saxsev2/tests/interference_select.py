# -*- coding: utf-8 -*-
"""Проверка выбора сетки и alpha для шаров с интерференцией (core/interference.py).

Данные: шары (эллипсоид, eps = 1), распределение (30) статьи 2012 года, интенсивность с
интерференцией по Перкусу–Йевику при объёмной доле phi, шум (31) с k = 1;
phi = 0.1, 0.2, 0.3, 0.4, по три реализации шума (seed 0, 1, 2).

Для каждого набора записываются:
  d_range — delta после итераций на выбранном диапазоне (логарифмическая сетка, alpha диапазона);
  d_final — delta после итераций на итоговой сетке (перебор расстановок узлов и M в этом диапазоне);
  d_oracle — наименьшее delta по всем диапазонам-кандидатам (лучшее, чего можно было достичь);
  уровень выбора (0 — все условия, 1 — ослабленные, 2 — «меньше всего нарушений»), время.
delta (32) — на общей подробной сетке Rg, f~ вне выбранного диапазона — ноль.

Запуск: python interference_select.py <папка для результатов> [spline|trap] [two]
(третий аргумент two — для сравнения прогнать и старую двухпроходную схему).
"""
import os
import sys
import csv
import time
import pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from saxsev2.core import models as MD, grids as G, srm as S, autoselect as AS          # noqa: E402
from saxsev2.core import interference as IFR, iterative as ITR, py_vrij as PV          # noqa: E402


def main(out_dir, quad="spline", with_two=False):
    os.makedirs(out_dir, exist_ok=True)
    q = MD.q_grid_2012()
    alphas = S.alpha_grid(-10, 10, 10)
    lo, hi = AS.default_range(q)
    rg_ref = np.exp(np.linspace(np.log(lo), np.log(hi), 4000))
    fd = MD.MODELS["sz2012"][1]
    f_ref = fd(rg_ref)
    delta = lambda rg, f: 100 * G.rel_deviation(rg_ref, f_ref, np.interp(rg_ref, rg, np.clip(f, 0, None), left=0.0, right=0.0))
    iter_kw = dict(n_iter=4, n_avg=4, n_cycles=3, tol=0.0, s_norm="paper", sigma_mode="sqrt")
    sel_kw = dict(quad=quad)
    rows, keep = [], {}
    t_all = time.time()
    for phi in (0.1, 0.2, 0.3, 0.4):
        for seed in (0, 1, 2):
            I = MD.intensity_exact(q, fd, "ell", 1.0, phi=phi)
            J, sig = MD.add_noise(I, 1.0, seed)
            t0 = time.time()
            r = IFR.autoselect_interference(q, J, sig, "ell", 1.0, lo, hi, phi, alphas, iter_kw=iter_kw, **sel_kw)
            dt = time.time() - t0
            cr = r.chosen_range
            d_rng = [delta(h.rg, h.steps[-1].fpos) for h in r.ranges]
            row = dict(phi=phi, seed=seed, level=r.level, rg_min=cr.rg[0], rg_max=cr.rg[-1],
                       grid=r.grid.label, alpha=r.alpha, d_range=delta(cr.rg, cr.steps[-1].fpos),
                       d_final=delta(r.grid.rg, r.steps[-1].fpos), d_oracle=min(d_rng),
                       d_zero=delta(r.grid.rg, r.steps[0].fpos), seconds=dt)
            if with_two:
                # старая схема: первый проход по данным, итерации, автовыбор по I_iter первого прохода
                g1 = r.pass1.chosen
                st1 = r.pass1_steps
                S1 = PV.structure_factor(q, g1.rg, st1[-1].fpos, phi)
                Jc = J / S1
                a2 = AS.autoselect(q, Jc, np.sqrt(np.abs(Jc)), "ell", 1.0, lo, hi, alphas=alphas, search_range=True, quad=quad)
                g2 = a2.chosen
                st2 = ITR.iterate(q, J, sig, g2.rg, g2.srm.K, g2.srm.Om, g2.infl.alpha, phi, **iter_kw)
                row["d_two_pass"] = delta(g2.rg, st2[-1].fpos)
            rows.append(row)
            keep[(phi, seed)] = dict(ranges=np.array([[h.rg[0], h.rg[-1], h.valid, h.infl.clarity, h.sol.phi, h.sol.impmin,
                                                       max(h.edge_lo, h.edge_hi), d] for h, d in zip(r.ranges, d_rng)]),
                                     rg=r.grid.rg, fpos=r.steps[-1].fpos, warnings=r.warnings)
            print("phi %.1f s%d: level %d, range %.2f-%.1f nm, %s, d_range %.2f%%, d_final %.2f%%, oracle %.2f%%%s  (%.0f s)" % (
                phi, seed, r.level, cr.rg[0], cr.rg[-1], r.grid.label.split(" (")[0], row["d_range"], row["d_final"],
                row["d_oracle"], (", two-pass %.2f%%" % row["d_two_pass"]) if with_two else "", dt))
            sys.stdout.flush()
    with open(os.path.join(out_dir, "interference_cases.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    cache = os.path.join(out_dir, ".cache", "interference_select_%s.pkl" % quad)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump(keep, fh)
    for key in ("d_range", "d_final", "d_oracle") + (("d_two_pass",) if with_two else ()):
        v = np.array([r_[key] for r_ in rows])
        print("%-10s median %.2f%%  max %.2f%%" % (key, np.median(v), v.max()))
    print("total %.0f s" % (time.time() - t_all))
    return rows


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "interference_select"),
         sys.argv[2] if len(sys.argv) > 2 else "spline",
         len(sys.argv) > 3 and sys.argv[3] == "two")
