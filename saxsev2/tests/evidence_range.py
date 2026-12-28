# -*- coding: utf-8 -*-
"""Сравнение двух способов выбрать диапазон [Rg_min, Rg_max] на модельных данных [КС2012]:
  (1) правила слайда (autoselect.judge/choose: перегиб X, Phi ~ 1, IMPMIN, край f_+) — как в программе;
  (2) байесовская вероятность данных, как выбор D_max у Хансена (core/evidence.py):
      диапазон с наибольшей ln P (максимум по alpha или интеграл по ln alpha), alpha — в максимуме ln P;
  (3) смешанный способ: среди диапазонов, прошедших условия слайда, — с наибольшей ln P, alpha по Глаттеру;
      если ни один не прошёл — диапазон и alpha по наибольшей ln P.
Перебираются те же диапазоны, что и в программе (логарифмическая сетка, 40 узлов); дальше перебора
расстановок узлов нет, чтобы сравнивать именно выбор диапазона. Мера — delta (32) на общей сетке.

Запуск: python evidence_range.py <папка> [формы через запятую] [spline|trap] [реализаций шума, по умолчанию 3]
"""
import os
import sys
import csv
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from saxsev2.core import models as MD, grids as G, srm as S, autoselect as AS, evidence as EV   # noqa: E402


def main(out_dir, shapes=("ell",), quad="spline", seeds=3):
    os.makedirs(out_dir, exist_ok=True)
    q = MD.q_grid_2012()
    alphas = S.alpha_grid(-10, 10, 10)
    lo, hi = AS.default_range(q)
    rg_ref = np.exp(np.linspace(np.log(lo), np.log(hi), 4000))
    pairs = AS.range_candidates(lo, hi, 1.25, factor_max=1.1)
    rows = []
    t_all = time.time()
    cache = os.path.join(out_dir, ".cache", "evidence_range")
    os.makedirs(cache, exist_ok=True)
    for shape in shapes:
        for model in MD.MODELS:
            fdist = MD.MODELS[model][1]
            f_ref = fdist(rg_ref)
            delta = lambda rg, f: 100 * G.rel_deviation(rg_ref, f_ref, np.interp(rg_ref, rg, np.clip(f, 0, None), left=0.0, right=0.0))
            for k in (0.3, 1.0, 3.0):
                for seed in range(seeds):
                    t0 = time.time()
                    I = MD.intensity_exact(q, fdist, shape, 1.0)
                    J, sig = MD.add_noise(I, k, seed)
                    grs, tab = [], []
                    for a, b in pairs:
                        g = AS.GridResult("log", None, 40, G.make_grid(a, b, 40, "log"))
                        AS.evaluate_grid(g, q, J, sig, shape, 1.0, alphas, quad=quad)
                        AS.judge(g)
                        e_max, a_e, e_marg, _ = EV.evidence_summary(g.srm, alphas)
                        d_infl = delta(g.rg, g.sol.fpos)
                        d_e = delta(g.rg, g.srm.solve(a_e).fpos)
                        grs.append(g)
                        tab.append((a, b, g.valid, g.infl.clarity, g.sol.phi, g.sol.impmin, max(g.edge_lo, g.edge_hi),
                                    g.infl.alpha, d_infl, e_max, a_e, e_marg, d_e))
                    T = np.array(tab, dtype=float)
                    kc, _ = AS.choose(grs, 0.02, prefer_small_m=False)
                    ke = int(np.argmax(T[:, 9]))
                    km = int(np.argmax(T[:, 11]))
                    v = T[:, 2] > 0
                    if v.any():         # (3): среди годных — по ln P, alpha по Глаттеру
                        kh = int(np.nonzero(v)[0][np.argmax(T[v, 9])])
                        d_h = T[kh, 8]
                    else:               # годных нет — диапазон и alpha по ln P
                        kh, d_h = ke, T[ke, 12]
                    tag = "%s_%s_k%g_s%d" % (shape, model, k, seed)
                    np.save(os.path.join(cache, tag + ".npy"), T)
                    row = dict(shape=shape, model=model, noise_k=k, seed=seed,
                               slide_range="%.2f-%.1f" % (T[kc, 0], T[kc, 1]), d_slide=T[kc, 8],
                               ev_range="%.2f-%.1f" % (T[ke, 0], T[ke, 1]), d_ev=T[ke, 12], d_ev_glatter=T[ke, 8],
                               evm_range="%.2f-%.1f" % (T[km, 0], T[km, 1]), d_evm=T[km, 12],
                               n_valid=int(v.sum()), hybrid_range="%.2f-%.1f" % (T[kh, 0], T[kh, 1]), d_hybrid=d_h,
                               d_oracle=float(np.min(np.minimum(T[:, 8], T[:, 12]))), seconds=time.time() - t0)
                    rows.append(row)
                    print("%s: slide %s %.2f%% | evidence %s %.2f%% (Glatter alpha there %.2f%%) | marginal %s %.2f%% | oracle %.2f%%  (%.0f s)" % (
                        tag, row["slide_range"], row["d_slide"], row["ev_range"], row["d_ev"], row["d_ev_glatter"],
                        row["evm_range"], row["d_evm"], row["d_oracle"], row["seconds"]))
                    sys.stdout.flush()
    with open(os.path.join(out_dir, "evidence_cases.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("total %.0f s" % (time.time() - t_all))
    return rows


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "evidence_range"),
         tuple((sys.argv[2] if len(sys.argv) > 2 else "ell").split(",")),
         sys.argv[3] if len(sys.argv) > 3 else "spline",
         int(sys.argv[4]) if len(sys.argv) > 4 else 3)
