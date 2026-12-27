# -*- coding: utf-8 -*-
"""Проверка автовыбора сетки и alpha на модельных данных статьи [КС2012].

Что делается для каждого набора данных:
  1. модельная интенсивность (7) от распределения (точное интегрирование по Rg)
     для формы частиц shape при eps = 1, q = 0.02..2 нм^-1, 100 точек;
  2. шум (31): J = I + S x, S = k*sqrt(I), x ~ N(0, 1) (в статье k = 1);
  3. автовыбор (saxsev2.core.autoselect): перебор диапазонов [Rg_min, Rg_max] внутри
     диапазона по умолчанию, затем расстановок узлов и M; alpha — перегиб X(alpha) по Глаттеру;
  4. качество — отклонение delta = ||f - f~|| / ||f|| [КС2012, (32)], посчитанное на общей
     подробной сетке Rg (f~ вне выбранного диапазона считается нулём, так что потеря
     хвоста распределения тоже учитывается);
  5. сравнение: delta при выбранных сетке и alpha; наилучшее delta на выбранной сетке
     при любом alpha; наилучшее delta на любой из перебранных сеток при любом alpha;
     и для сравнения — сетка статьи (логарифмическая, M = 80, 1–60 нм) с перегибом по Глаттеру.

Запуск:  python autoselect_2012.py <папка> [вариантов шума: основной случай] [остальные] [spline|trap] [часть] [частей]
Результаты: cases.csv (строка на набор данных), summary.csv (сводка по группам), REPORT.md.
"""
import os
import sys
import csv
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from saxsev2.core import autoselect as AS               # noqa: E402
from saxsev2.core import models as MD                   # noqa: E402
from saxsev2.core import grids as G                     # noqa: E402
from saxsev2.core import srm as S                       # noqa: E402
from saxsev2.core import kernel as KK                   # noqa: E402
from saxsev2.core import inflection as INF              # noqa: E402

SHAPES = ("ell", "cil", "par")


def delta_ref(rg_ref, f_ref, rg, fpos):
    """delta на общей сетке rg_ref: f~ — линейная интерполяция f_+ внутри [rg_1, rg_M], вне — 0."""
    ft = np.interp(rg_ref, rg, fpos, left=0.0, right=0.0)
    return G.rel_deviation(rg_ref, f_ref, ft)


def run_case(q, fdist, shape, k, seed, alphas, rg_ref, f_ref, cache_dir=None, tag="", quad="spline"):
    I = MD.intensity_exact(q, fdist, shape, 1.0)
    J, sig = MD.add_noise(I, k, seed)
    lo, hi = AS.default_range(q)
    t0 = time.time()
    res = AS.autoselect(q, J, sig, shape, 1.0, lo, hi, alphas=alphas, search_range=True, keep_f=True, quad=quad)
    dt = time.time() - t0
    c = res.chosen
    d_sel = delta_ref(rg_ref, f_ref, c.rg, c.sol.fpos)
    d_chosen_best = min(delta_ref(rg_ref, f_ref, c.rg, np.clip(f, 0, None)) for f in c.curves["f"])
    d_any = np.inf
    rng_rows, grid_rows = [], []
    for gr in list(res.ranges) + list(res.grids):
        dd = np.array([delta_ref(rg_ref, f_ref, gr.rg, np.clip(f, 0, None)) for f in gr.curves["f"][::2]])
        d_any = min(d_any, dd.min())
        row = (gr.rg[0], gr.rg[-1], gr.valid, gr.infl.clarity, gr.sol.phi, gr.sol.impmin,
               gr.edge_lo, gr.edge_hi, delta_ref(rg_ref, f_ref, gr.rg, gr.sol.fpos), dd.min(),
               gr.m, {"log": 0, "lin": 1, "pow": 2}[gr.kind], gr.p or 0.0, gr.sol.alpha, gr.infl.kind == "inflection")
        (rng_rows if gr in res.ranges else grid_rows).append(row)
    # сетка статьи: логарифмическая, M = 80, 1–60 нм
    rgp = G.make_grid(1.0, 60.0, 80, "log")
    sp = S.SRM(KK.kernel(q, rgp, shape, 1.0, quad=quad), J, sig, S.omega_matrix(rgp))
    cur = sp.scan(alphas, keep_f=True)
    ip = INF.find_inflection(alphas, cur["X"], cur["phi"])
    d_paper = delta_ref(rg_ref, f_ref, rgp, sp.solve(ip.alpha).fpos)
    d_paper_best = min(delta_ref(rg_ref, f_ref, rgp, np.clip(f, 0, None)) for f in cur["f"])
    if cache_dir:
        np.savez_compressed(os.path.join(cache_dir, "case_%s.npz" % tag),
                            ranges=np.array(rng_rows, dtype=float), grids=np.array(grid_rows, dtype=float),
                            columns=np.array(["rg_min", "rg_max", "valid", "clarity", "phi", "impmin", "edge_lo",
                                              "edge_hi", "d_infl", "d_best", "m", "kind", "p", "alpha", "is_infl"]),
                            rg=c.rg, f=c.sol.f, fpos=c.sol.fpos,
                            df=c.sol.df, alphas=alphas, phi=c.curves["phi"], phi_pos=c.curves["phi_pos"],
                            X=c.curves["X"], J=J, S=sig, I=I)
    return dict(n_valid_ranges=int(sum(r[2] for r in rng_rows)), n_ranges=len(rng_rows),
                rg_min=float(c.rg[0]), rg_max=float(c.rg[-1]), grid=c.label, m=c.m, valid=bool(c.valid),
                alpha=c.sol.alpha, clarity=c.infl.clarity, phi=c.sol.phi, impmin=c.sol.impmin,
                d_sel=100 * d_sel, d_chosen_best=100 * d_chosen_best, d_any=100 * d_any,
                d_paper_glatter=100 * d_paper, d_paper_best=100 * d_paper_best,
                warnings=" | ".join(res.warnings), seconds=dt)


def main(out_dir, n_main=20, n_other=5, quad="spline", part=0, nparts=1):
    """part/nparts — какую долю наборов считать (для запуска в нескольких процессах)."""
    os.makedirs(out_dir, exist_ok=True)
    cache_dir = os.path.join(out_dir, ".cache", "autoselect_2012_" + quad)
    os.makedirs(cache_dir, exist_ok=True)
    q = MD.q_grid_2012()
    alphas = S.alpha_grid(-10, 10, 10)
    lo, hi = AS.default_range(q)
    rg_ref = np.exp(np.linspace(np.log(lo), np.log(hi), 4000))
    jobs = []
    for shape in SHAPES:
        for model in MD.MODELS:
            for k in (0.3, 1.0, 3.0):
                n = n_main if (model == "sz2012" and k == 1.0) else n_other
                for seed in range(n):
                    jobs.append((shape, model, k, seed))
    jobs = jobs[part::nparts]
    path = os.path.join(out_dir, "cases.csv" if nparts == 1 else "cases_part%d.csv" % part)
    fields = None
    t0 = time.time()
    with open(path, "w", newline="", encoding="utf-8") as fh:
        for i, (shape, model, k, seed) in enumerate(jobs):
            fdist = MD.MODELS[model][1]
            f_ref = fdist(rg_ref)
            tag = "%s_%s_k%g_s%d" % (shape, model, k, seed)
            row = dict(shape=shape, model=model, noise_k=k, seed=seed)
            row.update(run_case(q, fdist, shape, k, seed, alphas, rg_ref, f_ref, cache_dir, tag, quad=quad))
            if fields is None:
                fields = list(row.keys())
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
            w.writerow(row)
            fh.flush()
            print("%d/%d %s  d_sel %.2f%%  d_any %.2f%%  paper-grid Glatter %.2f%%  (%.0f s)" % (
                i + 1, len(jobs), tag, row["d_sel"], row["d_any"], row["d_paper_glatter"], time.time() - t0))
            sys.stdout.flush()
    return path


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "autoselect_2012")
    n_main = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    n_other = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    quad = sys.argv[4] if len(sys.argv) > 4 else "spline"
    part = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    nparts = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    main(out, n_main, n_other, quad, part, nparts)
