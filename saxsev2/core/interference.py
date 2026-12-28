# -*- coding: utf-8 -*-
"""Выбор сетки Rg и alpha для шаров с интерференцией (итерационный метод [КС2022]).

Почему отдельно. Интерференция искажает интенсивность при малых q, и сетка, выбранная по
исходным данным, получается неверной (обычно слишком узкий диапазон Rg). Выбирать сетку по
исправленной интенсивности I_iter = I_src/S тоже ненадёжно, если S взят из одного «первого
прохода»: на модельных данных статьи 2012 года S первого прохода ошибается при малых q вдвое.

Поэтому каждый диапазон-кандидат проверяется самосогласованно:
  1) первый проход: сетка и alpha по исходным данным в диапазоне по умолчанию (без перебора
     диапазонов), итерации, S^(1) и I_c = I_src/S^(1) — только чтобы у каждого диапазона
     было своё стартовое alpha;
  2) для каждого диапазона [Rg_min, Rg_max] (логарифмическая сетка из range_m узлов):
       alpha — перегиб X по I_c;
       итерации при этом alpha от исходной интенсивности (как в iterate);
       по итоговому f_+ — свой структурный фактор S и своя исправленная интенсивность
       I_iter = I_src/S с погрешностями, как в итерациях (sigma_mode, iterative.iter_sigma);
       по I_iter диапазон судится теми же условиями, что и без интерференции (judge):
       перегиб X, Phi ~ 1, IMPMIN, f_+ у краёв диапазона;
  3) выбор диапазона: среди годных — самый чёткий перегиб; если годных нет — условия ослабляются
     (IMPMIN <= 0.2, Phi в [1/3, 3], f_+ на краю <= 10 %, перегиб не обязателен); если и так нет —
     диапазон, где условия нарушены меньше всего;
  4) в выбранном диапазоне — обычный перебор расстановок узлов и M по I_iter этого диапазона,
     затем итерации на выбранной сетке при её alpha от исходной интенсивности — это и есть ответ.

Проверка — tests/interference_select.py: шары, распределение (30) статьи 2012 года, шум (31),
phi = 0.1–0.4 по три реализации шума.
"""
import numpy as np

from .autoselect import (autoselect, GridResult, evaluate_grid, judge, choose, range_candidates,
                         AutoResult)
from .grids import make_grid, grid_label
from .iterative import iterate, iter_sigma
from .py_vrij import structure_factor
from . import log as _log

LOG = _log.get("interference")


class InterferenceResult(object):
    """pass1 — AutoResult первого прохода; ranges — диапазоны (GridResult, судимые по своей I_iter);
    chosen_range — выбранный; level — 0 годный, 1 по ослабленным условиям, 2 «меньше всего нарушений»;
    final — AutoResult перебора сеток в выбранном диапазоне; steps — итерации на итоговой сетке."""


def _corrected(q, J_src, sigma_src, rg, fpos, phi, s_norm, sigma_mode):
    S = structure_factor(q, rg, fpos, phi, norm=s_norm) if np.any(fpos > 0) else np.ones_like(q)
    J = J_src / S
    sig = iter_sigma(sigma_src, J, S, sigma_mode)
    return S, J, sig


def autoselect_interference(q, J_src, sigma_src, shape, eps, rg_min, rg_max, phi, alphas,
                            iter_kw=None, ms=(40, 60, 80), layouts=None, range_factor=1.4,
                            range_factor_max=1.1, range_m=40, final_grids=True, progress=None, **sel_kw):
    """Самосогласованный выбор диапазона, сетки и alpha (см. описание модуля).

    iter_kw — параметры iterate (n_iter, n_avg, n_cycles, tol, s_norm, sigma_mode);
    sel_kw — условия выбора, как у autoselect (phi_range, impmin_max, edge_frac, tie, rise_slope,
    errdev_k, quad)."""
    iter_kw = dict(iter_kw or {})
    s_norm = iter_kw.get("s_norm", "paper")
    sigma_mode = iter_kw.get("sigma_mode", "scaled")
    q = np.asarray(q, dtype=float)
    J_src = np.asarray(J_src, dtype=float)
    sigma_src = np.asarray(sigma_src, dtype=float)
    judge_kw = dict((k, sel_kw[k]) for k in ("phi_range", "impmin_max", "edge_frac") if k in sel_kw)
    eval_kw = dict((k, sel_kw[k]) for k in ("quad", "errdev_k", "rise_slope") if k in sel_kw)
    tie = sel_kw.get("tie", 0.02)
    res = InterferenceResult()
    res.warnings = []

    # 1) первый проход
    akw = dict(alphas=alphas, search_range=False, ms=ms)
    if layouts is not None:
        akw["layouts"] = layouts
    LOG.info("выбор с интерференцией (phi = %g): первый проход — автовыбор по исходным данным без перебора диапазонов; "
             "он предварительный (только стартовое alpha для диапазонов), его предупреждения ниже ожидаемы: "
             "интерференция искажает малые q", phi)
    res.pass1 = autoselect(q, J_src, sigma_src, shape, eps, rg_min, rg_max, **dict(akw, **sel_kw))
    g1 = res.pass1.chosen
    res.pass1_steps = iterate(q, J_src, sigma_src, g1.rg, g1.srm.K, g1.srm.Om, g1.infl.alpha, phi,
                              **dict(iter_kw, verbose=False))
    S1, Jc, sc = _corrected(q, J_src, sigma_src, g1.rg, res.pass1_steps[-1].fpos, phi, s_norm, sigma_mode)
    LOG.info("выбор с интерференцией (phi = %g, погрешности I_iter: %s): первый проход — сетка %s по исходным данным, "
             "alpha = %.4g, итерации на ней; I_c = I/S^(1), S^(1) от %.4g до %.4g. I_c нужна только для стартового alpha "
             "каждого диапазона: S первого прохода на малых q ненадёжен (на модельных данных ошибается вдвое)",
             phi, sigma_mode, g1.label, g1.infl.alpha, S1.min(), S1.max())

    # 2) диапазоны
    pairs = range_candidates(rg_min, rg_max, range_factor, factor_max=range_factor_max)
    n_total = len(pairs) + (len(ms) * (len(layouts) if layouts is not None else 7) if final_grids else 0)
    res.ranges = []
    for i, (a, b) in enumerate(pairs):
        rg = make_grid(a, b, range_m, "log")
        g = GridResult("log", None, range_m, rg)
        evaluate_grid(g, q, Jc, sc, shape, eps, alphas, **eval_kw)
        steps = iterate(q, J_src, sigma_src, rg, g.srm.K, g.srm.Om, g.infl.alpha, phi, **dict(iter_kw, verbose=False))
        S2, J2, s2 = _corrected(q, J_src, sigma_src, rg, steps[-1].fpos, phi, s_norm, sigma_mode)
        h = GridResult("log", None, range_m, rg)
        h.label = "%.3g–%.3g нм, %s" % (a, b, grid_label("log", None, range_m))
        evaluate_grid(h, q, J2, s2, shape, eps, alphas, K=g.srm.K, **eval_kw)
        judge(h, **judge_kw)
        h.steps, h.J_iter, h.sigma_iter, h.S, h.alpha_iter = steps, J2, s2, S2, g.infl.alpha
        LOG.debug("диапазон %s: стартовое alpha %.4g (по I_c), итерации: delta последнего шага %.3g%%, S от %.4g до %.4g;"
                  " по своей I_iter: %s", h.label, g.infl.alpha,
                  100 * ([x.delta_prev for x in steps if x.kind == "iter"] or [float("nan")])[-1],
                  S2.min(), S2.max(), "годен" if h.valid else "не годен (" + "; ".join(h.reasons) + ")")
        res.ranges.append(h)
        if progress is not None:
            progress(i + 1, n_total, h.label)

    # 3) выбор диапазона
    valid = [h for h in res.ranges if h.valid]
    if valid:
        k, w = choose(res.ranges, tie, prefer_small_m=False)
        res.level = 0
    else:
        phr = (1.0 / 3.0, 3.0)
        relaxed = [h for h in res.ranges
                   if np.isfinite(h.sol.impmin) and h.sol.impmin <= 0.2 and phr[0] <= h.sol.phi <= phr[1]
                   and max(h.edge_lo, h.edge_hi) <= 0.1]
        if relaxed:
            best = max(h.infl.clarity for h in relaxed)
            near = [h for h in relaxed if h.infl.clarity >= best - tie]
            pick = min(near, key=lambda h: abs(np.log(max(h.sol.phi, 1e-300))))
            k, w = res.ranges.index(pick), []
            res.level = 1
            res.warnings.append("диапазон: ни один не прошёл все условия; выбран по ослабленным условиям "
                                "(IMPMIN <= 0.2, Phi в [1/3, 3], край f_+ <= 10 %)")
        else:
            k, w = choose(res.ranges, tie, prefer_small_m=False)
            res.level = 2
    res.warnings += ["диапазон: " + s for s in w]
    res.chosen_range = res.ranges[k]
    cr = res.chosen_range
    LOG.info("диапазонов проверено по своей I_iter: %d, годных %d; выбран %.4g … %.4g нм (уровень %d: %s): alpha = %.4g, "
             "Phi = %.4g, IMPMIN = %.4g, чёткость %.3f, f_+ на краях %.1f%% / %.1f%%", len(res.ranges), len(valid),
             cr.rg[0], cr.rg[-1], res.level, ["все условия слайда выполнены", "по ослабленным условиям",
                                              "условия нарушены меньше всего"][res.level],
             cr.sol.alpha, cr.sol.phi, cr.sol.impmin, cr.infl.clarity, 100 * cr.edge_lo, 100 * cr.edge_hi)
    if res.level == 1:
        LOG.warning("СПОРНО: ни один диапазон не прошёл условия слайда по своей I_iter; выбран по ослабленным условиям "
                    "(IMPMIN <= 0.2, Phi в [1/3, 3], край f_+ <= 10 %%, перегиб не обязателен). Нарушения выбранного по "
                    "обычным условиям: %s", "; ".join(cr.reasons) or "—")
    elif res.level == 2:
        LOG.warning("СПОРНО: ни один диапазон не прошёл даже ослабленные условия; взят диапазон, где условия нарушены "
                    "меньше всего (мера %.3f; %s). Результат сомнителен.", cr.violation, "; ".join(cr.reasons))

    # 4) сетка в выбранном диапазоне и итоговые итерации
    if final_grids:
        done = len(pairs)

        def prog(i, n, label):
            if progress is not None:
                progress(done + i, n_total, label)
        akw2 = dict(akw)
        res.final = autoselect(q, cr.J_iter, cr.sigma_iter, shape, eps, float(cr.rg[0]), float(cr.rg[-1]),
                               progress=prog, **dict(akw2, **sel_kw))
        res.warnings += ["сетка: " + s for s in res.final.warnings]
        gf = res.final.chosen
        res.grid = gf
        res.alpha = gf.infl.alpha
        res.steps = iterate(q, J_src, sigma_src, gf.rg, gf.srm.K, gf.srm.Om, gf.infl.alpha, phi, **iter_kw)
    else:
        res.final = None
        res.grid = cr
        res.alpha = cr.alpha_iter
        res.steps = cr.steps
    return res
