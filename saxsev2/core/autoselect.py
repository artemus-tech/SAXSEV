# -*- coding: utf-8 -*-
"""Автоматический выбор сетки Rg и параметра регуляризации alpha.

Основа — раздел 4 и выводы [КС2012] и слайд «Критерии правильности выбора сетки
радиусов гирации»:
  1) Phi(alpha) ~ 1 и имеет перегиб;   2) Phi_+(alpha) ~ 1, т.е. |Phi - Phi_+|/Phi << 1 (26);
  3) X(alpha) имеет перегиб (метод точки перегиба Глаттера, inflection.py).

Порядок:
  * (search_range=True) сначала выбирается диапазон [Rg_min, Rg_max]: перебираются пары
    внутри диапазона по умолчанию (Rg_min растёт шагом x1.25, Rg_max убывает шагом x1.1),
    на каждой паре — логарифмическая сетка из range_m узлов; диапазон выбирается по тем же
    правилам, что и сетка (ниже). На модельных данных статьи 2012 года главное, что решает
    ошибку, — верхний край Rg_max: при слишком широком диапазоне IMPMIN скачком растёт;
  * в выбранном диапазоне строятся сетки с разной расстановкой узлов
    (логарифмическая, равномерная, степенные) и разным числом узлов M;
  * для каждой сетки на сетке alpha считаются Phi, Phi_+, X и находится перегиб X;
  * сетка годна, если перегиб X выражен, в перегибе Phi лежит в [phi_min, phi_max],
    IMPMIN <= impmin_max и f_+ на краях диапазона не больше edge_frac от максимума;
  * диапазон выбирается среди годных по самому чёткому перегибу (у всех пар одно M);
  * сетка в диапазоне (choose_layout, по умолчанию layout_rule="log_first", prefer="max_m"):
    если годна хотя бы одна логарифмическая сетка, выбор идёт только среди логарифмических,
    иначе — среди всех расстановок; из годных берётся сетка с наибольшим M, при равном M —
    с самым чётким перегибом (сетки, чья чёткость меньше лучшей не больше чем на tie,
    считаются равными; дальше — логарифмическая, затем Phi ближе к 1).
    Это правило проверено на 225 модельных наборах (tests/autoselect_2012.py): медиана
    delta 3.6 % против 4.2 % у правила «все расстановки, самый чёткий перегиб». Другие
    варианты: layout_rule = "all" | "log_only", prefer = "clarity" (самый чёткий перегиб,
    при равенстве — меньше M).
Если годных сеток нет, берётся сетка, где условия нарушены меньше всего (одно число
violation, см. judge), а в предупреждениях пишется, что ни одна сетка не прошла.
"""
import numpy as np

from .grids import make_grid, grid_label
from .kernel import kernel
from .srm import SRM, omega_matrix, alpha_grid
from .inflection import find_inflection
from . import log as _log

LOG = _log.get("autoselect")

DEFAULT_LAYOUTS = (("log", None), ("lin", None), ("pow", 0.5), ("pow", 0.75),
                   ("pow", 1.5), ("pow", 2.0), ("pow", 3.0))
DEFAULT_MS = (40, 60, 80)


class GridResult(object):
    """Всё, что посчитано для одной сетки."""

    def __init__(self, kind, p, m, rg):
        self.kind, self.p, self.m, self.rg = kind, p, int(m), rg
        self.label = "%s (%.3g–%.3g нм)" % (grid_label(kind, p, m), rg[0], rg[-1])
        self.curves = None        # словарь массивов по alpha
        self.infl = None          # Inflection
        self.sol = None           # Solution в выбранной точке
        self.valid = False
        self.reasons = []         # почему сетка не годна

    def summary(self):
        s = self.sol
        return dict(label=self.label, kind=self.kind, p=self.p, m=self.m,
                    alpha=s.alpha, phi=s.phi, phi_pos=s.phi_pos, impmin=s.impmin,
                    clarity=self.infl.clarity, infl_kind=self.infl.kind,
                    valid=self.valid, reasons="; ".join(self.reasons))


class AutoResult(object):
    def __init__(self, grids, chosen, warnings):
        self.grids = grids
        self.chosen = chosen
        self.warnings = warnings


def candidate_grids(rg_min, rg_max, ms=DEFAULT_MS, layouts=DEFAULT_LAYOUTS):
    out = []
    for m in ms:
        for kind, p in layouts:
            out.append(GridResult(kind, p, m, make_grid(rg_min, rg_max, m, kind, 1.0 if p is None else p)))
    return out


def evaluate_grid(gr, q, J, sigma, shape, eps, alphas, quad="spline", errdev_k=2.0,
                  rise_slope=0.5, K=None, keep_f=False):
    """Кривые Phi, Phi_+, X, перегиб и решение в нём для одной сетки."""
    if K is None:
        K = kernel(q, gr.rg, shape, eps, quad=quad)
    srm = SRM(K, J, sigma, omega_matrix(gr.rg), errdev_k=errdev_k, label="сетка " + gr.label)
    gr.curves = srm.scan(alphas, keep_f=keep_f)
    gr.infl = find_inflection(alphas, gr.curves["X"], gr.curves["phi"], rise_slope=rise_slope)
    gr.sol = srm.solve(gr.infl.alpha)
    gr.srm = srm
    return gr


def judge(gr, phi_range=(0.5, 2.0), impmin_max=0.05, edge_frac=0.05):
    """Годна ли сетка: перегиб есть, Phi ~ 1, IMPMIN мал, f_+ умещается в диапазон Rg."""
    reasons = []
    if gr.infl.kind != "inflection":
        reasons.append("перегиб X не выражен")
    if not (phi_range[0] <= gr.sol.phi <= phi_range[1]):
        reasons.append("Phi = %.3g вне [%g, %g]" % (gr.sol.phi, phi_range[0], phi_range[1]))
    if not (gr.sol.impmin <= impmin_max):
        reasons.append("IMPMIN = %.3g > %g" % (gr.sol.impmin, impmin_max))
    fp = gr.sol.fpos
    top = fp.max() if fp.size else 0.0
    gr.edge_lo = fp[0] / top if top > 0 else np.inf
    gr.edge_hi = fp[-1] / top if top > 0 else np.inf
    edge = max(gr.edge_lo, gr.edge_hi)
    if edge_frac is not None and edge > edge_frac:
        reasons.append("f_+ на краю диапазона %.0f%% / %.0f%% от максимума (> %.0f%%)"
                       % (100 * gr.edge_lo, 100 * gr.edge_hi, 100 * edge_frac))
    # насколько условия нарушены — для выбора, если годных сеток нет. Одно число, в котором
    # каждое условие весит соизмеримо: Phi — в логарифме, IMPMIN — в десятичном логарифме
    # (иначе IMPMIN = 10^6 перевешивал бы всё), край f_+ — с весом 10, отсутствие перегиба — 0.5.
    # Веса подобраны на 225 модельных наборах (tests/autoselect_2012.py): они убрали выборы
    # с ошибкой 100–290 % при шуме x3 и не изменили выбор там, где годные сетки есть.
    phi = max(gr.sol.phi, 1e-300)
    imp = gr.sol.impmin if np.isfinite(gr.sol.impmin) else np.inf
    gr.violation = (max(0.0, np.log(phi / phi_range[1])) + max(0.0, np.log(phi_range[0] / phi)) +
                    np.log10(1.0 + max(0.0, imp - impmin_max) / impmin_max) +
                    (10.0 * max(0.0, edge - edge_frac) if edge_frac is not None else 0.0) +
                    (0.0 if gr.infl.kind == "inflection" else 0.5))
    gr.reasons = reasons
    gr.valid = not reasons
    LOG.debug("%s: %s; alpha = %.4g (%s, чёткость %.3f), Phi = %.4g, IMPMIN = %.4g, f_+ на краях %.1f%% / %.1f%%, "
              "мера нарушений %.3f%s", gr.label, "годна" if gr.valid else "не годна", gr.sol.alpha,
              "перегиб X" if gr.infl.kind == "inflection" else "плечо X (перегиба нет)", gr.infl.clarity,
              gr.sol.phi, gr.sol.impmin, 100 * gr.edge_lo, 100 * gr.edge_hi, gr.violation,
              ("; причины: " + "; ".join(reasons)) if reasons else "")
    return gr.valid


def choose_widest(grids, tie=0.02):
    """Выбор диапазона «самый широкий сверху»: среди годных — наибольший Rg_max, затем самая
    чёткая (для данных с интерференцией: ошибка там всегда в сторону обрезанного диапазона)."""
    pool = [g for g in grids if g.valid]
    if not pool:
        return choose(grids, tie, prefer_small_m=False)
    top = max(g.rg[-1] for g in pool)
    near = [g for g in pool if g.rg[-1] >= top * 0.999]
    best = max(near, key=lambda g: g.infl.clarity)
    return grids.index(best), []


def choose(grids, tie=0.02, prefer_small_m=True, prefer="clarity"):
    """Индекс выбранной сетки и список предупреждений.

    prefer="clarity": из годных берётся самая чёткая; сетки с чёткостью не ниже best - tie
    считаются равными, из них — с меньшим M, затем логарифмическая, затем с Phi ближе к 1.
    prefer="max_m": из годных сначала оставляются сетки с наибольшим M, дальше — как выше.
    Если годных нет — сетки, где условия нарушены меньше всего, и среди них самая чёткая.
    """
    warnings = []
    pool = [g for g in grids if g.valid]
    if pool and prefer == "max_m":
        m_top = max(g.m for g in pool)
        pool = [g for g in pool if g.m == m_top]
    if not pool:
        warnings.append("ни одна сетка не прошла все условия; выбрана сетка, где они нарушены меньше всего")
        vmin = min(g.violation for g in grids)
        pool = [g for g in grids if g.violation <= vmin + 0.05]
    best = max(g.infl.clarity for g in pool)
    near = [g for g in pool if g.infl.clarity >= best - tie]
    # при равной чёткости: меньше узлов, затем логарифмическая сетка (её предпочитает [КС2012]),
    # затем Phi ближе к 1
    rank = lambda g: 0 if g.kind == "log" else (1 if (g.kind == "pow" and g.p > 1) else 2)
    if prefer_small_m:
        key = lambda g: (g.m, rank(g), abs(np.log(max(g.sol.phi, 1e-300))))
    else:
        key = lambda g: abs(np.log(max(g.sol.phi, 1e-300)))
    chosen = min(near, key=key)
    if chosen.infl.kind != "inflection":
        warnings.append("перегиб X(alpha) не выражен ни на одной сетке: alpha взято в «плече» кривой")
    elif chosen.infl.clarity < 0.1:
        warnings.append("перегиб X(alpha) выражен слабо (чёткость %.2f)" % chosen.infl.clarity)
    return grids.index(chosen), warnings


LAYOUT_RULES = ("log_first", "all", "log_only")
PREFER_RULES = ("max_m", "clarity")


def choose_layout(grids, tie=0.02, layout_rule="log_first", prefer="max_m"):
    """Выбор сетки в выбранном диапазоне среди разных расстановок узлов и M.

    layout_rule: "log_first" — если годна хотя бы одна логарифмическая сетка, выбор только
    среди логарифмических, иначе среди всех; "all" — все расстановки на равных;
    "log_only" — только логарифмические. prefer — правило среди годных (см. choose).
    """
    logi = [i for i, g in enumerate(grids) if g.kind == "log"]
    if logi and (layout_rule == "log_only" or (layout_rule == "log_first" and any(grids[i].valid for i in logi))):
        k, w = choose([grids[i] for i in logi], tie, prefer=prefer)
        return logi[k], w
    w0 = []
    if layout_rule == "log_first" and logi:
        w0.append("ни одна логарифмическая сетка не прошла условия; сетка выбрана среди всех расстановок узлов")
    k, w = choose(grids, tie, prefer=prefer)
    return k, w0 + w


def range_candidates(rg_lo, rg_hi, factor=1.25, min_ratio=4.0, factor_max=1.1):
    """Пары (Rg_min, Rg_max) внутри [rg_lo, rg_hi]: Rg_min растёт с шагом factor,
    Rg_max убывает с более мелким шагом factor_max (верхний край решает больше)."""
    n_lo = int(np.floor(np.log(rg_hi / rg_lo) / np.log(factor))) + 1
    n_hi = int(np.floor(np.log(rg_hi / rg_lo) / np.log(factor_max))) + 1
    lows = rg_lo * factor ** np.arange(n_lo)
    highs = rg_hi / factor_max ** np.arange(n_hi)
    out = []
    for a in lows:
        for b in highs:
            if b / a >= min_ratio:
                out.append((float(a), float(b)))
    return out


def default_range(q):
    """Диапазон Rg по умолчанию, как в grid_generator.py: 0.5*Rg_B(q_max) ... 1.5*Rg_B(q_min),
    Rg_B(q) = pi/q/sqrt(5/3) (cast.Rg_Bragg)."""
    q = np.asarray(q, dtype=float)
    rgb = lambda x: np.pi / x / np.sqrt(5.0 / 3.0)
    return 0.5 * rgb(q.max()), 1.5 * rgb(q.min())


def autoselect(q, J, sigma, shape, eps, rg_min, rg_max, ms=DEFAULT_MS, layouts=DEFAULT_LAYOUTS,
               alphas=None, quad="spline", errdev_k=2.0, rise_slope=0.5, phi_range=(0.5, 2.0),
               impmin_max=0.05, edge_frac=0.05, tie=0.02, search_range=False, range_factor=1.25,
               range_factor_max=1.1, range_m=40, keep_f=False, range_rule="clarity", layout_rule="log_first",
               prefer="max_m", progress=None):
    """Полный автовыбор; progress(i, n, label) вызывается после каждой сетки.

    search_range=False: перебираются расстановки узлов и M в диапазоне [rg_min, rg_max].
    search_range=True: сначала перебираются диапазоны [Rg_min, Rg_max] внутри
    [rg_min, rg_max] (логарифмическая сетка из range_m узлов), выбирается лучший
    годный диапазон, затем в нём — расстановка узлов и M.
    """
    if alphas is None:
        alphas = alpha_grid(-10, 10, 10)
    LOG.info("автовыбор: форма %s, eps = %g; %d точек, q = %s нм^-1; диапазон Rg %.4g … %.4g нм%s; M = %s; "
             "расстановки: %s; правило расстановок %s, среди годных — %s; условия слайда: Phi в [%g, %g], "
             "IMPMIN <= %g, f_+ на краях <= %s; alpha: %d значений, %s; интегрирование по Rg: %s",
             shape, eps, np.size(q), _log.fmt_range(q), rg_min, rg_max,
             ("; перебор диапазонов: Rg_min x%g, Rg_max /%g, %d узлов" % (range_factor, range_factor_max, range_m))
             if search_range else " (без перебора диапазонов)", list(ms),
             ", ".join(grid_label(k_, p_, 0).split(",")[0] for k_, p_ in layouts), layout_rule, prefer,
             phi_range[0], phi_range[1], impmin_max, "—" if edge_frac is None else "%g" % edge_frac,
             np.size(alphas), _log.fmt_range(alphas), quad)
    warnings = []
    ranges = []
    if search_range:
        pairs = range_candidates(rg_min, rg_max, range_factor, factor_max=range_factor_max)
        total = len(pairs) + len(ms) * len(layouts)
        for i, (a, b) in enumerate(pairs):
            gr = GridResult("log", None, range_m, make_grid(a, b, range_m, "log"))
            gr.label = "%.3g–%.3g нм, %s" % (a, b, grid_label("log", None, range_m))
            evaluate_grid(gr, q, J, sigma, shape, eps, alphas, quad, errdev_k, rise_slope, keep_f=keep_f)
            judge(gr, phi_range, impmin_max, edge_frac)
            ranges.append(gr)
            if progress is not None:
                progress(i + 1, total, gr.label)
        if range_rule == "widest":
            k, w = choose_widest(ranges, tie)
        else:
            k, w = choose(ranges, tie, prefer_small_m=False)
        warnings += ["диапазон: " + s for s in w]
        rg_min, rg_max = float(ranges[k].rg[0]), float(ranges[k].rg[-1])
        n_valid = sum(1 for g in ranges if g.valid)
        cr = ranges[k]
        LOG.info("перебор диапазонов: %d пар, условия слайда выполнены у %d; выбран %.4g … %.4g нм (правило «%s»): "
                 "alpha = %.4g, Phi = %.4g, IMPMIN = %.4g, чёткость перегиба %.3f, f_+ на краях %.1f%% / %.1f%%",
                 len(ranges), n_valid, rg_min, rg_max, range_rule, cr.sol.alpha, cr.sol.phi, cr.sol.impmin,
                 cr.infl.clarity, 100 * cr.edge_lo, 100 * cr.edge_hi)
        if not cr.valid:
            LOG.warning("ни одна пара [Rg_min, Rg_max] не прошла все условия слайда: взят диапазон, где они нарушены "
                        "меньше всего (мера %.3f). Его нарушения: %s. Это «запасной» выбор — результат проверьте "
                        "по графикам Phi, Phi_+, X и по краям f_+.", cr.violation, "; ".join(cr.reasons))
    done = len(ranges)
    grids = candidate_grids(rg_min, rg_max, ms, layouts)
    for i, gr in enumerate(grids):
        evaluate_grid(gr, q, J, sigma, shape, eps, alphas, quad, errdev_k, rise_slope, keep_f=keep_f)
        judge(gr, phi_range, impmin_max, edge_frac)
        if progress is not None:
            progress(done + i + 1, done + len(grids), gr.label)
    k, w = choose_layout(grids, tie, layout_rule, prefer)
    res = AutoResult(grids, grids[k], warnings + w)
    res.ranges = ranges
    res.rg_range = (rg_min, rg_max)
    g = grids[k]
    LOG.info("сетки в диапазоне: %d, годных %d; выбрана %s: alpha = %.4g (%s, чёткость %.3f), Phi = %.4g, "
             "Phi_+ = %.4g, IMPMIN = %.4g, f_+ на краях %.1f%% / %.1f%%", len(grids),
             sum(1 for x in grids if x.valid), g.label, g.sol.alpha,
             "перегиб X" if g.infl.kind == "inflection" else "плечо X", g.infl.clarity, g.sol.phi, g.sol.phi_pos,
             g.sol.impmin, 100 * g.edge_lo, 100 * g.edge_hi)
    if not g.valid:
        LOG.warning("выбранная сетка не проходит условия слайда (%s): взята сетка с наименьшей мерой нарушений "
                    "(%.3f) — это «запасной» выбор, результат сомнителен", "; ".join(g.reasons), g.violation)
    a_all = np.asarray(alphas, dtype=float)
    if g.sol.alpha <= a_all.min() * 1.0001 or g.sol.alpha >= a_all.max() / 1.0001:
        LOG.warning("СПОРНО: выбранное alpha = %.4g на краю сетки alpha (%s) — перегиб X внутри сетки не найден; "
                    "расширьте сетку alpha в настройках", g.sol.alpha, _log.fmt_range(a_all))
    for s in res.warnings:
        LOG.warning("автовыбор: %s", s)
    return res
