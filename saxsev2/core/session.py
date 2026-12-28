# -*- coding: utf-8 -*-
"""Сеанс работы: всё, что делает мастер, без привязки к интерфейсу.

Оба интерфейса (tkinter и PyQt5) вызывают только этот класс, поэтому расчёты
и сохранение у них одинаковы. Порядок работы:
  load_data / make_demo -> set_shape -> run_autoselect -> (select_grid, set_alpha)
  -> solution, surface -> run_iterations (если учитывается интерференция) -> save.
"""
import io
import os
import datetime
import numpy as np

from . import config as CFG
from .autoselect import autoselect, default_range, GridResult, evaluate_grid, judge
from .dataio import load_data, Data, save_table
from .grids import make_grid, rel_deviation, QUAD_NAMES
from .kernel import kernel
from .models import MODELS, schulz_zimm, lognormal, intensity_exact, add_noise
from .srm import SRM, omega_matrix, alpha_grid
from .surface import specific_surface
from .iterative import iterate, iter_sigma
from .interference import autoselect_interference
from .shapes import SHAPES, SHAPE_NAMES
from .legacy import kernel_legacy
from . import log as _log
from .. import __version__

LOG = _log.get("session")


class Session(object):
    def __init__(self, ini_path=None):
        self.ini_path = ini_path
        self.cfg = CFG.load_config(ini_path)
        self.data = None
        self.true_f = None            # функция f(Rg) для демо-данных (для сравнения)
        self.shape = "ell"
        self.eps = 1.0
        self.interference = False
        self.auto = None              # AutoResult
        self.grid = None              # выбранная сетка (GridResult)
        self.sol = None               # решение при выбранном alpha
        self.alpha = None
        self.iter_steps = None
        self.iter_grid = None         # сетка, на которой шли итерации (второй проход — своя)
        self.iter_pass1 = None        # шаги первого прохода
        self.auto2 = None             # автовыбор по исправленной интенсивности (reselect = two)
        self.ifr = None               # самосогласованный выбор при интерференции (reselect = self)
        self.log = []

    # ------------------------------------------------------------ данные
    def note(self, text):
        self.log.append("%s  %s" % (datetime.datetime.now().strftime("%H:%M:%S"), text))
        LOG.info(text)

    def load_data(self, path, q_units="nm"):
        try:
            self.data = load_data(path, q_units)
        except Exception:
            LOG.exception("не удалось прочитать файл данных %s", path)
            raise
        self.true_f = None
        self.reset_results()
        d = self.data
        self.note("загружены данные %s (%s): %d точек, q = %s нм^-1, I = %s, S = %s" % (
            d.name, path, d.q.size, _log.fmt_range(d.q), _log.fmt_range(d.I), _log.fmt_range(d.sigma)))
        if not d.sigma_given:
            LOG.warning("СПОРНО: в файле нет столбца погрешностей — взято S = sqrt|I| (соглашение статьи 2012 года для "
                        "счёта фотонов). Если интенсивность в относительных единицах, такие S не имеют смысла: Phi и "
                        "условие Phi ~ 1 тогда сдвигаются на неизвестный множитель")
        if d.note:
            LOG.warning("данные: %s", d.note)
        rel = d.sigma / d.I
        LOG.info("относительная погрешность S/I: %s (медиана %.3g)", _log.fmt_range(rel), float(np.median(rel)))
        return self.data

    def make_demo(self, model="sz2012", params=None, shape="ell", eps=1.0, phi=0.0, noise_k=1.0, seed=0,
                  q_min=0.02, q_max=2.0, n_q=100):
        """Модельная интенсивность как в [КС2012]: распределение -> I(q) (с интерференцией при phi > 0) -> шум (31)."""
        params = params or {}
        if model == "sz2012":
            n, beta = float(params.get("n", 5.0)), float(params.get("beta", 0.4))
            fdist = lambda r: schulz_zimm(r, n, beta)
            title = "Шульц–Зимм n=%g, beta=%g нм^-1" % (n, beta)
        elif model == "lognormal":
            rg0, s = float(params.get("rg0", 12.5)), float(params.get("s", 0.3))
            fdist = lambda r: lognormal(r, rg0, s)
            title = "логнормальное, мода %g нм, ширина %g" % (rg0, s)
        else:
            title, fdist = MODELS[model]
        q = np.linspace(float(q_min), float(q_max), int(n_q))
        I = intensity_exact(q, fdist, shape, eps, phi=phi)
        J, S = add_noise(I, noise_k, seed)
        keep = J > 0
        name = "демо: %s, %s eps=%g, phi=%g, шум x%g" % (title, SHAPE_NAMES[shape], eps, phi, noise_k)
        self.data = Data(q[keep], J[keep], S[keep], name, True, "модельные данные (шум по формуле (31))")
        self.true_f = fdist
        self.demo_info = dict(model=model, params=params, shape=shape, eps=eps, phi=phi, noise_k=noise_k, seed=seed)
        self.reset_results()
        self.note("сгенерированы " + name)
        return self.data

    def reset_results(self):
        self.auto = None
        self.grid = None
        self.sol = None
        self.alpha = None
        self.iter_steps = None
        self.iter_grid = None
        self.iter_pass1 = None
        self.auto2 = None
        self.ifr = None

    def set_shape(self, shape, eps, interference=False, phi=None):
        if shape not in SHAPES:
            raise ValueError("форма должна быть одной из: " + ", ".join(SHAPES))
        eps = float(eps)
        if not (0.05 <= eps <= 20):
            raise ValueError("коэффициент анизометрии eps должен быть в пределах 0.05 ... 20")
        if interference and not (shape == "ell" and eps == 1.0):
            raise ValueError("итерационный метод с интерференцией — только для шаров (эллипсоид, eps = 1)")
        changed = (shape, eps) != (self.shape, self.eps)
        self.shape, self.eps, self.interference = shape, eps, bool(interference)
        if phi is not None:
            self.cfg.set("iterative", "phi", str(float(phi)))
        if changed:
            self.reset_results()
        LOG.info("форма частиц: %s, eps = %g; интерференция: %s%s", SHAPE_NAMES[shape], eps,
                 "учитывается" if interference else "нет",
                 (", phi = %s" % self.cfg.get("iterative", "phi")) if interference else "")

    # ------------------------------------------------------------ настройки
    def rg_range(self):
        lo, hi = default_range(self.data.q)
        a = self.cfg.get("grid", "rg_min").strip().lower()
        b = self.cfg.get("grid", "rg_max").strip().lower()
        return (lo if a == "auto" else float(a)), (hi if b == "auto" else float(b))

    def alphas(self):
        c = self.cfg
        return alpha_grid(c.getfloat("alpha", "start"), c.getfloat("alpha", "end"), c.getint("alpha", "per_decade"))

    def reselect_mode(self):
        """self | two | no (см. [iterative] reselect в config.py); старое yes означает two."""
        v = self.cfg.get("iterative", "reselect").strip().lower()
        return {"yes": "two", "true": "two", "1": "two", "false": "no", "0": "no"}.get(v, v)

    def iter_kwargs(self):
        c = self.cfg
        return dict(n_iter=c.getint("iterative", "n_iter"), n_avg=c.getint("iterative", "n_avg"),
                    n_cycles=c.getint("iterative", "n_cycles"), tol=c.getfloat("iterative", "tol"),
                    s_norm=c.get("iterative", "s_norm").strip(), sigma_mode=c.get("iterative", "sigma_mode").strip())

    def _rule_text(self, section, key):
        """Описание выбранного правила словами (для отчёта)."""
        keys, texts = {"layout_rule": (CFG.LAYOUT_RULE_KEYS, CFG.LAYOUT_RULE_TEXT),
                       "prefer": (CFG.PREFER_KEYS, CFG.PREFER_TEXT),
                       "sigma_mode": (CFG.SIGMA_MODE_KEYS, CFG.SIGMA_MODE_TEXT)}[key]
        v = self.cfg.get(section, key).strip()
        return texts[keys.index(v)] if v in keys else v

    def selection_kwargs(self):
        c = self.cfg
        return dict(phi_range=(c.getfloat("selection", "phi_min"), c.getfloat("selection", "phi_max")),
                    impmin_max=c.getfloat("selection", "impmin_max"),
                    edge_frac=c.getfloat("selection", "edge_frac"),
                    tie=c.getfloat("selection", "tie"),
                    rise_slope=c.getfloat("selection", "rise_slope"),
                    errdev_k=c.getfloat("errdev", "k"),
                    quad=c.get("quadrature", "method").strip(),
                    layout_rule=c.get("grid", "layout_rule").strip(),
                    prefer=c.get("selection", "prefer").strip())

    # ------------------------------------------------------------ расчёт
    def run_autoselect(self, progress=None):
        if self.data is None:
            raise RuntimeError("сначала загрузите данные")
        c = self.cfg
        search = c.getboolean("grid", "search_range")
        mode = self.reselect_mode()
        self.ifr = None
        if self.interference and mode == "self":
            # самосогласованный выбор (interference.py): диапазон проверяется по своей I_iter
            lo, hi = self.rg_range()
            self.ifr = autoselect_interference(
                self.data.q, self.data.I, self.data.sigma, self.shape, self.eps, lo, hi,
                c.getfloat("iterative", "phi"), self.alphas(), iter_kw=self.iter_kwargs(),
                ms=CFG.parse_ints(c.get("grid", "m_list")), layouts=CFG.parse_layouts(c.get("grid", "layouts")),
                range_factor=c.getfloat("iterative", "range_factor"), range_m=c.getint("grid", "range_m"),
                progress=progress, **self.selection_kwargs())
            self.auto = self.ifr.final
            self.auto.warnings = list(self.ifr.warnings)
            self.select_grid(self.ifr.grid)
            self.note("автовыбор с интерференцией: диапазон %s, сетка %s, alpha = %.4g" % (
                self.ifr.chosen_range.label.split(",")[0], self.grid.label, self.alpha))
            return self.auto
        if self.interference and mode == "two":
            # первый проход двухпроходной схемы: диапазон по данным с интерференцией не ищется
            search = False
        self.auto = self._autoselect(self.data.I, self.data.sigma, search, progress)
        self.select_grid(self.auto.chosen)
        self.note("автовыбор: %s, alpha = %.4g" % (self.grid.label, self.alpha))
        return self.auto

    def _autoselect(self, J, sigma, search, progress=None):
        lo, hi = self.rg_range()
        c = self.cfg
        return autoselect(self.data.q, J, sigma, self.shape, self.eps, lo, hi,
                          ms=CFG.parse_ints(c.get("grid", "m_list")),
                          layouts=CFG.parse_layouts(c.get("grid", "layouts")),
                          alphas=self.alphas(), search_range=search,
                          range_factor=c.getfloat("grid", "range_factor"),
                          range_m=c.getint("grid", "range_m"), progress=progress, **self.selection_kwargs())

    def select_grid(self, gr):
        self.grid = gr
        self.set_alpha(gr.infl.alpha)

    def set_alpha(self, alpha):
        self.alpha = float(alpha)
        self.sol = self.grid.srm.solve(self.alpha)
        self.iter_steps = None
        return self.sol

    def surface(self):
        return specific_surface(self.grid.rg, self.sol.fpos, self.sol.df, self.shape, self.eps,
                                self.selection_kwargs()["quad"])

    def _delta(self, rg, fpos):
        """delta (32), %: на подробной общей сетке по диапазону Rg по умолчанию; найденное f_+ между узлами —
        по прямой, вне сетки — ноль (потеря хвоста тоже считается ошибкой). Так же — в tests/."""
        lo, hi = default_range(self.data.q)
        ref = np.exp(np.linspace(np.log(min(lo, rg[0])), np.log(max(hi, rg[-1])), 4000))
        ft = self.true_f(ref)
        fe = np.interp(ref, rg, np.clip(fpos, 0, None), left=0.0, right=0.0)
        return 100.0 * rel_deviation(ref, ft, fe)

    def delta_true(self, f=None):
        """Отклонение (32) от исходного распределения (только для демо-данных), в %."""
        if self.true_f is None or self.grid is None:
            return None
        return self._delta(self.grid.rg, self.sol.fpos if f is None else f)

    def run_iterations(self, progress=None):
        """Итерационный метод на выбранных сетке и alpha; при reselect = two — второй проход."""
        c = self.cfg
        if not self.interference:
            raise RuntimeError("итерации нужны только при учёте интерференции")
        phi = c.getfloat("iterative", "phi")
        kw = self.iter_kwargs()
        d, g = self.data, self.grid
        steps = iterate(d.q, d.I, d.sigma, g.rg, g.srm.K, g.srm.Om, self.alpha, phi, progress=progress, **kw)
        self.iter_pass1, self.iter_grid, self.iter_steps, self.auto2 = steps, g, steps, None
        self.note("итерации, проход 1: %d записей на сетке %s" % (len(steps), g.label))
        if self.reselect_mode() == "two":
            from .py_vrij import structure_factor
            S = structure_factor(d.q, g.rg, steps[-1].fpos, phi, norm=kw["s_norm"])
            J_corr = d.I / S
            sig_corr = iter_sigma(d.sigma, J_corr, S, kw["sigma_mode"])
            self.auto2 = self._autoselect(J_corr, sig_corr, c.getboolean("grid", "search_range"), progress)
            g2 = self.auto2.chosen
            steps2 = iterate(d.q, d.I, d.sigma, g2.rg, g2.srm.K, g2.srm.Om, g2.infl.alpha, phi,
                             progress=progress, **kw)
            self.iter_grid, self.iter_steps = g2, steps2
            self.iter_alpha = g2.infl.alpha
            self.note("итерации, проход 2: сетка %s, alpha = %.4g, %d записей" % (g2.label, g2.infl.alpha, len(steps2)))
        else:
            self.iter_alpha = self.alpha
        return self.iter_steps

    def iter_surface(self):
        """S/V итогового распределения итераций."""
        st = self.iter_steps[-1]
        return specific_surface(self.iter_grid.rg, st.fpos, st.df, self.shape, self.eps,
                                self.selection_kwargs()["quad"])

    def iter_delta_true(self):
        if self.true_f is None or not self.iter_steps:
            return None
        return self._delta(self.iter_grid.rg, self.iter_steps[-1].fpos)

    # ------------------------------------------------------------ сохранение
    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        written = []
        d, g, s = self.data, self.grid, self.sol
        path = os.path.join(folder, "распределение.txt")
        save_table(path, [g.rg, s.f, s.df, s.fpos],
                   "Rg_нм f(Rg) Delta_f f_plus | сетка: %s; alpha = %.6g" % (g.label, self.alpha))
        written.append(path)
        path = os.path.join(folder, "интенсивность.txt")
        save_table(path, [d.q, d.I, d.sigma, s.I, s.Ipos], "q_нм^-1 J S I(f) I(f_plus)")
        written.append(path)
        cur = g.curves
        path = os.path.join(folder, "кривые_alpha.txt")
        save_table(path, [cur["alpha"], cur["phi"], cur["phi_pos"], cur["X"], cur["impmin"], cur["errdev"]],
                   "alpha Phi Phi_plus X IMPMIN ERRDEV")
        written.append(path)
        if self.auto is not None:
            path = os.path.join(folder, "сетки.txt")
            with io.open(path, "w", encoding="utf-8") as fh:
                fh.write("# сетка\talpha\tPhi\tPhi_plus\tIMPMIN\tчёткость\tгодна\tпричины\n")
                for gr in list(getattr(self.auto, "ranges", [])) + list(self.auto.grids):
                    sm = gr.summary()
                    fh.write("%s\t%.6g\t%.6g\t%.6g\t%.6g\t%.4f\t%s\t%s\n" % (
                        sm["label"], sm["alpha"], sm["phi"], sm["phi_pos"], sm["impmin"], sm["clarity"],
                        "да" if sm["valid"] else "нет", sm["reasons"]))
            written.append(path)
        if self.ifr is not None:
            # диапазоны, проверенные каждый по своей исправленной интенсивности (reselect = self)
            path = os.path.join(folder, "диапазоны_интерференция.txt")
            with io.open(path, "w", encoding="utf-8") as fh:
                fh.write("# выбран: %s (уровень %d: 0 — все условия, 1 — ослабленные, 2 — меньше всего нарушений)\n" % (
                    self.ifr.chosen_range.label, self.ifr.level))
                fh.write("# диапазон\talpha_итераций\talpha_по_I_iter\tPhi\tPhi_plus\tIMPMIN\tчёткость\tгоден\tпричины\n")
                for gr in self.ifr.ranges:
                    sm = gr.summary()
                    fh.write("%s\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t%.4f\t%s\t%s\n" % (
                        sm["label"], gr.alpha_iter, sm["alpha"], sm["phi"], sm["phi_pos"], sm["impmin"], sm["clarity"],
                        "да" if sm["valid"] else "нет", sm["reasons"]))
            written.append(path)
        if self.iter_steps:
            path = os.path.join(folder, "итерации.txt")
            cols = [self.iter_grid.rg] + [st.fpos for st in self.iter_steps]
            save_table(path, cols, "Rg_нм " + " ".join("шаг%d_%s" % (st.number, st.kind) for st in self.iter_steps))
            written.append(path)
        path = os.path.join(folder, "отчёт.txt")
        with io.open(path, "w", encoding="utf-8") as fh:
            fh.write(self.report_text())
        written.append(path)
        path = os.path.join(folder, "saxsev2.ini")
        with io.open(path, "w", encoding="utf-8") as fh:
            self.cfg.write(fh)
        written.append(path)
        self.note("сохранено в %s: %d файлов (%s) и журнал.txt" % (
            folder, len(written), ", ".join(os.path.basename(x) for x in written)))
        path = os.path.join(folder, "журнал.txt")
        with io.open(path, "w", encoding="utf-8") as fh:
            fh.write("# журнал этого запуска SAXSEV %s (полный журнал: %s)\n" % (__version__, _log.path() or "—"))
            fh.write(_log.session_text())
        written.append(path)
        return written

    def report_text(self):
        d, g, s = self.data, self.grid, self.sol
        sv, dsv = self.surface()
        lines = ["SAXSEV %s — отчёт, %s" % (__version__, datetime.datetime.now().strftime("%Y-%m-%d %H:%M")), "",
                 "Данные: %s, %d точек, q = %.4g ... %.4g нм^-1" % (d.name, d.q.size, d.q.min(), d.q.max())]
        if d.note:
            lines.append("  " + d.note)
        lines.append("Журнал (ошибки, предупреждения, спорные места): %s; строки этого запуска — журнал.txt" % (
            _log.path() or "файл не открыт"))
        lines += ["Форма частиц: %s, eps = %g" % (SHAPE_NAMES[self.shape], self.eps),
                  "Интегрирование по Rg: %s" % QUAD_NAMES.get(self.selection_kwargs()["quad"], ""),
                  "Сетка: %s, Rg = %.4g ... %.4g нм" % (g.label, g.rg[0], g.rg[-1]),
                  "Правило выбора сетки: %s; среди прошедших — %s" % (self._rule_text("grid", "layout_rule"),
                                                                    self._rule_text("selection", "prefer")),
                  "alpha = %.6g (перегиб X: %s, чёткость %.3f)" % (self.alpha, g.infl.kind, g.infl.clarity),
                  "Phi = %.4g, Phi_+ = %.4g, IMPMIN = %.4g, ERRDEV = %.4g" % (s.phi, s.phi_pos, s.impmin, s.errdev),
                  "S/V = %.5g +- %.3g нм^-1 = %.5g +- %.3g м^2/см^3" % (sv, dsv, 1000 * sv, 1000 * dsv)]
        dt = self.delta_true()
        if dt is not None:
            lines.append("Отклонение от исходного распределения delta = %.3g %%" % dt)
        if self.auto is not None and self.auto.warnings:
            lines += ["", "Предупреждения:"] + ["  - " + w for w in self.auto.warnings]
        if self.iter_steps:
            lines += ["", "Итерации (phi = %s, структурный фактор: %s, погрешности: %s):" % (
                self.cfg.get("iterative", "phi"), self.cfg.get("iterative", "s_norm"), self._rule_text("iterative", "sigma_mode"))]
            if self.ifr is not None:
                cr = self.ifr.chosen_range
                lines.append("  сетка выбрана самосогласованно: диапазон %.4g ... %.4g нм проверен по своей исправленной "
                             "интенсивности (%s)" % (cr.rg[0], cr.rg[-1], ["все условия выполнены", "по ослабленным условиям",
                                                                     "условия нарушены меньше всего"][self.ifr.level]))
            if self.auto2 is not None:
                lines.append("  второй проход: сетка %s, alpha = %.4g (выбраны по исправленной интенсивности)" % (
                    self.iter_grid.label, self.iter_alpha))
            svi, dsvi = self.iter_surface()
            lines.append("  итоговое распределение: S/V = %.5g +- %.3g нм^-1" % (svi, dsvi))
            dti = self.iter_delta_true()
            if dti is not None:
                lines.append("  отклонение итогового распределения от исходного delta = %.3g %%" % dti)
            for st in self.iter_steps:
                lines.append("  шаг %d (%s): delta к предыдущему = %s" % (
                    st.number, st.kind, "—" if not np.isfinite(st.delta_prev) else "%.3g %%" % (100 * st.delta_prev)))
        lines += ["", "Журнал:"] + ["  " + x for x in self.log]
        return "\n".join(lines) + "\n"
