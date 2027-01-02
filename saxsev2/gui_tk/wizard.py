# -*- coding: utf-8 -*-
"""Мастер SAXSEV 3 на tkinter: семь шагов «Назад / Далее».

1. Данные (файл или демо)   2. Форма частиц   3. Сетка и настройки   4. Автовыбор
5. Результат   6. Итерации (если учитывается интерференция)   7. Сохранение

Все расчёты делает saxsev2.core.session.Session; долгие расчёты идут в отдельном
потоке, окно при этом не замирает, а внизу видна полоса хода.
"""
import os
import sys
import queue
import threading
import traceback

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure                                         # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402

from .. import __version__                                                   # noqa: E402
from .. import plots                                                         # noqa: E402
from ..core.session import Session                                           # noqa: E402
from ..core.shapes import SHAPES, SHAPE_NAMES                                # noqa: E402
from ..core.grids import QUAD_METHODS, QUAD_NAMES                            # noqa: E402
from ..core import config as CFG                                             # noqa: E402
from ..core import log as _log                                               # noqa: E402

LOG = _log.get("gui")

STEPS = (("data", "1. Данные"), ("shape", "2. Форма частиц"), ("range", "3. Сетка и настройки"),
         ("auto", "4. Автовыбор сетки и α"), ("result", "5. Результат"), ("iter", "6. Итерации"),
         ("save", "7. Сохранение"))

LAYOUT_CHOICES = (("log", "логарифмическая"), ("lin", "равномерная"), ("pow0.5", "степенная p=0.5"),
                  ("pow0.75", "степенная p=0.75"), ("pow1.5", "степенная p=1.5"),
                  ("pow2", "степенная p=2"), ("pow3", "степенная p=3"))

DEMO_MODELS = (("sz2012", "Шульц–Зимм, как в статье 2012 года"), ("lognormal", "логнормальное"),
               ("narrow", "узкое (Шульц–Зимм n=20)"), ("wide", "широкое (Шульц–Зимм n=2)"),
               ("bimodal", "двугорбое (6 и 20 нм)"))


# замены для систем, где шрифт окон не содержит греческих букв (Tk без Xft на Linux)
_ASCII = (("Φ₊", "Phi+"), ("Φ", "Phi"), ("α", "alpha"), ("Δ", "Delta"), ("δ", "delta"), ("φ", "phi"),
          ("ε", "eps"), ("σ", "sigma"), ("β", "beta"), ("₊", "+"), ("₀", "0"), ("⁻¹", "^-1"), ("²", "^2"),
          ("³", "^3"), ("√", "sqrt"), ("≈", "~"), ("±", "+-"), ("·", "*"), ("Å", "A"), ("–", "-"), ("…", "..."),
          ("≤", "<="), ("≥", ">="))


def show_error(title, message, **kw):
    """Сообщение об ошибке в окне — и та же строка в журнал."""
    LOG.error("%s: %s", title, message)
    return messagebox.showerror(title, message, **kw)


def open_path(path):
    """Открыть файл программой по умолчанию (PDF — просмотрщиком, журнал — блокнотом)."""
    import subprocess
    if sys.platform.startswith("win"):
        os.startfile(path)                                             # noqa: Windows
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


def to_ascii(text):
    for a, b in _ASCII:
        text = text.replace(a, b)
    return text


def ffloat(text, name, lo=None, hi=None):
    """Число из поля ввода с понятной ошибкой."""
    try:
        v = float(str(text).replace(",", "."))
    except ValueError:
        raise ValueError("«%s»: нужно число, а введено %r" % (name, text))
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError("«%s» должно быть в пределах %s ... %s" % (name, lo, hi))
    return v


class PlotPanel(ttk.Frame):
    """Рисунок matplotlib с панелью инструментов (увеличение, сдвиг, сохранение)."""

    def __init__(self, parent, figsize=(7, 5)):
        ttk.Frame.__init__(self, parent)
        self.fig = Figure(figsize=figsize, dpi=96)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        bar = ttk.Frame(self)
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.toolbar = NavigationToolbar2Tk(self.canvas, bar)
        self.toolbar.update()

    def draw(self):
        self.canvas.draw_idle()


class Step(ttk.Frame):
    title = ""
    hint = ""

    def __init__(self, parent, app):
        ttk.Frame.__init__(self, parent, padding=8)
        self.app = app
        self.s = app.session

    def enter(self):
        pass

    def leave(self):
        """True — можно идти дальше; иначе показать сообщение и вернуть False."""
        return True


# ------------------------------------------------------------------------------------------ шаг 1
class StepData(Step):
    title = "Данные"
    hint = ("Откройте файл с колонками q, I, [S] (q в нм⁻¹ или Å⁻¹) или сгенерируйте модельные данные "
            "кнопкой «Демо» — так проверяется работа программы на известном распределении.")

    def __init__(self, parent, app):
        Step.__init__(self, parent, app)
        top = ttk.Frame(self)
        top.pack(fill=tk.X)
        ttk.Button(top, text="Открыть файл данных…", command=self.open_file).pack(side=tk.LEFT)
        ttk.Button(top, text="Демо: модельные данные…", command=self.demo).pack(side=tk.LEFT, padx=6)
        ttk.Label(top, text="   единицы q в файле:").pack(side=tk.LEFT)
        self.units = tk.StringVar(value="nm")
        ttk.Radiobutton(top, text="нм⁻¹", variable=self.units, value="nm").pack(side=tk.LEFT)
        ttk.Radiobutton(top, text="Å⁻¹", variable=self.units, value="A").pack(side=tk.LEFT)
        self.info = ttk.Label(self, text="Данные не загружены.", justify=tk.LEFT)
        self.info.pack(fill=tk.X, pady=6)
        self.plot = PlotPanel(self, (8, 4.5))
        self.plot.pack(fill=tk.BOTH, expand=True)
        plots.plot_data(self.plot.fig, None)
        self.plot.draw()

    def refresh(self):
        d = self.s.data
        if d is None:
            return
        txt = "%s: %d точек, q = %.4g … %.4g нм⁻¹, I = %.3g … %.3g" % (d.name, d.q.size, d.q.min(), d.q.max(),
                                                                       d.I.min(), d.I.max())
        if d.note:
            txt += "\n" + d.note
        self.info.config(text=txt)
        plots.plot_data(self.plot.fig, d)
        self.plot.draw()

    def open_file(self):
        path = filedialog.askopenfilename(title="Файл данных", filetypes=[("текст", "*.txt *.dat *.csv"),
                                                                           ("все файлы", "*.*")])
        if not path:
            return
        try:
            self.s.load_data(path, self.units.get())
        except Exception as exc:
            show_error("Чтение данных", str(exc))
            return
        self.refresh()
        self.app.status("Загружено: %s" % os.path.basename(path))

    def demo(self):
        DemoDialog(self.app, self)

    def leave(self):
        if self.s.data is None:
            messagebox.showwarning("Данные", "Сначала откройте файл данных или сгенерируйте демо.")
            return False
        return True


class DemoDialog(tk.Toplevel):
    """Модельная интенсивность по заданному распределению, форме и шуму, как в статье 2012 года."""

    def __init__(self, app, step):
        tk.Toplevel.__init__(self, app)
        self.app, self.step = app, step
        self.title("Демо: модельные данные")
        self.transient(app)
        f = ttk.Frame(self, padding=10)
        f.pack(fill=tk.BOTH, expand=True)
        r = 0
        ttk.Label(f, text="Распределение f(Rg):").grid(row=r, column=0, sticky="w")
        self.model = ttk.Combobox(f, state="readonly", width=38, values=[t for _, t in DEMO_MODELS])
        self.model.current(0)
        self.model.grid(row=r, column=1, columnspan=3, sticky="w")
        r += 1
        self.vars = {}
        for name, label, val in (("n", "n (Шульц–Зимм)", "5"), ("beta", "β, нм⁻¹ (Шульц–Зимм)", "0.4"),
                                 ("rg0", "мода, нм (логнормальное)", "12.5"), ("s", "ширина (логнормальное)", "0.3"),
                                 ("eps", "анизометрия ε", "1"), ("phi", "объёмная доля φ (0 — без интерференции)", "0"),
                                 ("noise", "шум: S = k·√I, k =", "1"), ("seed", "номер варианта шума", "0"),
                                 ("qmin", "q_min, нм⁻¹", "0.02"), ("qmax", "q_max, нм⁻¹", "2"), ("nq", "число точек", "100")):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w")
            v = tk.StringVar(value=val)
            ttk.Entry(f, textvariable=v, width=10).grid(row=r, column=1, sticky="w")
            self.vars[name] = v
            r += 1
        ttk.Label(f, text="Форма частиц:").grid(row=r, column=0, sticky="w")
        self.shape = ttk.Combobox(f, state="readonly", values=[SHAPE_NAMES[s] for s in SHAPES], width=20)
        self.shape.current(0)
        self.shape.grid(row=r, column=1, sticky="w")
        r += 1
        ttk.Label(f, text="При φ > 0 считается интенсивность с интерференцией (Перкус–Йевик) — только для шаров "
                          "(эллипсоид, ε = 1).", wraplength=420, foreground="#555").grid(row=r, column=0, columnspan=3,
                                                                                         sticky="w", pady=6)
        r += 1
        ttk.Button(f, text="Сгенерировать", command=self.make).grid(row=r, column=0, pady=6, sticky="w")
        ttk.Button(f, text="Закрыть", command=self.destroy).grid(row=r, column=1, pady=6, sticky="w")

    def make(self):
        try:
            v = dict((k, x.get()) for k, x in self.vars.items())
            model = DEMO_MODELS[self.model.current()][0]
            shape = SHAPES[self.shape.current()]
            params = dict(n=ffloat(v["n"], "n", 0.5, 100), beta=ffloat(v["beta"], "β", 1e-3, 100),
                          rg0=ffloat(v["rg0"], "мода", 0.1, 1e4), s=ffloat(v["s"], "ширина", 0.01, 3))
            eps = ffloat(v["eps"], "ε", 0.05, 20)
            phi = ffloat(v["phi"], "φ", 0, 0.6)
            if phi > 0 and not (shape == "ell" and eps == 1.0):
                raise ValueError("интерференция считается только для шаров: эллипсоид с ε = 1")
            self.app.session.make_demo(model, params, shape, eps, phi, ffloat(v["noise"], "k", 0, 100),
                                       int(ffloat(v["seed"], "номер варианта", 0)), ffloat(v["qmin"], "q_min", 1e-4),
                                       ffloat(v["qmax"], "q_max", 1e-3), int(ffloat(v["nq"], "число точек", 10, 5000)))
        except Exception as exc:
            show_error("Демо", str(exc), parent=self)
            return
        # подставить форму и интерференцию в шаг 2
        st = self.app.steps["shape"]
        st.shape.set(shape)
        st.eps.set(str(eps))
        st.inter.set(phi > 0)
        st.phi.set(str(phi if phi > 0 else 0.1))
        st.update_inter()
        self.step.refresh()
        self.app.status("Сгенерированы модельные данные")
        self.destroy()


# ------------------------------------------------------------------------------------------ шаг 2
class StepShape(Step):
    title = "Форма частиц"
    hint = "Выберите форму и анизометрию частиц, для которых строится ядро уравнения."

    def __init__(self, parent, app):
        Step.__init__(self, parent, app)
        self.shape = tk.StringVar(value="ell")
        descr = {"ell": "эллипсоид вращения с полуосями a, a, ε·a",
                 "cil": "прямой круговой цилиндр диаметра D и высоты ε·D",
                 "par": "прямоугольный параллелепипед со сторонами a, a, ε·a"}
        box = ttk.LabelFrame(self, text="Форма", padding=8)
        box.pack(fill=tk.X)
        for s in SHAPES:
            ttk.Radiobutton(box, text="%s — %s" % (SHAPE_NAMES[s], descr[s]), variable=self.shape, value=s,
                            command=self.update_inter).pack(anchor="w")
        row = ttk.Frame(self)
        row.pack(fill=tk.X, pady=8)
        ttk.Label(row, text="Коэффициент анизометрии ε (1 — шар, куб или цилиндр с высотой, равной диаметру):").pack(
            side=tk.LEFT)
        self.eps = tk.StringVar(value="1")
        e = ttk.Entry(row, textvariable=self.eps, width=8)
        e.pack(side=tk.LEFT, padx=4)
        e.bind("<KeyRelease>", lambda ev: self.update_inter())
        box2 = ttk.LabelFrame(self, text="Интерференция", padding=8)
        box2.pack(fill=tk.X)
        self.inter = tk.BooleanVar(value=False)
        self.cb = ttk.Checkbutton(box2, text="Учитывать интерференцию: после выбора сетки и α выполнить итерационный "
                                             "метод (статья 2022 года)", variable=self.inter, command=self.update_inter)
        self.cb.pack(anchor="w")
        row2 = ttk.Frame(box2)
        row2.pack(anchor="w", pady=4)
        ttk.Label(row2, text="объёмная доля частиц φ:").pack(side=tk.LEFT)
        self.phi = tk.StringVar(value="0.1")
        self.phi_entry = ttk.Entry(row2, textvariable=self.phi, width=8)
        self.phi_entry.pack(side=tk.LEFT, padx=4)
        row3 = ttk.Frame(box2)
        row3.pack(anchor="w", pady=2)
        ttk.Label(row3, text="как выбирать сетку:").pack(side=tk.LEFT)
        self.resel = ttk.Combobox(row3, state="readonly", width=88, values=list(CFG.RESELECT_TEXT))
        mode = self.s.reselect_mode()
        self.resel.current(CFG.RESELECT_KEYS.index(mode) if mode in CFG.RESELECT_KEYS else 0)
        self.resel.pack(side=tk.LEFT, padx=4)
        self.inter_note = ttk.Label(box2, text="", foreground="#555")
        self.inter_note.pack(anchor="w")
        self.update_inter()

    def update_inter(self):
        try:
            sphere = self.shape.get() == "ell" and float(self.eps.get().replace(",", ".")) == 1.0
        except ValueError:
            sphere = False
        if not sphere:
            self.inter.set(False)
            self.cb.state(["disabled"])
            self.inter_note.config(text="Итерационный метод есть только для шаров (эллипсоид, ε = 1).")
        else:
            self.cb.state(["!disabled"])
            self.inter_note.config(text="")
        self.phi_entry.state(["!disabled"] if self.inter.get() else ["disabled"])
        self.resel.state(["!disabled"] if self.inter.get() else ["disabled"])

    def leave(self):
        try:
            eps = ffloat(self.eps.get(), "ε", 0.05, 20)
            phi = ffloat(self.phi.get(), "φ", 1e-6, 0.6) if self.inter.get() else None
            self.s.set_shape(self.shape.get(), eps, self.inter.get(), phi)
            self.s.cfg.set("iterative", "reselect", CFG.RESELECT_KEYS[max(0, self.resel.current())])
        except Exception as exc:
            show_error("Форма частиц", str(exc))
            return False
        return True


# ------------------------------------------------------------------------------------------ шаг 3
class StepRange(Step):
    title = "Сетка и настройки"
    hint = ("Диапазон Rg и способы перебора сеток. По умолчанию программа сама ищет диапазон, где выполняются "
            "условия слайда (Φ ≈ 1, Φ₊ ≈ Φ, распределение умещается в диапазон), затем расстановку и число узлов.")

    def __init__(self, parent, app):
        Step.__init__(self, parent, app)
        c = self.s.cfg
        self.v = {}
        g1 = ttk.LabelFrame(self, text="Диапазон радиусов инерции", padding=8)
        g1.pack(fill=tk.X)
        self._entry(g1, "rg_min", "Rg_min, нм (auto — по q_max):", c.get("grid", "rg_min"), 0)
        self._entry(g1, "rg_max", "Rg_max, нм (auto — по q_min):", c.get("grid", "rg_max"), 1)
        self.auto_lbl = ttk.Label(g1, text="", foreground="#555")
        self.auto_lbl.grid(row=0, column=2, rowspan=2, sticky="w", padx=10)
        self.search = tk.BooleanVar(value=c.getboolean("grid", "search_range"))
        ttk.Checkbutton(g1, text="искать диапазон [Rg_min, Rg_max] внутри заданного автоматически",
                        variable=self.search).grid(row=2, column=0, columnspan=3, sticky="w")
        g2 = ttk.LabelFrame(self, text="Сетки в выбранном диапазоне", padding=8)
        g2.pack(fill=tk.X, pady=6)
        self._entry(g2, "m_list", "числа узлов M (через запятую):", c.get("grid", "m_list"), 0, width=16)
        ttk.Label(g2, text="расстановки узлов:").grid(row=1, column=0, sticky="w")
        chosen = [x.strip() for x in c.get("grid", "layouts").split(",")]
        self.lay = {}
        fr = ttk.Frame(g2)
        fr.grid(row=1, column=1, columnspan=3, sticky="w")
        for i, (key, lab) in enumerate(LAYOUT_CHOICES):
            v = tk.BooleanVar(value=key in chosen)
            ttk.Checkbutton(fr, text=lab, variable=v).grid(row=i // 4, column=i % 4, sticky="w", padx=4)
            self.lay[key] = v
        ttk.Label(g2, text="интегрирование по Rg:").grid(row=2, column=0, sticky="w")
        self.quad = ttk.Combobox(g2, state="readonly", values=[QUAD_NAMES[m] for m in QUAD_METHODS], width=40)
        self.quad.current(QUAD_METHODS.index(c.get("quadrature", "method").strip()))
        self.quad.grid(row=2, column=1, sticky="w")
        ttk.Label(g2, text="выбор среди расстановок:").grid(row=3, column=0, sticky="w")
        self.lrule = ttk.Combobox(g2, state="readonly", values=list(CFG.LAYOUT_RULE_TEXT), width=80)
        v = c.get("grid", "layout_rule").strip()
        self.lrule.current(CFG.LAYOUT_RULE_KEYS.index(v) if v in CFG.LAYOUT_RULE_KEYS else 0)
        self.lrule.grid(row=3, column=1, columnspan=3, sticky="w")
        ttk.Label(g2, text="из прошедших условия брать:").grid(row=4, column=0, sticky="w")
        self.prefer = ttk.Combobox(g2, state="readonly", values=list(CFG.PREFER_TEXT), width=80)
        v = c.get("selection", "prefer").strip()
        self.prefer.current(CFG.PREFER_KEYS.index(v) if v in CFG.PREFER_KEYS else 0)
        self.prefer.grid(row=4, column=1, columnspan=3, sticky="w")
        g3 = ttk.LabelFrame(self, text="Параметр регуляризации и условия годности сетки", padding=8)
        g3.pack(fill=tk.X)
        self._entry(g3, "a_start", "lg α от:", c.get("alpha", "start"), 0)
        self._entry(g3, "a_end", "lg α до:", c.get("alpha", "end"), 1)
        self._entry(g3, "a_pd", "значений на декаду:", c.get("alpha", "per_decade"), 2)
        self._entry(g3, "phi_min", "Φ в перегибе не меньше:", c.get("selection", "phi_min"), 0, col=2)
        self._entry(g3, "phi_max", "Φ в перегибе не больше:", c.get("selection", "phi_max"), 1, col=2)
        self._entry(g3, "impmin_max", "IMPMIN не больше:", c.get("selection", "impmin_max"), 2, col=2)
        self._entry(g3, "edge_frac", "f₊ на краях не больше (доля max):", c.get("selection", "edge_frac"), 0, col=4)
        self._entry(g3, "tie", "равная чёткость в пределах:", c.get("selection", "tie"), 1, col=4)
        self._entry(g3, "rise_slope", "начало роста Φ: наклон >", c.get("selection", "rise_slope"), 2, col=4)
        self._entry(g3, "errdev_k", "ERRDEV: k (2 или 3):", c.get("errdev", "k"), 3, col=0)
        ttk.Button(self, text="Сохранить эти настройки в файл…", command=self.save_ini).pack(anchor="w", pady=6)

    def _entry(self, parent, key, label, value, row, col=0, width=8):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w")
        v = tk.StringVar(value=value)
        ttk.Entry(parent, textvariable=v, width=width).grid(row=row, column=col + 1, sticky="w", padx=4)
        self.v[key] = v

    def enter(self):
        if self.s.data is not None:
            from ..core.autoselect import default_range
            lo, hi = default_range(self.s.data.q)
            self.auto_lbl.config(text="по данным: auto = %.3g … %.3g нм" % (lo, hi))

    def apply(self):
        c, v = self.s.cfg, self.v
        for key in ("rg_min", "rg_max"):
            t = v[key].get().strip().lower()
            if t != "auto":
                ffloat(t, key, 1e-3, 1e5)
            c.set("grid", key, t)
        lo_hi = self.s.rg_range()
        if lo_hi[0] >= lo_hi[1]:
            raise ValueError("Rg_min должен быть меньше Rg_max")
        c.set("grid", "search_range", "yes" if self.search.get() else "no")
        ms = CFG.parse_ints(v["m_list"].get())
        if not ms or min(ms) < 5:
            raise ValueError("числа узлов M — целые не меньше 5, через запятую")
        c.set("grid", "m_list", ", ".join(str(m) for m in ms))
        lays = [k for k, x in self.lay.items() if x.get()]
        if not lays:
            raise ValueError("выберите хотя бы одну расстановку узлов")
        c.set("grid", "layouts", ", ".join(lays))
        c.set("quadrature", "method", QUAD_METHODS[self.quad.current()])
        c.set("grid", "layout_rule", CFG.LAYOUT_RULE_KEYS[self.lrule.current()])
        c.set("selection", "prefer", CFG.PREFER_KEYS[self.prefer.current()])
        a0 = ffloat(v["a_start"].get(), "lg α от", -30, 30)
        a1 = ffloat(v["a_end"].get(), "lg α до", -30, 30)
        if a1 <= a0 + 2:
            raise ValueError("диапазон lg α должен быть шире двух декад")
        c.set("alpha", "start", repr(a0))
        c.set("alpha", "end", repr(a1))
        c.set("alpha", "per_decade", str(int(ffloat(v["a_pd"].get(), "значений на декаду", 2, 100))))
        for key, sec, lo, hi in (("phi_min", "selection", 0, 100), ("phi_max", "selection", 0, 1e6),
                                 ("impmin_max", "selection", 0, 1e6), ("edge_frac", "selection", 0, 1),
                                 ("tie", "selection", 0, 1), ("rise_slope", "selection", 0.01, 10)):
            c.set(sec, key, repr(ffloat(v[key].get(), key, lo, hi)))
        c.set("errdev", "k", repr(ffloat(v["errdev_k"].get(), "k", 0.5, 10)))

    def leave(self):
        try:
            self.apply()
        except Exception as exc:
            show_error("Настройки", str(exc))
            return False
        return True

    def save_ini(self):
        try:
            self.apply()
        except Exception as exc:
            show_error("Настройки", str(exc))
            return
        path = filedialog.asksaveasfilename(title="Файл настроек", defaultextension=".ini",
                                            initialfile="saxsev2.ini", filetypes=[("INI", "*.ini")])
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                self.s.cfg.write(fh)
            self.app.status("Настройки сохранены: %s" % path)


# ------------------------------------------------------------------------------------------ шаг 4
class StepAuto(Step):
    title = "Автовыбор сетки и α"
    hint = ("Для каждой сетки ищется перегиб X(α) по Глаттеру — точка, где кривая lg X от lg α самая пологая, "
            "рядом с началом роста Φ. Годные сетки отмечены «да». Можно выбрать другую строку таблицы "
            "или задать α вручную.")

    COLS = (("label", "сетка", 230), ("alpha", "α", 80), ("phi", "Φ", 60), ("phi_pos", "Φ₊", 70),
            ("impmin", "IMPMIN", 70), ("clarity", "чёткость", 70), ("valid", "годна", 50), ("reasons", "почему нет", 330))

    def __init__(self, parent, app):
        Step.__init__(self, parent, app)
        top = ttk.Frame(self)
        top.pack(fill=tk.X)
        self.run_btn = ttk.Button(top, text="Запустить автовыбор", command=self.run)
        self.run_btn.pack(side=tk.LEFT)
        self.show_ranges = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="показать перебор диапазонов", variable=self.show_ranges,
                        command=self.fill_table).pack(side=tk.LEFT, padx=10)
        ttk.Label(top, text="α вручную:").pack(side=tk.LEFT, padx=(20, 2))
        self.alpha_var = tk.StringVar(value="")
        ttk.Entry(top, textvariable=self.alpha_var, width=12).pack(side=tk.LEFT)
        ttk.Button(top, text="Применить α", command=self.apply_alpha).pack(side=tk.LEFT, padx=4)
        self.warn = ttk.Label(self, text="", foreground="#b00020", wraplength=1100, justify=tk.LEFT)
        self.warn.pack(fill=tk.X, pady=4)
        pan = ttk.PanedWindow(self, orient=tk.VERTICAL)
        pan.pack(fill=tk.BOTH, expand=True)
        tf = ttk.Frame(pan)
        self.tree = ttk.Treeview(tf, columns=[c[0] for c in self.COLS], show="headings", height=7)
        for key, lab, w in self.COLS:
            self.tree.heading(key, text=lab)
            self.tree.column(key, width=w, anchor="w")
        sb = ttk.Scrollbar(tf, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        pan.add(tf, weight=1)
        self.plot = PlotPanel(pan, (9, 5.5))
        pan.add(self.plot, weight=3)
        self.rows = {}

    def run(self):
        if self.s.data is None:
            messagebox.showwarning("Автовыбор", "Нет данных.")
            return
        self.run_btn.state(["disabled"])
        self.app.run_task(lambda prog: self.s.run_autoselect(progress=prog), self.done, "Автовыбор")

    def done(self, res):
        self.run_btn.state(["!disabled"])
        self.fill_table()
        self.redraw()
        self.warn.config(text="\n".join(res.warnings))
        self.app.status("Автовыбор: %s, α = %.4g" % (self.s.grid.label, self.s.alpha))

    def fill_table(self):
        self.tree.delete(*self.tree.get_children())
        self.rows = {}
        res = self.s.auto
        if res is None:
            return
        grids = (list(getattr(res, "ranges", [])) if self.show_ranges.get() else []) + list(res.grids)
        for gr in grids:
            sm = gr.summary()
            iid = self.tree.insert("", tk.END, values=(sm["label"], "%.3g" % sm["alpha"], "%.3g" % sm["phi"],
                                                       "%.3g" % sm["phi_pos"], "%.3g" % sm["impmin"],
                                                       "%.2f" % sm["clarity"], "да" if sm["valid"] else "нет",
                                                       sm["reasons"]))
            self.rows[iid] = gr
            if gr is self.s.grid:
                self.tree.selection_set(iid)
                self.tree.see(iid)

    def on_select(self, ev=None):
        sel = self.tree.selection()
        if not sel or sel[0] not in self.rows:
            return
        gr = self.rows[sel[0]]
        if gr is not self.s.grid:
            self.s.select_grid(gr)
            self.app.status("Выбрана сетка %s, α = %.4g" % (gr.label, self.s.alpha))
            self.redraw()

    def apply_alpha(self):
        if self.s.grid is None:
            return
        try:
            a = ffloat(self.alpha_var.get(), "α", 1e-30, 1e30)
        except ValueError as exc:
            show_error("α", str(exc))
            return
        self.s.set_alpha(a)
        self.app.status("α задано вручную: %.4g" % a)
        self.redraw()

    def redraw(self):
        if self.s.grid is not None:
            self.alpha_var.set("%.4g" % self.s.alpha)
        plots.plot_auto(self.plot.fig, self.s.grid, self.s.alpha)
        self.plot.draw()

    def enter(self):
        if self.s.auto is None:
            self.tree.delete(*self.tree.get_children())
            self.plot.fig.clear()
            self.plot.draw()
            self.warn.config(text="Нажмите «Запустить автовыбор».")

    def leave(self):
        if self.s.sol is None:
            messagebox.showwarning("Автовыбор", "Сначала запустите автовыбор.")
            return False
        return True


# ------------------------------------------------------------------------------------------ шаг 5
class StepResult(Step):
    title = "Результат"
    hint = "Восстановленное распределение с полосой неопределённости Δf, подгонка данных и удельная поверхность."

    def __init__(self, parent, app):
        Step.__init__(self, parent, app)
        self.info = ttk.Label(self, text="", justify=tk.LEFT, font=("TkFixedFont", 9))
        self.info.pack(fill=tk.X)
        self.plot = PlotPanel(self, (10, 5.5))
        self.plot.pack(fill=tk.BOTH, expand=True)

    def enter(self):
        s = self.s
        if s.sol is None:
            return
        sv, dsv = s.surface()
        sol = s.sol
        lines = ["Сетка: %s, Rg = %.4g … %.4g нм;  α = %.4g" % (s.grid.label, s.grid.rg[0], s.grid.rg[-1], s.alpha),
                 "Φ = %.4g   Φ₊ = %.4g   IMPMIN = %.4g   ERRDEV = %.3g" % (sol.phi, sol.phi_pos, sol.impmin, sol.errdev),
                 "Удельная поверхность S/V = %.5g ± %.3g нм⁻¹  (= %.5g ± %.3g м²/см³)" % (sv, dsv, 1e3 * sv, 1e3 * dsv)]
        dt = s.delta_true()
        if dt is not None:
            lines.append("Отклонение от исходного (демо) распределения δ = %.3g %%" % dt)
        self.info.config(text="\n".join(lines))
        plots.plot_result(self.plot.fig, s)
        self.plot.draw()


# ------------------------------------------------------------------------------------------ шаг 6
class StepIter(Step):
    title = "Итерации"
    hint = ("Итерационный метод статьи 2022 года для шаров с интерференцией: S = I/I₀ по Перкусу–Йевику, "
            "I_iter = I_src/S; после каждых n_iter шагов — усреднение последних n_avg.")

    def __init__(self, parent, app):
        Step.__init__(self, parent, app)
        self.off = ttk.Label(self, text="Интерференция не учитывается — итерации не нужны. Нажмите «Далее».")
        self.body = ttk.Frame(self)
        c = self.s.cfg
        self.v = {}
        row = ttk.Frame(self.body)
        row.pack(fill=tk.X)
        for key, lab in (("phi", "φ"), ("n_iter", "шагов в цикле"), ("n_avg", "усреднять последних"),
                         ("n_cycles", "циклов"), ("tol", "остановка при δ <")):
            ttk.Label(row, text=lab).pack(side=tk.LEFT, padx=(8, 2))
            v = tk.StringVar(value=c.get("iterative", key))
            ttk.Entry(row, textvariable=v, width=7).pack(side=tk.LEFT)
            self.v[key] = v
        row2 = ttk.Frame(self.body)
        row2.pack(fill=tk.X, pady=4)
        ttk.Label(row2, text="структурный фактор:").pack(side=tk.LEFT)
        self.snorm = ttk.Combobox(row2, state="readonly", width=34,
                                  values=["как в статье: S = I/I₀", "как в SAXSEV: делить на среднее по 5 последним q"])
        self.snorm.current(0 if c.get("iterative", "s_norm").strip() == "paper" else 1)
        self.snorm.pack(side=tk.LEFT, padx=4)
        self.run_btn = ttk.Button(row2, text="Запустить итерации", command=self.run)
        self.run_btn.pack(side=tk.LEFT, padx=10)
        row3 = ttk.Frame(self.body)
        row3.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(row3, text="погрешности I_iter:").pack(side=tk.LEFT)
        self.smode = ttk.Combobox(row3, state="readonly", width=58, values=list(CFG.SIGMA_MODE_TEXT))
        v = c.get("iterative", "sigma_mode").strip()
        self.smode.current(CFG.SIGMA_MODE_KEYS.index(v) if v in CFG.SIGMA_MODE_KEYS else 0)
        self.smode.pack(side=tk.LEFT, padx=4)
        self.plot = PlotPanel(self.body, (10, 5.5))
        self.plot.pack(fill=tk.BOTH, expand=True)

    def enter(self):
        if self.s.interference:
            self.off.pack_forget()
            self.body.pack(fill=tk.BOTH, expand=True)
            self.v["phi"].set(self.s.cfg.get("iterative", "phi"))
            if self.s.iter_steps:
                plots.plot_iterations(self.plot.fig, self.s)
                self.plot.draw()
        else:
            self.body.pack_forget()
            self.off.pack(anchor="w")

    def run(self):
        c = self.s.cfg
        try:
            c.set("iterative", "phi", repr(ffloat(self.v["phi"].get(), "φ", 1e-6, 0.6)))
            for key in ("n_iter", "n_avg", "n_cycles"):
                c.set("iterative", key, str(int(ffloat(self.v[key].get(), key, 1, 1000))))
            c.set("iterative", "tol", repr(ffloat(self.v["tol"].get(), "tol", 0, 1)))
            c.set("iterative", "s_norm", "paper" if self.snorm.current() == 0 else "tail5")
            c.set("iterative", "sigma_mode", CFG.SIGMA_MODE_KEYS[self.smode.current()])
        except ValueError as exc:
            show_error("Итерации", str(exc))
            return
        self.run_btn.state(["disabled"])
        self.app.run_task(lambda prog: self.s.run_iterations(progress=prog), self.done, "Итерации")

    def done(self, steps):
        self.run_btn.state(["!disabled"])
        plots.plot_iterations(self.plot.fig, self.s)
        self.plot.draw()
        self.app.status("Итерации: %d записей" % len(steps))


# ------------------------------------------------------------------------------------------ шаг 7
class StepSave(Step):
    title = "Сохранение"
    hint = "Сохраняются таблицы (текст), отчёт, настройки и рисунки в выбранную папку."

    def __init__(self, parent, app):
        Step.__init__(self, parent, app)
        row = ttk.Frame(self)
        row.pack(fill=tk.X)
        ttk.Label(row, text="Папка:").pack(side=tk.LEFT)
        self.folder = tk.StringVar(value=os.path.join(os.path.expanduser("~"), "saxsev_results"))
        ttk.Entry(row, textvariable=self.folder, width=70).pack(side=tk.LEFT, padx=4)
        ttk.Button(row, text="Выбрать…", command=self.pick).pack(side=tk.LEFT)
        self.figs = tk.BooleanVar(value=True)
        ttk.Checkbutton(self, text="сохранить и рисунки (PNG)", variable=self.figs).pack(anchor="w", pady=4)
        ttk.Button(self, text="Сохранить результаты", command=self.save).pack(anchor="w")
        self.out = tk.Text(self, height=18, wrap="word")
        self.out.pack(fill=tk.BOTH, expand=True, pady=6)

    def pick(self):
        d = filedialog.askdirectory(title="Папка для результатов")
        if d:
            self.folder.set(d)

    def save(self):
        if self.s.sol is None:
            messagebox.showwarning("Сохранение", "Нет результата.")
            return
        folder = self.folder.get().strip()
        try:
            files = self.s.save(folder)
            if self.figs.get():
                for key, name in (("data", "данные.png"), ("auto", "автовыбор.png"), ("result", "результат.png"),
                                  ("iter", "итерации.png")):
                    st = self.app.steps[key]
                    if hasattr(st, "plot") and st.plot.fig.axes:
                        p = os.path.join(folder, name)
                        st.plot.fig.savefig(p, dpi=200)
                        files.append(p)
        except Exception as exc:
            show_error("Сохранение", str(exc))
            return
        self.out.delete("1.0", tk.END)
        self.out.insert(tk.END, "Сохранено:\n" + "\n".join(files) + "\n\n" + self.s.report_text())
        self.app.status("Сохранено файлов: %d" % len(files))


# ------------------------------------------------------------------------------------------ окно
class App(tk.Tk):
    def __init__(self, ini_path=None):
        tk.Tk.__init__(self)
        _log.setup()
        LOG.info("окно мастера (tkinter) открыто; настройки: %s", ini_path or "по умолчанию")
        self.report_callback_exception = self._callback_error
        self._set_fonts()
        self.title("SAXSEV %s — мастер восстановления распределения по радиусам инерции" % __version__)
        self.geometry("1280x860")
        self.minsize(1000, 700)
        self.session = Session(ini_path)
        self.q = queue.Queue()
        side = ttk.Frame(self, padding=(8, 8))
        side.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(side, text="Шаги", font=("TkDefaultFont", 11, "bold")).pack(anchor="w", pady=(0, 6))
        self.side_labels = {}
        for key, lab in STEPS:
            l = ttk.Label(side, text=lab, padding=(4, 3))
            l.pack(anchor="w", fill=tk.X)
            self.side_labels[key] = l
        main = ttk.Frame(self)
        main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.head = ttk.Label(main, text="", font=("TkDefaultFont", 13, "bold"), padding=(8, 6))
        self.head.pack(fill=tk.X)
        self.hint = ttk.Label(main, text="", wraplength=1100, justify=tk.LEFT, padding=(8, 0), foreground="#444")
        self.hint.pack(fill=tk.X)
        self.body = ttk.Frame(main)
        self.body.pack(fill=tk.BOTH, expand=True)
        bottom = ttk.Frame(main, padding=6)
        bottom.pack(fill=tk.X)
        self.back_btn = ttk.Button(bottom, text="< Назад", command=self.back)
        self.back_btn.pack(side=tk.LEFT)
        self.next_btn = ttk.Button(bottom, text="Далее >", command=self.next)
        self.next_btn.pack(side=tk.LEFT, padx=6)
        self.prog = ttk.Progressbar(bottom, length=220, mode="determinate")
        self.prog.pack(side=tk.LEFT, padx=10)
        self.stat = ttk.Label(bottom, text="Готово.")
        self.stat.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(bottom, text="Журнал", command=self.open_log).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(bottom, text="Справка (F1)", command=self.open_help).pack(side=tk.RIGHT, padx=(4, 0))
        self.bind("<F1>", lambda e: self.open_help())
        classes = dict(data=StepData, shape=StepShape, range=StepRange, auto=StepAuto, result=StepResult,
                       iter=StepIter, save=StepSave)
        self.steps = {}
        for key, _ in STEPS:
            self.steps[key] = classes[key](self.body, self)
        self.order = [k for k, _ in STEPS]
        self.cur = 0
        self.greek = self._greek_ok()
        self.show(0)
        self.busy = False

    def _callback_error(self, exc, val, tb):
        """Ошибка в обработчике кнопки: полный текст — в журнал, коротко — в окно."""
        text = "".join(traceback.format_exception(exc, val, tb))
        LOG.error("ошибка в окне:\n%s", text)
        messagebox.showerror("Ошибка", "%s\n\nПолный текст — в журнале: %s" % (val, _log.path() or "—"))

    def open_help(self):
        """Справка — формуляр SAXSEV 3 (PDF): формулы, места в коде и проверки."""
        p = CFG.help_pdf_path()
        if not os.path.exists(p):
            show_error("Справка", "Файл справки не найден: %s\nСкачайте репозиторий целиком (в нём папка Doc)." % p)
            return
        LOG.info("справка: открыт %s", p)
        try:
            open_path(p)
        except Exception as exc:
            show_error("Справка", "Не удалось открыть %s: %s\nОткройте файл вручную." % (p, exc))

    def open_log(self):
        p = _log.path()
        if not p or not os.path.exists(p):
            show_error("Журнал", "Файл журнала не открыт (нет прав на запись ни рядом с программой, ни в домашней папке).")
            return
        try:
            open_path(p)
        except Exception as exc:
            show_error("Журнал", "Не удалось открыть %s: %s" % (p, exc))

    def _set_fonts(self):
        """Шрифт, в котором есть греческие буквы и нижние индексы (alpha, Phi, Phi_+)."""
        import tkinter.font as tkfont
        fams = set(tkfont.families(self))
        fam = next((f for f in ("Segoe UI", "DejaVu Sans", "Noto Sans", "Liberation Sans", "Arial")
                    if f in fams), None)
        mono = next((f for f in ("Consolas", "DejaVu Sans Mono", "Liberation Mono", "Courier New")
                     if f in fams), None)
        for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont", "TkMenuFont", "TkCaptionFont",
                     "TkSmallCaptionFont", "TkIconFont", "TkTooltipFont"):
            try:
                if fam:
                    tkfont.nametofont(name).configure(family=fam)
            except tk.TclError:
                pass
        if mono:
            try:
                tkfont.nametofont("TkFixedFont").configure(family=mono)
            except tk.TclError:
                pass

    def _greek_ok(self):
        import tkinter.font as tkfont
        f = tkfont.nametofont("TkDefaultFont")
        return f.measure("α") < 2.5 * max(f.measure("a"), 1)

    def fix_texts(self, widget=None):
        """Если шрифт окон не умеет греческие буквы, заменить их латиницей во всех подписях."""
        if self.greek:
            return
        widget = self if widget is None else widget
        for w in widget.winfo_children():
            try:
                if isinstance(w, ttk.Treeview):
                    for col in w["columns"]:
                        w.heading(col, text=to_ascii(w.heading(col, "text")))
                    for iid in w.get_children():
                        w.item(iid, values=[to_ascii(str(v)) for v in w.item(iid, "values")])
                elif isinstance(w, ttk.Combobox):
                    vals = [to_ascii(v) for v in w.cget("values")]
                    i = w.current()
                    w.configure(values=vals)
                    if i >= 0:
                        w.current(i)
                elif "text" in w.keys():
                    t = w.cget("text")
                    if isinstance(t, str) and t:
                        w.configure(text=to_ascii(t))
            except tk.TclError:
                pass
            self.fix_texts(w)

    def show(self, i):
        for st in self.steps.values():
            st.pack_forget()
        self.cur = i
        key = self.order[i]
        st = self.steps[key]
        st.pack(fill=tk.BOTH, expand=True)
        self.head.config(text=dict(STEPS)[key])
        self.hint.config(text=st.hint)
        for k, l in self.side_labels.items():
            l.config(background="#d9e2f3" if k == key else "", font=("TkDefaultFont", 10, "bold" if k == key else "normal"))
        self.back_btn.state(["disabled"] if i == 0 else ["!disabled"])
        self.next_btn.state(["disabled"] if i == len(self.order) - 1 else ["!disabled"])
        st.enter()
        self.fix_texts()

    def next(self):
        if self.busy:
            return
        if self.steps[self.order[self.cur]].leave() and self.cur < len(self.order) - 1:
            self.show(self.cur + 1)

    def back(self):
        if self.busy:
            return
        if self.cur > 0:
            self.show(self.cur - 1)

    def status(self, text):
        self.stat.config(text=text if self.greek else to_ascii(text))
        self.fix_texts()

    def run_task(self, func, on_done, title):
        """Выполнить func(progress) в отдельном потоке; on_done(результат) — в окне."""
        self.busy = True
        self.prog["value"] = 0
        self.status(title + "…")

        def progress(i, n, label=""):
            self.q.put(("progress", i, n, label))

        def work():
            try:
                self.q.put(("done", func(progress)))
            except Exception:
                tb = traceback.format_exc()
                LOG.error("ошибка расчёта «%s»:\n%s", title, tb)
                self.q.put(("error", tb))

        threading.Thread(target=work, daemon=True).start()
        self._poll(on_done, title)

    def _poll(self, on_done, title):
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "progress":
                    _, i, n, label = msg
                    self.prog["maximum"] = max(n, 1)
                    self.prog["value"] = i
                    self.status("%s: %d из %d %s" % (title, i, n, label))
                elif msg[0] == "done":
                    self.busy = False
                    self.prog["value"] = self.prog["maximum"]
                    on_done(msg[1])
                    return
                else:
                    self.busy = False
                    messagebox.showerror(title, "Ошибка расчёта (полный текст — в журнале %s):\n" % (
                        _log.path() or "—") + msg[1][-1500:])
                    self.status("Ошибка: " + title)
                    for st in self.steps.values():
                        if hasattr(st, "run_btn"):
                            st.run_btn.state(["!disabled"])
                    return
        except queue.Empty:
            pass
        self.after(100, lambda: self._poll(on_done, title))


def main(ini_path=None):
    _log.setup()

    def hook(exc, val, tb):
        LOG.critical("необработанная ошибка:\n%s", "".join(traceback.format_exception(exc, val, tb)))
        sys.__excepthook__(exc, val, tb)
    sys.excepthook = hook
    if ini_path is None:
        for cand in (os.path.join(os.getcwd(), "saxsev2.ini"),
                     os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saxsev2.ini")):
            if os.path.exists(cand):
                ini_path = cand
                break
    app = App(ini_path)
    app.mainloop()


if __name__ == "__main__":
    main()
