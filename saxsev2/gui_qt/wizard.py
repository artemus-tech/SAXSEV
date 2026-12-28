# -*- coding: utf-8 -*-
"""Мастер SAXSEV 3 на PyQt5: те же семь шагов, что и в варианте на tkinter.

1. Данные (файл или демо)   2. Форма частиц   3. Сетка и настройки   4. Автовыбор
5. Результат   6. Итерации (если учитывается интерференция)   7. Сохранение

Все расчёты делает saxsev2.core.session.Session; долгие расчёты идут в отдельном
потоке (QThread), окно при этом не замирает.
"""
import os
import sys
import traceback

from PyQt5 import QtCore, QtGui, QtWidgets

import matplotlib
try:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas, NavigationToolbar2QT as Toolbar
except ImportError:      # старые matplotlib
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as Canvas, NavigationToolbar2QT as Toolbar
from matplotlib.figure import Figure

from .. import __version__
from .. import plots
from ..core.session import Session
from ..core.shapes import SHAPES, SHAPE_NAMES
from ..core.grids import QUAD_METHODS, QUAD_NAMES
from ..core.autoselect import default_range
from ..core import config as CFG
from ..core import log as _log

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


def ffloat(text, name, lo=None, hi=None):
    try:
        v = float(str(text).replace(",", "."))
    except ValueError:
        raise ValueError("«%s»: нужно число, а введено %r" % (name, text))
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError("«%s» должно быть в пределах %s ... %s" % (name, lo, hi))
    return v


def error(parent, title, text):
    """Сообщение об ошибке в окне — и та же строка в журнал."""
    LOG.error("%s: %s", title, text)
    QtWidgets.QMessageBox.critical(parent, title, text)


def warn(parent, title, text):
    LOG.warning("%s: %s", title, text)
    QtWidgets.QMessageBox.warning(parent, title, text)


def open_path(path):
    """Открыть файл программой по умолчанию (PDF — просмотрщиком, журнал — блокнотом)."""
    if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path)):
        raise OSError("программа для этого файла не найдена")


class PlotPanel(QtWidgets.QWidget):
    def __init__(self, parent=None, figsize=(8, 5)):
        QtWidgets.QWidget.__init__(self, parent)
        self.fig = Figure(figsize=figsize, dpi=96)
        self.canvas = Canvas(self.fig)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(Toolbar(self.canvas, self))

    def draw(self):
        self.canvas.draw_idle()


class Worker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, int, str)
    finished_ok = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, func):
        QtCore.QThread.__init__(self)
        self.func = func

    def run(self):
        try:
            res = self.func(lambda i, n, label="": self.progress.emit(int(i), int(n), str(label)))
            self.finished_ok.emit(res)
        except Exception:
            tb = traceback.format_exc()
            LOG.error("ошибка расчёта:\n%s", tb)
            self.failed.emit(tb)


class Step(QtWidgets.QWidget):
    hint = ""

    def __init__(self, app):
        QtWidgets.QWidget.__init__(self)
        self.app = app
        self.s = app.session
        self.lay = QtWidgets.QVBoxLayout(self)

    def enter(self):
        pass

    def leave(self):
        return True


def line(text, width=80):
    e = QtWidgets.QLineEdit(str(text))
    e.setMaximumWidth(width)
    return e


# ------------------------------------------------------------------------------------------ шаг 1
class StepData(Step):
    hint = ("Откройте файл с колонками q, I, [S] (q в нм⁻¹ или Å⁻¹) или сгенерируйте модельные данные "
            "кнопкой «Демо» — так проверяется работа программы на известном распределении.")

    def __init__(self, app):
        Step.__init__(self, app)
        row = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("Открыть файл данных…")
        b1.clicked.connect(self.open_file)
        b2 = QtWidgets.QPushButton("Демо: модельные данные…")
        b2.clicked.connect(self.demo)
        row.addWidget(b1)
        row.addWidget(b2)
        row.addWidget(QtWidgets.QLabel("   единицы q в файле:"))
        self.nm = QtWidgets.QRadioButton("нм⁻¹")
        self.nm.setChecked(True)
        row.addWidget(self.nm)
        row.addWidget(QtWidgets.QRadioButton("Å⁻¹"))
        row.addStretch(1)
        self.lay.addLayout(row)
        self.info = QtWidgets.QLabel("Данные не загружены.")
        self.lay.addWidget(self.info)
        self.plot = PlotPanel(self)
        self.lay.addWidget(self.plot, 1)
        plots.plot_data(self.plot.fig, None)

    def refresh(self):
        d = self.s.data
        if d is None:
            return
        txt = "%s: %d точек, q = %.4g … %.4g нм⁻¹, I = %.3g … %.3g" % (d.name, d.q.size, d.q.min(), d.q.max(),
                                                                       d.I.min(), d.I.max())
        if d.note:
            txt += "\n" + d.note
        self.info.setText(txt)
        plots.plot_data(self.plot.fig, d)
        self.plot.draw()

    def open_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Файл данных", "", "Текст (*.txt *.dat *.csv);;Все (*)")
        if not path:
            return
        try:
            self.s.load_data(path, "nm" if self.nm.isChecked() else "A")
        except Exception as exc:
            error(self, "Чтение данных", str(exc))
            return
        self.refresh()
        self.app.status("Загружено: %s" % os.path.basename(path))

    def demo(self):
        DemoDialog(self.app, self).exec_()

    def leave(self):
        if self.s.data is None:
            warn(self, "Данные", "Сначала откройте файл данных или сгенерируйте демо.")
            return False
        return True


class DemoDialog(QtWidgets.QDialog):
    def __init__(self, app, step):
        QtWidgets.QDialog.__init__(self, app)
        self.app, self.step = app, step
        self.setWindowTitle("Демо: модельные данные")
        form = QtWidgets.QFormLayout(self)
        self.model = QtWidgets.QComboBox()
        self.model.addItems([t for _, t in DEMO_MODELS])
        form.addRow("Распределение f(Rg):", self.model)
        self.e = {}
        for key, label, val in (("n", "n (Шульц–Зимм)", "5"), ("beta", "β, нм⁻¹ (Шульц–Зимм)", "0.4"),
                                ("rg0", "мода, нм (логнормальное)", "12.5"), ("s", "ширина (логнормальное)", "0.3"),
                                ("eps", "анизометрия ε", "1"), ("phi", "объёмная доля φ (0 — без интерференции)", "0"),
                                ("noise", "шум: S = k·√I, k =", "1"), ("seed", "номер варианта шума", "0"),
                                ("qmin", "q_min, нм⁻¹", "0.02"), ("qmax", "q_max, нм⁻¹", "2"), ("nq", "число точек", "100")):
            self.e[key] = line(val)
            form.addRow(label, self.e[key])
        self.shape = QtWidgets.QComboBox()
        self.shape.addItems([SHAPE_NAMES[s] for s in SHAPES])
        form.addRow("Форма частиц:", self.shape)
        note = QtWidgets.QLabel("При φ > 0 считается интенсивность с интерференцией (Перкус–Йевик) — только для шаров "
                                "(эллипсоид, ε = 1).")
        note.setWordWrap(True)
        form.addRow(note)
        bb = QtWidgets.QDialogButtonBox()
        bb.addButton("Сгенерировать", QtWidgets.QDialogButtonBox.AcceptRole)
        bb.addButton("Закрыть", QtWidgets.QDialogButtonBox.RejectRole)
        bb.accepted.connect(self.make)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def make(self):
        try:
            v = dict((k, w.text()) for k, w in self.e.items())
            model = DEMO_MODELS[self.model.currentIndex()][0]
            shape = SHAPES[self.shape.currentIndex()]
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
            error(self, "Демо", str(exc))
            return
        st = self.app.steps["shape"]
        st.radios[shape].setChecked(True)
        st.eps.setText(str(eps))
        st.phi.setText(str(phi if phi > 0 else 0.1))
        st.update_inter()
        st.inter.setChecked(phi > 0)
        self.step.refresh()
        self.app.status("Сгенерированы модельные данные")
        self.accept()


# ------------------------------------------------------------------------------------------ шаг 2
class StepShape(Step):
    hint = "Выберите форму и анизометрию частиц, для которых строится ядро уравнения."

    def __init__(self, app):
        Step.__init__(self, app)
        descr = {"ell": "эллипсоид вращения с полуосями a, a, ε·a",
                 "cil": "прямой круговой цилиндр диаметра D и высоты ε·D",
                 "par": "прямоугольный параллелепипед со сторонами a, a, ε·a"}
        box = QtWidgets.QGroupBox("Форма")
        bl = QtWidgets.QVBoxLayout(box)
        self.radios = {}
        for s in SHAPES:
            r = QtWidgets.QRadioButton("%s — %s" % (SHAPE_NAMES[s], descr[s]))
            r.toggled.connect(self.update_inter)
            bl.addWidget(r)
            self.radios[s] = r
        self.radios["ell"].setChecked(True)
        self.lay.addWidget(box)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Коэффициент анизометрии ε (1 — шар, куб или цилиндр с высотой, равной диаметру):"))
        self.eps = line("1")
        self.eps.textChanged.connect(self.update_inter)
        row.addWidget(self.eps)
        row.addStretch(1)
        self.lay.addLayout(row)
        box2 = QtWidgets.QGroupBox("Интерференция")
        b2 = QtWidgets.QVBoxLayout(box2)
        self.inter = QtWidgets.QCheckBox("Учитывать интерференцию: после выбора сетки и α выполнить итерационный метод "
                                         "(статья 2022 года)")
        self.inter.toggled.connect(self.update_inter)
        b2.addWidget(self.inter)
        r2 = QtWidgets.QHBoxLayout()
        r2.addWidget(QtWidgets.QLabel("объёмная доля частиц φ:"))
        self.phi = line("0.1")
        r2.addWidget(self.phi)
        r2.addStretch(1)
        b2.addLayout(r2)
        r3 = QtWidgets.QHBoxLayout()
        r3.addWidget(QtWidgets.QLabel("как выбирать сетку:"))
        self.resel = QtWidgets.QComboBox()
        self.resel.addItems(list(CFG.RESELECT_TEXT))
        mode = self.s.reselect_mode()
        self.resel.setCurrentIndex(CFG.RESELECT_KEYS.index(mode) if mode in CFG.RESELECT_KEYS else 0)
        r3.addWidget(self.resel)
        r3.addStretch(1)
        b2.addLayout(r3)
        self.note = QtWidgets.QLabel("")
        b2.addWidget(self.note)
        self.lay.addWidget(box2)
        self.lay.addStretch(1)
        self.update_inter()

    def shape(self):
        return next(s for s, r in self.radios.items() if r.isChecked())

    def update_inter(self, *a):
        if not hasattr(self, "note"):      # сигнал пришёл, пока окно ещё строится
            return
        try:
            sphere = self.shape() == "ell" and float(self.eps.text().replace(",", ".")) == 1.0
        except (ValueError, StopIteration):
            sphere = False
        self.inter.setEnabled(sphere)
        if not sphere:
            self.inter.setChecked(False)
        self.note.setText("" if sphere else "Итерационный метод есть только для шаров (эллипсоид, ε = 1).")
        self.phi.setEnabled(self.inter.isChecked())
        self.resel.setEnabled(self.inter.isChecked())

    def leave(self):
        try:
            eps = ffloat(self.eps.text(), "ε", 0.05, 20)
            phi = ffloat(self.phi.text(), "φ", 1e-6, 0.6) if self.inter.isChecked() else None
            self.s.set_shape(self.shape(), eps, self.inter.isChecked(), phi)
            self.s.cfg.set("iterative", "reselect", CFG.RESELECT_KEYS[max(0, self.resel.currentIndex())])
        except Exception as exc:
            error(self, "Форма частиц", str(exc))
            return False
        return True


# ------------------------------------------------------------------------------------------ шаг 3
class StepRange(Step):
    hint = ("Диапазон Rg и способы перебора сеток. По умолчанию программа сама ищет диапазон, где выполняются "
            "условия слайда (Φ ≈ 1, Φ₊ ≈ Φ, распределение умещается в диапазон), затем расстановку и число узлов.")

    def __init__(self, app):
        Step.__init__(self, app)
        c = self.s.cfg
        self.e = {}
        g1 = QtWidgets.QGroupBox("Диапазон радиусов инерции")
        f1 = QtWidgets.QFormLayout(g1)
        self.e["rg_min"] = line(c.get("grid", "rg_min"))
        self.e["rg_max"] = line(c.get("grid", "rg_max"))
        f1.addRow("Rg_min, нм (auto — по q_max):", self.e["rg_min"])
        f1.addRow("Rg_max, нм (auto — по q_min):", self.e["rg_max"])
        self.auto_lbl = QtWidgets.QLabel("")
        f1.addRow(self.auto_lbl)
        self.search = QtWidgets.QCheckBox("искать диапазон [Rg_min, Rg_max] внутри заданного автоматически")
        self.search.setChecked(c.getboolean("grid", "search_range"))
        f1.addRow(self.search)
        self.lay.addWidget(g1)
        g2 = QtWidgets.QGroupBox("Сетки в выбранном диапазоне")
        f2 = QtWidgets.QFormLayout(g2)
        self.e["m_list"] = line(c.get("grid", "m_list"), 160)
        f2.addRow("числа узлов M (через запятую):", self.e["m_list"])
        chosen = [x.strip() for x in c.get("grid", "layouts").split(",")]
        lw = QtWidgets.QWidget()
        gl = QtWidgets.QGridLayout(lw)
        gl.setContentsMargins(0, 0, 0, 0)
        self.lay_cb = {}
        for i, (key, lab) in enumerate(LAYOUT_CHOICES):
            cb = QtWidgets.QCheckBox(lab)
            cb.setChecked(key in chosen)
            gl.addWidget(cb, i // 4, i % 4)
            self.lay_cb[key] = cb
        f2.addRow("расстановки узлов:", lw)
        self.quad = QtWidgets.QComboBox()
        self.quad.addItems([QUAD_NAMES[m] for m in QUAD_METHODS])
        self.quad.setCurrentIndex(QUAD_METHODS.index(c.get("quadrature", "method").strip()))
        f2.addRow("интегрирование по Rg:", self.quad)
        self.lrule = QtWidgets.QComboBox()
        self.lrule.addItems(list(CFG.LAYOUT_RULE_TEXT))
        v = c.get("grid", "layout_rule").strip()
        self.lrule.setCurrentIndex(CFG.LAYOUT_RULE_KEYS.index(v) if v in CFG.LAYOUT_RULE_KEYS else 0)
        f2.addRow("выбор среди расстановок:", self.lrule)
        self.prefer = QtWidgets.QComboBox()
        self.prefer.addItems(list(CFG.PREFER_TEXT))
        v = c.get("selection", "prefer").strip()
        self.prefer.setCurrentIndex(CFG.PREFER_KEYS.index(v) if v in CFG.PREFER_KEYS else 0)
        f2.addRow("из прошедших условия брать:", self.prefer)
        self.lay.addWidget(g2)
        g3 = QtWidgets.QGroupBox("Параметр регуляризации и условия годности сетки")
        gl3 = QtWidgets.QGridLayout(g3)
        items = (("a_start", "lg α от:", c.get("alpha", "start")), ("a_end", "lg α до:", c.get("alpha", "end")),
                 ("a_pd", "значений на декаду:", c.get("alpha", "per_decade")),
                 ("phi_min", "Φ в перегибе не меньше:", c.get("selection", "phi_min")),
                 ("phi_max", "Φ в перегибе не больше:", c.get("selection", "phi_max")),
                 ("impmin_max", "IMPMIN не больше:", c.get("selection", "impmin_max")),
                 ("edge_frac", "f₊ на краях не больше (доля max):", c.get("selection", "edge_frac")),
                 ("tie", "равная чёткость в пределах:", c.get("selection", "tie")),
                 ("rise_slope", "начало роста Φ: наклон >", c.get("selection", "rise_slope")),
                 ("errdev_k", "ERRDEV: k (2 или 3):", c.get("errdev", "k")))
        for i, (key, lab, val) in enumerate(items):
            self.e[key] = line(val)
            gl3.addWidget(QtWidgets.QLabel(lab), i % 4, 2 * (i // 4))
            gl3.addWidget(self.e[key], i % 4, 2 * (i // 4) + 1)
        self.lay.addWidget(g3)
        b = QtWidgets.QPushButton("Сохранить эти настройки в файл…")
        b.clicked.connect(self.save_ini)
        self.lay.addWidget(b, 0, QtCore.Qt.AlignLeft)
        self.lay.addStretch(1)

    def enter(self):
        if self.s.data is not None:
            lo, hi = default_range(self.s.data.q)
            self.auto_lbl.setText("по данным: auto = %.3g … %.3g нм" % (lo, hi))

    def apply(self):
        c, e = self.s.cfg, self.e
        for key in ("rg_min", "rg_max"):
            t = e[key].text().strip().lower()
            if t != "auto":
                ffloat(t, key, 1e-3, 1e5)
            c.set("grid", key, t)
        lo, hi = self.s.rg_range()
        if lo >= hi:
            raise ValueError("Rg_min должен быть меньше Rg_max")
        c.set("grid", "search_range", "yes" if self.search.isChecked() else "no")
        ms = CFG.parse_ints(e["m_list"].text())
        if not ms or min(ms) < 5:
            raise ValueError("числа узлов M — целые не меньше 5, через запятую")
        c.set("grid", "m_list", ", ".join(str(m) for m in ms))
        lays = [k for k, cb in self.lay_cb.items() if cb.isChecked()]
        if not lays:
            raise ValueError("выберите хотя бы одну расстановку узлов")
        c.set("grid", "layouts", ", ".join(lays))
        c.set("quadrature", "method", QUAD_METHODS[self.quad.currentIndex()])
        c.set("grid", "layout_rule", CFG.LAYOUT_RULE_KEYS[self.lrule.currentIndex()])
        c.set("selection", "prefer", CFG.PREFER_KEYS[self.prefer.currentIndex()])
        a0 = ffloat(e["a_start"].text(), "lg α от", -30, 30)
        a1 = ffloat(e["a_end"].text(), "lg α до", -30, 30)
        if a1 <= a0 + 2:
            raise ValueError("диапазон lg α должен быть шире двух декад")
        c.set("alpha", "start", repr(a0))
        c.set("alpha", "end", repr(a1))
        c.set("alpha", "per_decade", str(int(ffloat(e["a_pd"].text(), "значений на декаду", 2, 100))))
        for key, lo_, hi_ in (("phi_min", 0, 100), ("phi_max", 0, 1e6), ("impmin_max", 0, 1e6),
                              ("edge_frac", 0, 1), ("tie", 0, 1), ("rise_slope", 0.01, 10)):
            c.set("selection", key, repr(ffloat(e[key].text(), key, lo_, hi_)))
        c.set("errdev", "k", repr(ffloat(e["errdev_k"].text(), "k", 0.5, 10)))

    def leave(self):
        try:
            self.apply()
        except Exception as exc:
            error(self, "Настройки", str(exc))
            return False
        return True

    def save_ini(self):
        try:
            self.apply()
        except Exception as exc:
            error(self, "Настройки", str(exc))
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Файл настроек", "saxsev2.ini", "INI (*.ini)")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                self.s.cfg.write(fh)
            self.app.status("Настройки сохранены: %s" % path)


# ------------------------------------------------------------------------------------------ шаг 4
class StepAuto(Step):
    hint = ("Для каждой сетки ищется перегиб X(α) по Глаттеру — точка, где кривая lg X от lg α самая пологая, "
            "рядом с началом роста Φ. Годные сетки отмечены «да». Можно выбрать другую строку таблицы "
            "или задать α вручную.")
    COLS = (("label", "сетка"), ("alpha", "α"), ("phi", "Φ"), ("phi_pos", "Φ₊"), ("impmin", "IMPMIN"),
            ("clarity", "чёткость"), ("valid", "годна"), ("reasons", "почему нет"))

    def __init__(self, app):
        Step.__init__(self, app)
        row = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("Запустить автовыбор")
        self.run_btn.clicked.connect(self.run)
        row.addWidget(self.run_btn)
        self.show_ranges = QtWidgets.QCheckBox("показать перебор диапазонов")
        self.show_ranges.toggled.connect(self.fill_table)
        row.addWidget(self.show_ranges)
        row.addSpacing(20)
        row.addWidget(QtWidgets.QLabel("α вручную:"))
        self.alpha = line("", 110)
        row.addWidget(self.alpha)
        b = QtWidgets.QPushButton("Применить α")
        b.clicked.connect(self.apply_alpha)
        row.addWidget(b)
        row.addStretch(1)
        self.lay.addLayout(row)
        self.warn = QtWidgets.QLabel("")
        self.warn.setStyleSheet("color: #b00020")
        self.warn.setWordWrap(True)
        self.warn.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.lay.addWidget(self.warn)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels([c[1] for c in self.COLS])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        hdr = self.table.horizontalHeader()
        hdr.setStretchLastSection(True)
        # ширины подобраны под шрифт по умолчанию: число alpha вида 1.834e+04 и заголовок «чёткость» видны целиком
        fm = self.table.fontMetrics()
        tw = getattr(fm, "horizontalAdvance", fm.width)
        widths = (tw("логарифм., M=40 (2.34–39.7 нм)") + 16, tw("1.834e+04") + 18, tw("1.285") + 18,
                  tw("1.285") + 18, tw("IMPMIN") + 22, tw("чёткость") + 22, tw("годна") + 22)
        for c, w in enumerate(widths):
            self.table.setColumnWidth(c, w)
        self.table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.table.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.AdjustIgnored)
        self.table.itemSelectionChanged.connect(self.on_select)
        split.addWidget(self.table)
        self.plot = PlotPanel(self, (9, 5.5))
        split.addWidget(self.plot)
        split.setSizes([200, 560])
        self.lay.addWidget(split, 1)
        self.rows = []

    def run(self):
        if self.s.data is None:
            warn(self, "Автовыбор", "Нет данных.")
            return
        self.run_btn.setEnabled(False)
        self.app.run_task(lambda prog: self.s.run_autoselect(progress=prog), self.done, "Автовыбор")

    def done(self, res):
        self.run_btn.setEnabled(True)
        self.fill_table()
        self.redraw()
        self.warn.setText("\n".join(res.warnings))
        self.app.status("Автовыбор: %s, α = %.4g" % (self.s.grid.label, self.s.alpha))

    def fill_table(self, *a):
        res = self.s.auto
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.rows = []
        if res is not None:
            grids = (list(getattr(res, "ranges", [])) if self.show_ranges.isChecked() else []) + list(res.grids)
            self.table.setRowCount(len(grids))
            for r, gr in enumerate(grids):
                sm = gr.summary()
                vals = (sm["label"], "%.3g" % sm["alpha"], "%.3g" % sm["phi"], "%.3g" % sm["phi_pos"],
                        "%.3g" % sm["impmin"], "%.2f" % sm["clarity"], "да" if sm["valid"] else "нет", sm["reasons"])
                for c, v in enumerate(vals):
                    self.table.setItem(r, c, QtWidgets.QTableWidgetItem(v))
                self.rows.append(gr)
                if gr is self.s.grid:
                    self.table.selectRow(r)
        self.table.blockSignals(False)

    def on_select(self):
        r = self.table.currentRow()
        if 0 <= r < len(self.rows) and self.rows[r] is not self.s.grid:
            self.s.select_grid(self.rows[r])
            self.app.status("Выбрана сетка %s, α = %.4g" % (self.s.grid.label, self.s.alpha))
            self.redraw()

    def apply_alpha(self):
        if self.s.grid is None:
            return
        try:
            a = ffloat(self.alpha.text(), "α", 1e-30, 1e30)
        except ValueError as exc:
            error(self, "α", str(exc))
            return
        self.s.set_alpha(a)
        self.app.status("α задано вручную: %.4g" % a)
        self.redraw()

    def redraw(self):
        if self.s.grid is not None:
            self.alpha.setText("%.4g" % self.s.alpha)
        plots.plot_auto(self.plot.fig, self.s.grid, self.s.alpha)
        self.plot.draw()

    def enter(self):
        if self.s.auto is None:
            self.table.setRowCount(0)
            self.plot.fig.clear()
            self.plot.draw()
            self.warn.setText("Нажмите «Запустить автовыбор».")

    def leave(self):
        if self.s.sol is None:
            warn(self, "Автовыбор", "Сначала запустите автовыбор.")
            return False
        return True


# ------------------------------------------------------------------------------------------ шаг 5
class StepResult(Step):
    hint = "Восстановленное распределение с полосой неопределённости Δf, подгонка данных и удельная поверхность."

    def __init__(self, app):
        Step.__init__(self, app)
        self.info = QtWidgets.QLabel("")
        self.info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.lay.addWidget(self.info)
        self.plot = PlotPanel(self, (10, 5.5))
        self.lay.addWidget(self.plot, 1)

    def enter(self):
        s = self.s
        if s.sol is None:
            return
        sv, dsv = s.surface()
        sol = s.sol
        lines = ["Сетка: %s;  α = %.4g" % (s.grid.label, s.alpha),
                 "Φ = %.4g   Φ₊ = %.4g   IMPMIN = %.4g   ERRDEV = %.3g" % (sol.phi, sol.phi_pos, sol.impmin, sol.errdev),
                 "Удельная поверхность S/V = %.5g ± %.3g нм⁻¹  (= %.5g ± %.3g м²/см³)" % (sv, dsv, 1e3 * sv, 1e3 * dsv)]
        dt = s.delta_true()
        if dt is not None:
            lines.append("Отклонение от исходного (демо) распределения δ = %.3g %%" % dt)
        self.info.setText("\n".join(lines))
        plots.plot_result(self.plot.fig, s)
        self.plot.draw()


# ------------------------------------------------------------------------------------------ шаг 6
class StepIter(Step):
    hint = ("Итерационный метод статьи 2022 года для шаров с интерференцией: S = I/I₀ по Перкусу–Йевику, "
            "I_iter = I_src/S; после каждых n_iter шагов — усреднение последних n_avg.")

    def __init__(self, app):
        Step.__init__(self, app)
        self.off = QtWidgets.QLabel("Интерференция не учитывается — итерации не нужны. Нажмите «Далее».")
        self.lay.addWidget(self.off)
        self.body = QtWidgets.QWidget()
        bl = QtWidgets.QVBoxLayout(self.body)
        bl.setContentsMargins(0, 0, 0, 0)
        c = self.s.cfg
        row = QtWidgets.QHBoxLayout()
        self.e = {}
        for key, lab in (("phi", "φ"), ("n_iter", "шагов в цикле"), ("n_avg", "усреднять последних"),
                         ("n_cycles", "циклов"), ("tol", "остановка при δ <")):
            row.addWidget(QtWidgets.QLabel(lab))
            self.e[key] = line(c.get("iterative", key), 70)
            row.addWidget(self.e[key])
        row.addStretch(1)
        bl.addLayout(row)
        row2 = QtWidgets.QHBoxLayout()
        row2.addWidget(QtWidgets.QLabel("структурный фактор:"))
        self.snorm = QtWidgets.QComboBox()
        self.snorm.addItems(["как в статье: S = I/I₀", "как в SAXSEV: делить на среднее по 5 последним q"])
        self.snorm.setCurrentIndex(0 if c.get("iterative", "s_norm").strip() == "paper" else 1)
        row2.addWidget(self.snorm)
        self.run_btn = QtWidgets.QPushButton("Запустить итерации")
        self.run_btn.clicked.connect(self.run)
        row2.addWidget(self.run_btn)
        row2.addStretch(1)
        bl.addLayout(row2)
        row3 = QtWidgets.QHBoxLayout()
        row3.addWidget(QtWidgets.QLabel("погрешности I_iter:"))
        self.smode = QtWidgets.QComboBox()
        self.smode.addItems(list(CFG.SIGMA_MODE_TEXT))
        v = c.get("iterative", "sigma_mode").strip()
        self.smode.setCurrentIndex(CFG.SIGMA_MODE_KEYS.index(v) if v in CFG.SIGMA_MODE_KEYS else 0)
        row3.addWidget(self.smode)
        row3.addStretch(1)
        bl.addLayout(row3)
        self.plot = PlotPanel(self.body, (10, 5.5))
        bl.addWidget(self.plot, 1)
        self.lay.addWidget(self.body, 1)

    def enter(self):
        on = self.s.interference
        self.off.setVisible(not on)
        self.body.setVisible(on)
        if on:
            self.e["phi"].setText(self.s.cfg.get("iterative", "phi"))
            if self.s.iter_steps:
                plots.plot_iterations(self.plot.fig, self.s)
                self.plot.draw()

    def run(self):
        c = self.s.cfg
        try:
            c.set("iterative", "phi", repr(ffloat(self.e["phi"].text(), "φ", 1e-6, 0.6)))
            for key in ("n_iter", "n_avg", "n_cycles"):
                c.set("iterative", key, str(int(ffloat(self.e[key].text(), key, 1, 1000))))
            c.set("iterative", "tol", repr(ffloat(self.e["tol"].text(), "tol", 0, 1)))
            c.set("iterative", "s_norm", "paper" if self.snorm.currentIndex() == 0 else "tail5")
            c.set("iterative", "sigma_mode", CFG.SIGMA_MODE_KEYS[self.smode.currentIndex()])
        except ValueError as exc:
            error(self, "Итерации", str(exc))
            return
        self.run_btn.setEnabled(False)
        self.app.run_task(lambda prog: self.s.run_iterations(progress=prog), self.done, "Итерации")

    def done(self, steps):
        self.run_btn.setEnabled(True)
        plots.plot_iterations(self.plot.fig, self.s)
        self.plot.draw()
        self.app.status("Итерации: %d записей" % len(steps))


# ------------------------------------------------------------------------------------------ шаг 7
class StepSave(Step):
    hint = "Сохраняются таблицы (текст), отчёт, настройки и рисунки в выбранную папку."

    def __init__(self, app):
        Step.__init__(self, app)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Папка:"))
        self.folder = QtWidgets.QLineEdit(os.path.join(os.path.expanduser("~"), "saxsev_results"))
        row.addWidget(self.folder, 1)
        b = QtWidgets.QPushButton("Выбрать…")
        b.clicked.connect(self.pick)
        row.addWidget(b)
        self.lay.addLayout(row)
        self.figs = QtWidgets.QCheckBox("сохранить и рисунки (PNG)")
        self.figs.setChecked(True)
        self.lay.addWidget(self.figs)
        sb = QtWidgets.QPushButton("Сохранить результаты")
        sb.clicked.connect(self.save)
        self.lay.addWidget(sb, 0, QtCore.Qt.AlignLeft)
        self.out = QtWidgets.QPlainTextEdit()
        self.out.setReadOnly(True)
        self.lay.addWidget(self.out, 1)

    def pick(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Папка для результатов")
        if d:
            self.folder.setText(d)

    def save(self):
        if self.s.sol is None:
            warn(self, "Сохранение", "Нет результата.")
            return
        folder = self.folder.text().strip()
        try:
            files = self.s.save(folder)
            if self.figs.isChecked():
                for key, name in (("data", "данные.png"), ("auto", "автовыбор.png"), ("result", "результат.png"),
                                  ("iter", "итерации.png")):
                    st = self.app.steps[key]
                    if hasattr(st, "plot") and st.plot.fig.axes:
                        p = os.path.join(folder, name)
                        st.plot.fig.savefig(p, dpi=200)
                        files.append(p)
        except Exception as exc:
            error(self, "Сохранение", str(exc))
            return
        self.out.setPlainText("Сохранено:\n" + "\n".join(files) + "\n\n" + self.s.report_text())
        self.app.status("Сохранено файлов: %d" % len(files))


# ------------------------------------------------------------------------------------------ окно
class App(QtWidgets.QMainWindow):
    def __init__(self, ini_path=None):
        QtWidgets.QMainWindow.__init__(self)
        _log.setup()
        LOG.info("окно мастера (PyQt5) открыто; настройки: %s", ini_path or "по умолчанию")
        self.setWindowTitle("SAXSEV %s — мастер восстановления распределения по радиусам инерции" % __version__)
        self.resize(1300, 880)
        self.session = Session(ini_path)
        self.busy = False
        self.worker = None
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        h = QtWidgets.QHBoxLayout(central)
        self.side = QtWidgets.QListWidget()
        self.side.addItems([lab for _, lab in STEPS])
        self.side.setMinimumWidth(200)
        self.side.setMaximumWidth(230)
        self.side.setFocusPolicy(QtCore.Qt.NoFocus)
        self.side.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.side.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        h.addWidget(self.side)
        right = QtWidgets.QVBoxLayout()
        h.addLayout(right, 1)
        self.head = QtWidgets.QLabel("")
        self.head.setStyleSheet("font-size: 15px; font-weight: bold")
        right.addWidget(self.head)
        self.hint = QtWidgets.QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color: #444")
        self.hint.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        right.addWidget(self.hint)
        self.stack = QtWidgets.QStackedWidget()
        right.addWidget(self.stack, 1)
        bottom = QtWidgets.QHBoxLayout()
        self.back_btn = QtWidgets.QPushButton("< Назад")
        self.back_btn.clicked.connect(self.back)
        self.next_btn = QtWidgets.QPushButton("Далее >")
        self.next_btn.clicked.connect(self.next)
        self.prog = QtWidgets.QProgressBar()
        self.prog.setMaximumWidth(240)
        self.stat = QtWidgets.QLabel("Готово.")
        bottom.addWidget(self.back_btn)
        bottom.addWidget(self.next_btn)
        bottom.addWidget(self.prog)
        bottom.addWidget(self.stat, 1)
        self.help_btn = QtWidgets.QPushButton("Справка (F1)")
        self.help_btn.clicked.connect(self.open_help)
        bottom.addWidget(self.help_btn)
        QtWidgets.QShortcut(QtGui.QKeySequence("F1"), self, activated=self.open_help)
        self.log_btn = QtWidgets.QPushButton("Журнал")
        self.log_btn.clicked.connect(self.open_log)
        bottom.addWidget(self.log_btn)
        right.addLayout(bottom)
        classes = dict(data=StepData, shape=StepShape, range=StepRange, auto=StepAuto, result=StepResult,
                       iter=StepIter, save=StepSave)
        self.steps = {}
        for key, _ in STEPS:
            self.steps[key] = classes[key](self)
            self.stack.addWidget(self.steps[key])
        self.order = [k for k, _ in STEPS]
        self.cur = 0
        self.show_step(0)

    def show_step(self, i):
        self.cur = i
        key = self.order[i]
        st = self.steps[key]
        self.stack.setCurrentWidget(st)
        self.head.setText(dict(STEPS)[key])
        self.hint.setText(st.hint)
        for j in range(self.side.count()):
            it = self.side.item(j)
            f = it.font()
            f.setBold(j == i)
            it.setFont(f)
            it.setBackground(QtCore.Qt.lightGray if j == i else QtCore.Qt.white)
        self.back_btn.setEnabled(i > 0)
        self.next_btn.setEnabled(i < len(self.order) - 1)
        st.enter()

    def next(self):
        if self.busy:
            return
        if self.steps[self.order[self.cur]].leave() and self.cur < len(self.order) - 1:
            self.show_step(self.cur + 1)

    def back(self):
        if not self.busy and self.cur > 0:
            self.show_step(self.cur - 1)

    def status(self, text):
        self.stat.setText(text)

    def open_help(self):
        """Справка — формуляр SAXSEV 3 (PDF): формулы, места в коде и проверки."""
        p = CFG.help_pdf_path()
        if not os.path.exists(p):
            error(self, "Справка", "Файл справки не найден: %s\nСкачайте репозиторий целиком (в нём папка Doc)." % p)
            return
        LOG.info("справка: открыт %s", p)
        try:
            open_path(p)
        except Exception as exc:
            error(self, "Справка", "Не удалось открыть %s: %s\nОткройте файл вручную." % (p, exc))

    def open_log(self):
        p = _log.path()
        if not p or not os.path.exists(p):
            error(self, "Журнал", "Файл журнала не открыт (нет прав на запись ни рядом с программой, ни в домашней папке).")
            return
        try:
            open_path(p)
        except Exception as exc:
            error(self, "Журнал", "Не удалось открыть %s: %s" % (p, exc))

    def run_task(self, func, on_done, title):
        self.busy = True
        self.prog.setValue(0)
        self.status(title + "…")
        self.worker = Worker(func)

        def prog(i, n, label):
            self.prog.setMaximum(max(n, 1))
            self.prog.setValue(i)
            self.status("%s: %d из %d %s" % (title, i, n, label))

        def ok(res):
            self.busy = False
            self.prog.setValue(self.prog.maximum())
            on_done(res)

        def fail(tb):
            self.busy = False
            QtWidgets.QMessageBox.critical(self, title, "Ошибка расчёта (полный текст — в журнале %s):\n" % (
                _log.path() or "—") + tb[-1500:])
            self.status("Ошибка: " + title)
            for st in self.steps.values():
                if hasattr(st, "run_btn"):
                    st.run_btn.setEnabled(True)

        self.worker.progress.connect(prog)
        self.worker.finished_ok.connect(ok)
        self.worker.failed.connect(fail)
        self.worker.start()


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
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    w = App(ini_path)
    w.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
