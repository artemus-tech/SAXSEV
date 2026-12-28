# -*- coding: utf-8 -*-
"""Настройки расчёта: файл saxsev2.ini (формат INI, правится в любом блокноте).

Каждый параметр снабжён пояснением в самом файле (DEFAULT_INI ниже). Если файла
нет, берутся значения по умолчанию; load_config() записывает недостающие.
"""
import os
import configparser

DEFAULT_INI = u"""\
; Настройки SAXSEV 3. Строки, начинающиеся с ';', — пояснения.

[alpha]
; сетка параметра регуляризации alpha: от 10^start до 10^end, per_decade значений на декаду
start = -10
end = 10
per_decade = 10

[grid]
; диапазон радиусов инерции, нм; auto — по диапазону q, как в старой программе
; (0.5*Rg_B(q_max) ... 1.5*Rg_B(q_min), Rg_B(q) = pi/q/sqrt(5/3))
rg_min = auto
rg_max = auto
; искать ли сам диапазон [Rg_min, Rg_max] внутри заданного (yes/no) и шаг перебора по логарифму
search_range = yes
range_factor = 1.25
; число узлов логарифмической сетки при переборе диапазонов
range_m = 40
; числа узлов M и расстановки узлов при переборе сеток в выбранном диапазоне
; log — равномерно логарифмическая, lin — равномерная, powP — степенная с показателем P
m_list = 40, 60, 80
layouts = log, lin, pow0.5, pow0.75, pow1.5, pow2, pow3
; как выбирать среди расстановок: log_first — если хотя бы одна логарифмическая сетка прошла условия,
; выбор только среди логарифмических, иначе среди всех (по умолчанию); all — все расстановки на равных;
; log_only — только логарифмические
layout_rule = log_first

[quadrature]
; способ интегрирования по Rg (в ядре, в S/V и её погрешности):
; spline — f между узлами — естественный кубический сплайн, интеграл берётся точно (по умолчанию);
; trap — трапеции по Rg, как в SAXSEV 2.x (с исправленным весом последнего узла)
method = spline

[selection]
; условия годности сетки (слайд «Критерии правильности выбора сетки», [КС2012] раздел 4):
; Phi в перегибе X должна лежать в [phi_min, phi_max]
phi_min = 0.5
phi_max = 2.0
; IMPMIN = (Phi_+ - Phi)/Phi не больше impmin_max (условие (26))
impmin_max = 0.05
; f_+ на краях диапазона не больше edge_frac от максимума (распределение умещается в диапазон)
edge_frac = 0.05
; какую сетку брать среди прошедших условия: max_m — с наибольшим числом узлов M, при равном M —
; с более чётким перегибом (по умолчанию); clarity — с самым чётким перегибом, при равенстве — с меньшим M
prefer = max_m
; сетки, чья чёткость перегиба меньше лучшей не больше чем на tie, считаются равными
tie = 0.02
; начало резкого роста Phi: d log Phi / d log alpha > rise_slope
rise_slope = 0.5

[errdev]
; ERRDEV: доля точек, где |I(f) - J| > k*S ([КС2015], (10)); k = 2 или 3
k = 2

[iterative]
; итерационный метод для шаров с интерференцией ([КС2022]); включается галочкой в мастере
phi = 0.1
; шагов в цикле, сколько последних шагов усреднять, сколько циклов
n_iter = 4
n_avg = 4
n_cycles = 3
; остановиться, когда отличие двух последних результатов меньше tol (0 — не останавливаться)
tol = 0.0
; нормировка структурного фактора: paper — как в статье 2022 года, S = I/I0 (по умолчанию);
; tail5 — как в SAXSEV 2.x, S дополнительно делится на среднее по пяти последним точкам q
s_norm = paper
; погрешности для I_iter = I_src/S на каждом шаге (в статье 2022 года об этом ничего не сказано);
; S_j — погрешности исходной интенсивности (столбец файла или sqrt|I|):
; scaled — S_j/S(q_j): делятся на тот же S, что и интенсивность — точный перенос погрешности,
;          Phi ~ 1 сохраняет смысл (по умолчанию);
; source — S_j без изменений;
; sqrt   — sqrt(I_iter), как в SAXSEV 2.1 (так следует из соглашения S_j = sqrt(I_j) статьи 2012 года)
sigma_mode = scaled

; как выбирать сетку для данных с интерференцией:
; self — для каждого диапазона [Rg_min, Rg_max] проводятся итерации при его alpha, и диапазон
;        проверяется по его же исправленной интенсивности I_iter (по умолчанию; около 40 с на набор);
; two  — два прохода: сетка по исходным данным, итерации, затем автовыбор по I_iter первого прохода;
; no   — одна сетка, выбранная по исходным данным, и итерации на ней
reselect = self
; шаг перебора Rg_min при reselect = self (крупнее обычного, чтобы перебор шёл быстрее)
range_factor = 1.4

[kernel]
; accurate — форм-фактор точно (таблица); legacy — как SAXSEV 2.x (quad/dblquad), для сравнения
mode = accurate
"""


# справка (кнопка «Справка», F1): формуляр — все формулы, места в коде, где они посчитаны, и проверки
HELP_PDF = ("Doc", "SAXSEV3_formulary.pdf")


def help_pdf_path():
    """Путь к PDF справки: папка Doc в папке программы (там, где лежит пакет saxsev2)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, *HELP_PDF)


# способы выбора сетки при интерференции ([iterative] reselect) и их названия в мастере
LAYOUT_RULE_KEYS = ("log_first", "all", "log_only")
LAYOUT_RULE_TEXT = ("сначала логарифмические, другие — если ни одна логарифмическая не прошла",
                    "все расстановки на равных",
                    "только логарифмические")
PREFER_KEYS = ("max_m", "clarity")
PREFER_TEXT = ("наибольшее число узлов M (при равном M — более чёткий перегиб)",
               "самый чёткий перегиб (при равенстве — меньше узлов)")
RESELECT_KEYS = ("self", "two", "no")
RESELECT_TEXT = ("для каждого диапазона Rg — итерации и проверка по его исправленной интенсивности (точнее, ~40 с)",
                 "два прохода: сетка по исходным данным, итерации, повторный выбор",
                 "одна сетка, выбранная по исходным данным")
# погрешности I_iter в итерациях ([iterative] sigma_mode) и их названия в мастере
SIGMA_MODE_KEYS = ("scaled", "source", "sqrt")
SIGMA_MODE_TEXT = ("S/S(q): погрешность исходной I, делённая на S (точнее всего)",
                   "погрешность исходной I без изменений (столбец файла или √I)",
                   "√I_iter, как в SAXSEV 2.1")


def _parser():
    cp = configparser.ConfigParser(inline_comment_prefixes=(";",))
    cp.read_string(DEFAULT_INI)
    return cp


def load_config(path=None):
    """Читает настройки; недостающие значения берутся по умолчанию."""
    cp = _parser()
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            cp.read_file(fh)
    return cp


def write_default(path):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(DEFAULT_INI)


def parse_layouts(text):
    """'log, lin, pow0.5' -> [('log', None), ('lin', None), ('pow', 0.5)]."""
    out = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if item.startswith("pow"):
            out.append(("pow", float(item[3:])))
        elif item in ("log", "lin"):
            out.append((item, None))
        else:
            raise ValueError("неизвестная расстановка узлов: %r" % item)
    return out


def parse_ints(text):
    return [int(x) for x in text.split(",") if x.strip()]


def as_bool(cp, section, key):
    return cp.getboolean(section, key)
