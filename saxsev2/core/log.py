# -*- coding: utf-8 -*-
"""Журнал SAXSEV 3 (файл saxsev3.log): ошибки, предупреждения и все спорные места расчёта.

Уровни:
  ERROR    — ошибки расчёта и окна, с полным текстом (traceback);
  WARNING  — то, что меняет смысл результата или требует внимания: погрешностей в файле нет (взято sqrt|I|),
             отброшены точки, ни одна сетка или диапазон не прошли условия слайда (взят «запасной» выбор),
             перегиб X слабый или его нет («плечо»), условия ослаблены при выборе с интерференцией, матрица
             решателя вырождена (взята обычная обратная или псевдообратная), структурный фактор S <= 0 заменён
             единицей или очень мал, итерации не сходятся, предупреждения numpy (деление на ноль, переполнение)…;
  INFO     — ход расчёта: версии программ, данные, настройки, выбранные диапазон, сетка и alpha, шаги
             итераций, сохранение; спорные настройки — с пояснением, чем они спорны;
  DEBUG    — подробности: вердикт каждой пары диапазона и каждой сетки (Phi, IMPMIN, край f_+, чёткость
             перегиба, причины).
Файл — рядом с программой (в папке, где лежит пакет saxsev2); если туда нельзя писать — в домашней папке.
При 5 МБ начинается новый файл, три прежних хранятся (saxsev3.log.1 … .3). Строки этого запуска сохраняются
ещё и в «журнал.txt» вместе с результатами (шаг «Сохранение»).
Пока setup() не вызван (скрипты, тесты), журнал ничего не пишет.
"""
import logging
import logging.handlers
import os
import platform
import sys

ROOT = "saxsev2"
FILE_NAME = "saxsev3.log"
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_root = logging.getLogger(ROOT)
_root.addHandler(logging.NullHandler())
_state = {"path": None, "records": [], "ready": False}


def get(name):
    """Журнал части программы: get("autoselect") -> «saxsev2.autoselect»."""
    return logging.getLogger(ROOT + "." + name)


class _SessionHandler(logging.Handler):
    """Строки этого запуска — для «журнал.txt» при сохранении (не больше 20 000 строк)."""

    def emit(self, record):
        try:
            if len(_state["records"]) < 20000:
                _state["records"].append(self.format(record))
        except Exception:                                      # журнал не должен ронять расчёт
            pass


def program_dir():
    """Папка, в которой лежит пакет saxsev2 (корень распакованного репозитория)."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def setup(path=None):
    """Включить журнал (один раз). Возвращает путь к файлу журнала или None, если файл открыть не удалось."""
    if _state["ready"]:
        return _state["path"]
    _state["ready"] = True
    fmt = logging.Formatter(FORMAT, DATE_FORMAT)
    _root.setLevel(logging.DEBUG)
    _root.propagate = False
    cands = [path] if path else [os.path.join(program_dir(), FILE_NAME),
                                 os.path.join(os.path.expanduser("~"), FILE_NAME)]
    for cand in cands:
        try:
            h = logging.handlers.RotatingFileHandler(cand, maxBytes=5000000, backupCount=3, encoding="utf-8")
        except OSError:
            continue
        h.setFormatter(fmt)
        h.setLevel(logging.DEBUG)
        _root.addHandler(h)
        _state["path"] = cand
        break
    sh = _SessionHandler()
    sh.setFormatter(fmt)
    sh.setLevel(logging.DEBUG)
    _root.addHandler(sh)
    # предупреждения Python и numpy (RuntimeWarning: деление на ноль, переполнение…) — тоже в журнал
    logging.captureWarnings(True)
    pw = logging.getLogger("py.warnings")
    for hd in _root.handlers:
        if not isinstance(hd, logging.NullHandler):
            pw.addHandler(hd)
    pw.propagate = False
    _environment()
    return _state["path"]


def _environment():
    from .. import __version__
    lg = get("start")
    lg.info("=" * 100)
    vers = []
    for mod in ("numpy", "scipy", "matplotlib", "PyQt5.QtCore"):
        try:
            m = __import__(mod, fromlist=["x"])
            vers.append("%s %s" % (mod.split(".")[0], getattr(m, "__version__", getattr(m, "PYQT_VERSION_STR", "?"))))
        except Exception:
            pass
    lg.info("запуск SAXSEV %s: Python %s (%s), %s; %s", __version__, platform.python_version(), sys.executable,
            ", ".join(vers), platform.platform())
    lg.info("журнал: %s", _state["path"] or "файл открыть не удалось — строки только в «журнал.txt» при сохранении")


def path():
    """Путь к файлу журнала (None, если setup() не вызывался или файл не открылся)."""
    return _state["path"]


def session_text():
    """Все строки журнала этого запуска одной строкой (для «журнал.txt»)."""
    return "\n".join(_state["records"]) + ("\n" if _state["records"] else "")


_counts = {}


def limited(logger, key, msg, *args, limit=20, level=logging.WARNING):
    """Сообщение не больше limit раз за запуск: одинаковые предупреждения в переборах (сотни диапазонов)
    иначе забили бы журнал. После limit-го пишется одна строка о том, что дальше они не пишутся."""
    n = _counts.get(key, 0) + 1
    _counts[key] = n
    if n <= limit:
        logger.log(level, msg, *args)
    elif n == limit + 1:
        logger.log(level, "(дальше сообщения «%s» не пишутся: их больше %d за этот запуск)", key, limit)


def fmt_range(values, unit=""):
    """«a … b» для коротких сообщений (min и max конечных значений)."""
    import numpy as np
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return "—"
    return "%.4g … %.4g%s" % (v.min(), v.max(), unit)
