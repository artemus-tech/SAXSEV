# -*- coding: utf-8 -*-
"""Запуск мастера SAXSEV 3 (PyQt5):  python -m saxsev2"""
import sys


def main():
    try:
        from .gui_qt.wizard import main as run
    except ImportError as exc:
        sys.stderr.write("Не найден PyQt5 (%s).\n"
                         "Запустите setup_env.bat ещё раз или установите его командой:\n"
                         "    conda install -c conda-forge pyqt=5.15\n" % exc)
        return 1
    return run()


if __name__ == "__main__":
    sys.exit(main())
