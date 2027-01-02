# -*- coding: utf-8 -*-
"""Запуск мастера SAXSEV 3 (tkinter):  python -m saxsev2"""


def main():
    from .gui_tk.wizard import main as run
    return run()


if __name__ == "__main__":
    main()
