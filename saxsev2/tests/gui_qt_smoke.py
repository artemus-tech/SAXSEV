# -*- coding: utf-8 -*-
"""Проверка мастера на PyQt5 без участия человека: все шаги на демо-данных, снимок окна после каждого.

Запуск без экрана:  QT_QPA_PLATFORM=offscreen python gui_qt_smoke.py <папка для снимков> [phi]
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from PyQt5 import QtWidgets  # noqa: E402

LOG = []
for _n in ("critical", "warning", "information"):
    setattr(QtWidgets.QMessageBox, _n, staticmethod(lambda *a, **k: LOG.append(a[1:3]) or print("СООБЩЕНИЕ:", a[1:3], flush=True)))

from saxsev2.gui_qt.wizard import App  # noqa: E402


def main(out, phi=0.0):
    os.makedirs(out, exist_ok=True)
    qa = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    w = App()
    w.resize(1400, 900)
    w.show()

    def pump(t=0.3):
        t0 = time.time()
        while time.time() - t0 < t:
            qa.processEvents()
            time.sleep(0.02)

    def shot(name):
        pump()
        w.grab().save(os.path.join(out, name))
        print("снимок:", name, flush=True)

    def wait():
        while w.busy:
            pump(0.1)
        pump()

    s = w.session
    s.cfg.set("grid", "range_factor", "1.4")
    s.cfg.set("grid", "m_list", "40, 60")
    s.make_demo("sz2012", dict(n=5, beta=0.4), "ell", 1.0, phi, 1.0, 0)
    st = w.steps["shape"]
    st.radios["ell"].setChecked(True)
    st.eps.setText("1")
    st.phi.setText(str(phi if phi > 0 else 0.1))
    st.update_inter()
    st.inter.setChecked(phi > 0)
    w.steps["data"].refresh()
    shot("1_данные.png")
    w.next(); shot("2_форма.png")
    w.next(); w.steps["range"].e["m_list"].setText("40, 60"); shot("3_сетка.png")
    w.next(); w.steps["auto"].run(); wait(); shot("4_автовыбор.png")
    w.next(); shot("5_результат.png")
    w.next()
    if phi > 0:
        w.steps["iter"].e["n_cycles"].setText("2")
        w.steps["iter"].run(); wait()
    shot("6_итерации.png")
    w.next()
    w.steps["save"].folder.setText(os.path.join(out, "сохранено"))
    w.steps["save"].save()
    shot("7_сохранение.png")
    print("файлов сохранено:", len(os.listdir(os.path.join(out, "сохранено"))), flush=True)
    print("сообщений:", len(LOG), flush=True)
    w.close()


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
