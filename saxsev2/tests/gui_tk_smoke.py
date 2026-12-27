# -*- coding: utf-8 -*-
"""Проверка мастера на tkinter без участия человека: проходит все шаги на демо-данных,
нажимает кнопки так же, как пользователь, и снимает снимок экрана после каждого шага.

Запуск (нужен X-дисплей, например виртуальный Xvfb, и программа import из ImageMagick для снимков):
    python gui_tk_smoke.py <папка для снимков> [phi]
phi > 0 — демо с интерференцией и итерационным методом.
"""
import os
import sys
import time
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from tkinter import messagebox  # noqa: E402

LOG = []


def _msg(title=None, message=None, *a, **k):
    LOG.append("СООБЩЕНИЕ: %s | %s" % (title, message))
    print(LOG[-1], flush=True)
    return True


for _n in ("showwarning", "showinfo", "showerror"):
    setattr(messagebox, _n, _msg)

from saxsev2.gui_tk.wizard import App  # noqa: E402


def shot(app, path):
    app.update()
    time.sleep(0.4)
    app.update()
    subprocess.call(["import", "-window", "root", path])
    print("снимок:", path, flush=True)


def wait(app, timeout=900):
    t0 = time.time()
    while app.busy and time.time() - t0 < timeout:
        app.update()
        time.sleep(0.05)
    app.update()


def main(out, phi=0.0):
    os.makedirs(out, exist_ok=True)
    app = App()
    app.geometry("1400x900+0+0")
    app.update()
    s = app.session
    # быстрые настройки перебора, чтобы проверка шла минуты, а не десятки минут
    s.cfg.set("grid", "range_factor", "1.4")
    s.cfg.set("grid", "m_list", "40, 60")
    # шаг 1: демо
    s.make_demo("sz2012", dict(n=5, beta=0.4), "ell", 1.0, phi, 1.0, 0)
    st = app.steps["shape"]
    st.shape.set("ell")
    st.eps.set("1")
    st.inter.set(phi > 0)
    st.phi.set(str(phi if phi > 0 else 0.1))
    st.update_inter()
    app.steps["data"].refresh()
    shot(app, os.path.join(out, "1_данные.png"))
    app.next()
    shot(app, os.path.join(out, "2_форма.png"))
    app.next()
    app.steps["range"].v["m_list"].set("40, 60")
    shot(app, os.path.join(out, "3_сетка.png"))
    app.next()
    app.steps["auto"].run()
    wait(app)
    shot(app, os.path.join(out, "4_автовыбор.png"))
    app.next()
    shot(app, os.path.join(out, "5_результат.png"))
    app.next()
    if phi > 0:
        app.steps["iter"].v["n_cycles"].set("2")
        app.steps["iter"].run()
        wait(app)
    shot(app, os.path.join(out, "6_итерации.png"))
    app.next()
    app.steps["save"].folder.set(os.path.join(out, "сохранено"))
    app.steps["save"].save()
    shot(app, os.path.join(out, "7_сохранение.png"))
    print("файлов сохранено:", len(os.listdir(os.path.join(out, "сохранено"))), flush=True)
    print("сообщений:", len(LOG), flush=True)
    app.destroy()


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
