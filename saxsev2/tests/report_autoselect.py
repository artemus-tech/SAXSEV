# -*- coding: utf-8 -*-
"""Сводка теста автовыбора (autoselect_2012.py): summary.csv и рисунок delta по группам.

Запуск:  python report_autoselect.py <папка с cases*.csv> [папка с cases*.csv прогона с трапециями]
Пишет в первую папку summary.csv (строка на группу «распределение × шум») и delta_by_group.png.
"""
import os
import sys
import csv
import glob
import collections
import numpy as np

MODEL_NAMES = collections.OrderedDict([
    ("sz2012", "как в статье 2012 года: n = 5, β = 0,4"),
    ("narrow", "узкое распределение"),
    ("wide", "широкое распределение"),
    ("bimodal", "двугорбое распределение"),
])
ORDER = tuple(MODEL_NAMES)
NOISE = (0.3, 1.0, 3.0)


def load(folder):
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "cases*.csv"))):
        with open(path, encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    for r in rows:
        for k in ("noise_k", "d_sel", "d_any", "d_paper_glatter", "d_paper_best", "d_chosen_best", "seconds"):
            r[k] = float(r[k])
        r["n_valid_ranges"] = int(r["n_valid_ranges"])
        r["valid"] = r["valid"] in ("True", "true", "1")
    return rows


def groups(rows):
    out = collections.OrderedDict()
    for model in ORDER:
        for k in NOISE:
            sel = [r for r in rows if r["model"] == model and r["noise_k"] == k]
            if sel:
                out[(model, k)] = sel
    return out


def summary(rows):
    out = []
    for (model, k), sel in groups(rows).items():
        def a(key):
            return np.array([r[key] for r in sel])
        out.append(collections.OrderedDict([
            ("model", model), ("noise_k", k), ("n", len(sel)),
            ("d_sel_median", np.median(a("d_sel"))), ("d_sel_p10", np.percentile(a("d_sel"), 10)),
            ("d_sel_p90", np.percentile(a("d_sel"), 90)), ("d_sel_max", a("d_sel").max()),
            ("d_paper_median", np.median(a("d_paper_glatter"))),
            ("d_paper_p10", np.percentile(a("d_paper_glatter"), 10)),
            ("d_paper_p90", np.percentile(a("d_paper_glatter"), 90)),
            ("d_chosen_best_median", np.median(a("d_chosen_best"))),
            ("d_any_median", np.median(a("d_any"))),
            ("better_than_paper", int(np.sum(a("d_sel") < a("d_paper_glatter")))),
            ("valid_chosen", int(np.sum(a("valid")))),
            ("no_valid_range", int(np.sum(a("n_valid_ranges") == 0))),
            ("seconds_median", np.median(a("seconds"))),
        ]))
    return out


def write_summary(rows, path):
    out = summary(rows)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        for r in out:
            w.writerow(dict((k, ("%.3f" % v) if isinstance(v, float) else v) for k, v in r.items()))
    return out


def _spread(n, width, ncol=5):
    """Ровная (не случайная) раскладка n точек, отсортированных по значению: соседние по значению
    точки уходят попеременно влево и вправо от середины полосы шириной 2*width."""
    if n == 1:
        return np.zeros(1)
    cols = min(ncol, n)
    order = [0]
    for i in range(1, cols):
        order.append((i + 1) // 2 * (1 if i % 2 else -1))
    pos = np.array(order, dtype=float) / max(1, max(abs(o) for o in order)) * width
    return pos[np.arange(n) % cols]


def draw(series, path, suptitle=None, figsize=(8.0, 6.6)):
    """series: список (подпись, строки cases, столбец, цвет, маркер). Рисунок 2 x 2: распределения;
    по горизонтали — уровень шума k, по вертикали — delta (%) в логарифмическом масштабе;
    точки — отдельные наборы данных, короткая жирная черта справа — медиана."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

    fig, axes = plt.subplots(2, 2, figsize=figsize, sharey=True)
    fig.subplots_adjust(left=0.1, right=0.985, top=0.9 if suptitle else 0.94, bottom=0.2,
                        hspace=0.38, wspace=0.06)
    ns = len(series)
    step = 0.8 / ns
    allv = []
    for ax, model in zip(axes.ravel(), ORDER):
        for j, (label, rows, key, color, marker) in enumerate(series):
            g = groups(rows)
            for i, k in enumerate(NOISE):
                sel = g.get((model, k), [])
                if not sel:
                    continue
                v = np.sort(np.array([r[key] for r in sel]))
                allv.extend(v)
                x0 = i + (j - (ns - 1) / 2.0) * step
                ax.scatter(x0 - 0.03 + _spread(len(v), step * 0.28), v, s=9, color=color, marker=marker,
                           alpha=0.75, linewidths=0, zorder=3)
                med = np.median(v)
                ax.plot([x0 + step * 0.36, x0 + step * 0.52], [med, med], color=color, lw=2.4,
                        solid_capstyle="butt", zorder=4)
        ax.set_title(MODEL_NAMES[model], loc="left")
        ax.set_xticks(range(len(NOISE)))
        ax.set_xticklabels([("%g" % k).replace(".", ",") for k in NOISE])
        ax.set_xlim(-0.55, len(NOISE) - 0.45)
        ax.set_yscale("log")
        ax.grid(axis="y", color="#dddddd", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    lo = max(0.5, 10 ** np.floor(np.log10(min(allv))))
    hi = max(allv) * 1.3
    ticks = [t for t in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if lo <= t <= hi]
    for ax in axes.ravel():
        ax.set_ylim(lo * 0.9, hi)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: ("%g" % t).replace(".", ",")))
    for ax in axes[:, 0]:
        ax.set_ylabel("отклонение δ от точного f, %")
    for ax in axes[1, :]:
        ax.set_xlabel("уровень шума k (S = k·√I)")
    handles = [Line2D([], [], color=c, marker=m, ls="none", markersize=5) for _, _, _, c, m in series]
    handles.append(Line2D([], [], color="#444444", lw=2.4))
    labels = [s[0] for s in series] + ["медиана группы"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False)
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left")
    return fig


def main(folder, trap_folder=None):
    rows = load(folder)
    out = write_summary(rows, os.path.join(folder, "summary.csv"))
    d = np.array([r["d_sel"] for r in rows])
    p = np.array([r["d_paper_glatter"] for r in rows])
    print("наборов: %d; медиана delta автовыбора %.2f%%, сетки статьи %.2f%%; автовыбор лучше в %d" % (
        len(rows), np.median(d), np.median(p), int(np.sum(d < p))))
    series = [("автовыбор, интеграл сплайном", rows, "d_sel", "#1f4e9c", "o")]
    if trap_folder:
        series.append(("автовыбор, интеграл трапециями", load(trap_folder), "d_sel", "#6b8fc2", "^"))
    series.append(("сетка статьи (лог., M = 80, 1–60 нм), α по Глаттеру", rows, "d_paper_glatter", "#b35f00", "s"))
    fig = draw(series, os.path.join(folder, "delta_by_group.png"))
    fig.savefig(os.path.join(folder, "delta_by_group.png"), dpi=200, bbox_inches="tight")
    return rows, out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
