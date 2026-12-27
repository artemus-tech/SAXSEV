# -*- coding: utf-8 -*-
"""Графики мастера (общие для tkinter и PyQt5): рисуют на переданной Figure matplotlib."""
import numpy as np

from .core.inflection import log_derivatives

COL_MAIN = "#1f4e79"     # основная кривая
COL_POS = "#c55a11"      # f_+ / I(f_+)
COL_TRUE = "#548235"     # исходное (демо)
COL_GREY = "#8c8c8c"


def _style(ax):
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
    ax.title.set_size(10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_data(fig, data):
    fig.clear()
    ax = fig.add_subplot(111)
    if data is not None:
        ax.errorbar(data.q, data.I, yerr=data.sigma, fmt="o", ms=3, color=COL_MAIN, ecolor=COL_GREY,
                    elinewidth=0.8, capsize=0, label="J ± S")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("q, нм$^{-1}$")
        ax.set_ylabel("интенсивность J, отн. ед.")
        ax.set_title(data.name, loc="left")
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.text(0.5, 0.5, "данные не загружены", ha="center", va="center", transform=ax.transAxes, color=COL_GREY)
        ax.set_axis_off()
    _style(ax)
    fig.tight_layout()


def plot_auto(fig, gr, alpha=None):
    """X(alpha), |d log X / d log alpha| и Phi, Phi_+ для сетки gr; кандидаты в перегибы и выбранное alpha."""
    fig.clear()
    if gr is None:
        return
    cur = gr.curves
    al = cur["alpha"]
    x, ly, s, c = log_derivatives(al, cur["X"])
    axs = fig.subplots(3, 1, sharex=True)
    axs[0].loglog(al, cur["X"], color=COL_MAIN, lw=1.3)
    axs[0].set_ylabel("X(α)")
    axs[1].semilogx(al, np.abs(s), color=COL_MAIN, lw=1.3)
    axs[1].set_ylabel("|d lg X / d lg α|")
    axs[2].loglog(al, cur["phi"], color=COL_MAIN, lw=1.3, label="Φ")
    axs[2].loglog(al, cur["phi_pos"], color=COL_POS, lw=1.2, ls="--", label="Φ₊")
    axs[2].axhline(1.0, color=COL_GREY, lw=0.8)
    axs[2].set_ylabel("Φ, Φ₊")
    axs[2].set_xlabel("α")
    axs[2].legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axs:
        for i, cl, _ in gr.infl.candidates:
            ax.axvline(al[i], color="#bdd7ee", lw=0.8, zorder=0)
        ax.axvline(al[gr.infl.rise_index], color=COL_GREY, lw=0.8, ls=":", zorder=0)
        if alpha is not None:
            ax.axvline(alpha, color=COL_POS, lw=1.4)
        _style(ax)
    axs[0].set_title("%s: перегиб X (оранжевая линия), начало роста Φ (пунктир)" % gr.label, loc="left")
    fig.tight_layout()


def plot_result(fig, session):
    fig.clear()
    if session.sol is None:
        return
    g, s, d = session.grid, session.sol, session.data
    ax1 = fig.add_subplot(2, 2, (1, 3))
    ax1.fill_between(g.rg, s.f - s.df, s.f + s.df, color="#bdd7ee", lw=0, label="f ± Δf")
    ax1.plot(g.rg, s.f, color=COL_MAIN, lw=1.4, label="f")
    ax1.plot(g.rg, s.fpos, color=COL_POS, lw=1.0, ls="--", label="f₊")
    if session.true_f is not None:
        ft = session.true_f(g.rg)
        scale = np.sum(s.fpos) / max(np.sum(ft), 1e-300)
        ax1.plot(g.rg, ft * scale, color=COL_TRUE, lw=1.2, ls=":", label="исходное (в масштабе f₊)")
    ax1.axhline(0, color=COL_GREY, lw=0.6)
    ax1.set_xlabel("радиус инерции Rg, нм")
    ax1.set_ylabel("f(Rg), отн. ед.")
    ax1.set_title("Распределение объёмов по Rg, α = %.3g" % session.alpha, loc="left")
    ax1.legend(frameon=False, fontsize=8)
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.errorbar(d.q, d.I, yerr=d.sigma, fmt="o", ms=2.5, color=COL_GREY, ecolor="#d9d9d9", elinewidth=0.7,
                 capsize=0, label="J ± S")
    ax2.plot(d.q, s.I, color=COL_MAIN, lw=1.2, label="I(f)")
    ax2.plot(d.q, s.Ipos, color=COL_POS, lw=1.0, ls="--", label="I(f₊)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_ylabel("интенсивность")
    ax2.legend(frameon=False, fontsize=8)
    ax3 = fig.add_subplot(2, 2, 4, sharex=ax2)
    ax3.plot(d.q, (s.I - d.I) / d.sigma, "o", ms=2.5, color=COL_MAIN, label="(I(f) - J)/S")
    ax3.axhline(0, color=COL_GREY, lw=0.6)
    for k in (-2, 2):
        ax3.axhline(k, color=COL_GREY, lw=0.6, ls=":")
    ax3.set_xlabel("q, нм$^{-1}$")
    ax3.set_ylabel("невязка / S")
    for ax in (ax1, ax2, ax3):
        _style(ax)
    fig.tight_layout()


def plot_iterations(fig, session):
    fig.clear()
    steps = session.iter_steps
    if not steps:
        return
    g, d = (session.iter_grid or session.grid), session.data
    ax1 = fig.add_subplot(2, 2, (1, 3))
    shown = [st for st in steps if st.kind in ("zero", "average")]
    if steps[-1] not in shown:
        shown.append(steps[-1])
    cmap = __import__("matplotlib").cm.viridis
    for j, st in enumerate(shown):
        lab = "шаг 0 (без интерференции)" if st.kind == "zero" else (
            "после усреднения, шаг %d" % st.number if st.kind == "average" else "последний шаг %d" % st.number)
        ax1.plot(g.rg, st.fpos, color=cmap(j / max(1, len(shown) - 1)), lw=1.3, label=lab)
    if session.true_f is not None:
        ft = session.true_f(g.rg)
        scale = np.sum(steps[-1].fpos) / max(np.sum(ft), 1e-300)
        ax1.plot(g.rg, ft * scale, color="k", lw=1.0, ls=":", label="исходное")
    ax1.set_xlabel("радиус инерции Rg, нм")
    ax1.set_ylabel("f₊(Rg)")
    title = "Итерации с учётом интерференции, φ = %s" % session.cfg.get("iterative", "phi")
    if getattr(session, "auto2", None) is not None:
        title += "; 2-й проход: %s, α = %.3g" % (g.label, session.iter_alpha)
    ax1.set_title(title, loc="left", fontsize=9)
    ax1.legend(frameon=False, fontsize=7)
    ax2 = fig.add_subplot(2, 2, 2)
    last = [st for st in steps if st.kind == "iter"]
    if last:
        ax2.plot(d.q, last[-1].S, color=COL_MAIN, lw=1.2)
    ax2.axhline(1, color=COL_GREY, lw=0.6)
    ax2.set_ylabel("структурный фактор S(q)")
    ax2.set_xlabel("q, нм$^{-1}$")
    ax3 = fig.add_subplot(2, 2, 4)
    nums = [i for i, st in enumerate(steps) if np.isfinite(st.delta_prev)]
    ax3.semilogy(nums, [100 * steps[i].delta_prev for i in nums], "o-", color=COL_MAIN, ms=3, lw=1)
    ax3.axhline(1, color=COL_GREY, lw=0.6, ls=":")
    ax3.set_xlabel("номер записи (шаги и усреднения)")
    ax3.set_ylabel("δ к предыдущему, %")
    for ax in (ax1, ax2, ax3):
        _style(ax)
    fig.tight_layout()
