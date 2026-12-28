# -*- coding: utf-8 -*-
"""Итерационный метод для шаров с учётом интерференции [КС2022, раздел «Iterative method»].

Нулевое приближение f_+^(0) — решение по исходной интенсивности I_src при
выбранных сетке и alpha. Шаг итерации i:
  (1) по f_+^(i) и объёмной доле phi считаются I^(i) (с интерференцией, Перкус–Йевик)
      и I_0^(i) (без неё);
  (2) структурный фактор S^(i) = I^(i) / I_0^(i)                               (6)
  (3) приближённая интенсивность без интерференции I_iter^(i) = I_src / S^(i)  (7)
      (в числителе всегда исходная интенсивность);
  (4) по I_iter^(i) методом статистической регуляризации находится f_+^(i+1).
Модификация с промежуточным усреднением (для phi > 0.3 в статье): после n_iter
шагов функции последних n_avg шагов усредняются, и среднее служит началом
следующего цикла — «4 шага, пятый — усреднённый», как RunLoop/average в fbrowser.py.

Структурный фактор по умолчанию — как формула (6) статьи (s_norm="paper"): I и I_0 посчитаны
в одной нормировке, и S -> 1 при больших q само. s_norm="tail5" — как в SAXSEV 2.x: S ещё делится
на среднее по пяти последним точкам q (в старом коде это возмещало отсутствие множителя phi/V_mean
в интенсивности без интерференции). На модельных данных [КС2022] варианты отличаются на ~1e-4.

Сходимость контролируется относительным отличием delta(f^(i-1), f^(i)) двух
последовательных результатов (норма (29)); при tol > 0 расчёт останавливается,
когда оно меньше tol.

Погрешности для I_iter: в [КС2022] о них ничего не сказано. Пусть S_j — погрешности исходной
интенсивности (столбец файла или sqrt|I_src|). Варианты (sigma_mode, функция iter_sigma):
  "scaled" — S_j / S^(i)(q_j) (по умолчанию): исходная погрешность, делённая на тот же множитель,
             что и интенсивность в (7). Это точный перенос погрешности: при делении данных на S
             шум делится на то же S. Тогда решение по I_iter — то же самое, что подгонка исходных
             данных с их погрешностями моделью S·I_0: (I_iter − I_0)/(S_j/S) = (I_src − S·I_0)/S_j,
             и Phi, Phi_+, IMPMIN значат то же, что без итераций (Phi ~ 1 со слайда не меняет смысла);
  "source" — S_j без изменений;
  "sqrt"   — sqrt|I_iter|, как в SAXSEV 2.1 (VFDF(..., np.sqrt(iterationIntens[:,1])) в fbrowser.py)
             и как следует из соглашения S_j = sqrt(I_j) [КС2012, раздел 5].
Где S < 1 (малые q, сильная интерференция): source < sqrt < scaled; при S_j = sqrt(I_src)
sqrt|I_iter| = (S_j/S)·sqrt(S), то есть "sqrt" занижает шум I_iter в 1/sqrt(S) раз, а "source" —
в 1/S раз.
При усреднении погрешности не усредняются: усредняется f, по среднему f считается свой S^(i),
а по нему I_iter и погрешности следующего шага — по тому же правилу.
"""
import numpy as np

from .srm import SRM
from .grids import rel_deviation
from .py_vrij import structure_factor

SIGMA_MODES = ("scaled", "source", "sqrt")


def iter_sigma(sigma_src, J_it, S, mode="scaled"):
    """Погрешности для I_iter = I_src/S по правилу mode (см. описание модуля):
    "scaled" — sigma_src/S, "source" — sigma_src, "sqrt" — sqrt|I_iter|."""
    if mode == "scaled":
        return np.asarray(sigma_src, dtype=float) / S
    if mode == "source":
        return np.array(sigma_src, dtype=float)
    if mode == "sqrt":
        return np.sqrt(np.abs(J_it))
    raise ValueError("неизвестный способ погрешностей I_iter: %r (возможны: %s)" % (mode, ", ".join(SIGMA_MODES)))


class IterStep(object):
    __slots__ = ("number", "kind", "f", "fpos", "df", "S", "J", "sigma", "delta_prev", "phi")


def scan_iterated(q, J_src, sigma_src, rg, K, Om, alphas, phi, progress=None, **kw):
    """Итерационная процедура для каждого alpha сетки и показатели по полной модели.

    Для каждого alpha: итерации (параметры kw — как у iterate), итоговое f_+ и структурный
    фактор S по нему; затем по ПОЛНОЙ модели I_model = S(f_+) * K f (с интерференцией):
        Phi    = (1/N) sum ((S*K f - J_src)/S_src)^2,
        Phi_+  = то же для f_+,
        X      = f^T Omega f итогового решения.
    По этим кривым ищется перегиб X(alpha), как без интерференции.
    """
    alphas = np.asarray(alphas, dtype=float)
    n = alphas.size
    out = dict(alpha=alphas.copy(), phi=np.empty(n), phi_pos=np.empty(n), X=np.empty(n),
               impmin=np.empty(n), f=np.empty((n, K.shape[1])), df=np.empty((n, K.shape[1])))
    lam, V = np.linalg.eigh(Om)
    lam = np.clip(lam, 0.0, None)
    norm_s = kw.get("s_norm", "paper")
    for i, a in enumerate(alphas):
        steps = iterate(q, J_src, sigma_src, rg, K, Om, a, phi, **kw)
        last = [st for st in steps if st.kind in ("iter", "zero")][-1]
        f = last.f
        fpos = np.clip(f, 0.0, None)
        S = structure_factor(q, rg, fpos, phi, norm=norm_s) if np.any(fpos > 0) else np.ones_like(q)
        r = (S * (K @ f) - J_src) / sigma_src
        rp = (S * (K @ fpos) - J_src) / sigma_src
        out["phi"][i] = np.sum(r ** 2) / r.size
        out["phi_pos"][i] = np.sum(rp ** 2) / rp.size
        out["X"][i] = float(np.sum(lam * (V.T @ f) ** 2))
        out["impmin"][i] = (out["phi_pos"][i] - out["phi"][i]) / out["phi"][i]
        out["f"][i] = f
        out["df"][i] = last.df
        if progress is not None:
            progress(i + 1, n)
    return out


def iterate(q, J_src, sigma_src, rg, K, Om, alpha, phi, n_iter=4, n_avg=4, n_cycles=3,
            tol=0.0, s_norm="paper", sigma_mode="scaled", average=True, progress=None):
    """Итерационная процедура; возвращает список шагов IterStep (шаг 0 — нулевое приближение)."""
    q = np.asarray(q, dtype=float)
    J_src = np.asarray(J_src, dtype=float)
    sigma_src = np.asarray(sigma_src, dtype=float)
    steps = []

    def srm_step(J, sigma):
        return SRM(K, J, sigma, Om).solve(alpha)

    s0 = srm_step(J_src, sigma_src)
    st = IterStep()
    st.number, st.kind = 0, "zero"
    st.f, st.fpos, st.df = s0.f, s0.fpos, s0.df
    st.S, st.J, st.sigma, st.delta_prev, st.phi = np.ones_like(q), J_src, sigma_src, np.nan, s0.phi
    steps.append(st)
    f_cur = s0.fpos
    number = 0
    total = n_cycles * n_iter
    for cycle in range(int(n_cycles)):
        cycle_f = []
        for it in range(int(n_iter)):
            number += 1
            S = structure_factor(q, rg, f_cur, phi, norm=s_norm)
            J_it = J_src / S
            sig_it = iter_sigma(sigma_src, J_it, S, sigma_mode)
            s = srm_step(J_it, sig_it)
            st = IterStep()
            st.number, st.kind = number, "iter"
            st.f, st.fpos, st.df = s.f, s.fpos, s.df
            st.S, st.J, st.sigma, st.phi = S, J_it, sig_it, s.phi
            st.delta_prev = rel_deviation(rg, f_cur, s.fpos) if np.any(f_cur > 0) else np.nan
            steps.append(st)
            cycle_f.append(s.fpos)
            f_cur = s.fpos
            if progress is not None:
                progress(number, total)
            if tol > 0 and st.delta_prev < tol:
                return steps
        if average and len(cycle_f) >= 1:
            f_avg = np.mean(cycle_f[-int(n_avg):], axis=0)
            st = IterStep()
            st.number, st.kind = number, "average"
            st.f, st.fpos, st.df = f_avg, f_avg, steps[-1].df
            st.S, st.J, st.sigma, st.phi = steps[-1].S, steps[-1].J, steps[-1].sigma, np.nan
            st.delta_prev = rel_deviation(rg, f_cur, f_avg)
            steps.append(st)
            f_cur = f_avg
    return steps
