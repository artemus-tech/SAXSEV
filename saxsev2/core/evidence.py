# -*- coding: utf-8 -*-
"""Байесовская «вероятность данных» (evidence) для alpha и диапазона Rg — по образцу выбора
D_max у Хансена [Hansen 2000, J. Appl. Cryst. 33, 1415] и общей схеме [MacKay 1992, Neural Comput. 4, 415].

Модель метода статистической регуляризации [КС2012], записанная вероятностно:
  данные:  P(J | f) ~ exp(-chi2/2),      chi2 = sum_j (J_j - (K f)_j)^2 / S_j^2 = N*Phi;
  априори: P(f | alpha) ~ exp(-alpha*X/2), X = f^T Omega f  (интеграл (f'')^2, как в (25)).
Наиболее вероятное f при данном alpha — то же решение (22): f = (B + alpha*Omega)^(-1) K^T S^-2 J.
Вероятность данных при данных alpha и сетке (интеграл по всем f, гауссов):
  ln P(J | alpha, сетка) = -chi2/2 - alpha*X/2 - (1/2) ln det(B + alpha*Omega)
                           + (r/2) ln alpha + (1/2) ln det+(Omega) + const,
  r = M - 2 — ранг Omega (вторая производная не штрафует постоянную и линейную по Rg части f,
  по этим двум направлениям априорное распределение плоское), det+ — произведение ненулевых
  собственных чисел Omega, const одинакова для всех сеток с одним M (данные те же).
В максимуме по alpha выполняется alpha*X = gamma, gamma = sum_a lambda_a/(lambda_a + alpha) —
«число хорошо измеренных параметров» (lambda_a — собственные числа B относительно Omega),
и в среднем chi2 ~ N - gamma, то есть Phi ~ 1 - gamma/N: то же «Phi ~ 1» слайда.

Выбор диапазона по Хансену: для каждого диапазона [Rg_min, Rg_max] (сетка с одним и тем же M)
берётся ln P, максимальная по alpha (или сумма по сетке alpha — интеграл с равномерным априори
по ln alpha), и выбирается диапазон с наибольшей вероятностью.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def log_evidence(srm, alphas, rank_tol=1e-10):
    """Массив ln P(J | alpha, сетка) (без общей для всех сеток постоянной) для решателя srm (srm.py)."""
    lam = np.linalg.eigvalsh(srm.Om)
    top = lam.max()
    pos = lam > rank_tol * top
    r = int(pos.sum())
    logdet_om = float(np.sum(np.log(lam[pos])))
    out = np.empty(len(alphas))
    for i, a in enumerate(alphas):
        A = srm.B + a * srm.Om
        try:
            c, low = cho_factor(A, lower=False, check_finite=False)
        except np.linalg.LinAlgError:
            out[i] = -np.inf
            continue
        f = cho_solve((c, low), srm.g, check_finite=False)
        res = (srm.K @ f - srm.J) / srm.sigma
        chi2 = float(res @ res)
        X = float(f @ srm.Om @ f)
        logdet_a = 2.0 * float(np.sum(np.log(np.abs(np.diag(c)))))
        out[i] = -0.5 * chi2 - 0.5 * a * X - 0.5 * logdet_a + 0.5 * r * np.log(a) + 0.5 * logdet_om
    return out


def evidence_summary(srm, alphas):
    """(ln P в максимуме по alpha, alpha в максимуме, ln интеграла по ln alpha, массив ln P)."""
    le = log_evidence(srm, alphas)
    k = int(np.argmax(le))
    dln = np.log(alphas[1] / alphas[0]) if len(alphas) > 1 else 1.0
    top = le[k]
    marg = top + np.log(np.sum(np.exp(le - top)) * dln)
    return float(top), float(alphas[k]), float(marg), le
