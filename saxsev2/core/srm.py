# -*- coding: utf-8 -*-
"""Метод статистической регуляризации [КС2012, (13)–(27)] и показатели решения.

Решение при параметре регуляризации alpha:
    f_alpha = (B + alpha*Omega)^-1 K^T Sigma J,   B = K^T Sigma K,  Sigma = diag(1/S_j^2),
неопределённость (23):
    Delta f_i = sqrt([(B + alpha*Omega)^-1]_ii),
матрица сглаживания Omega = D^T diag(C') D: D — вторые разности на неравной
сетке, C' — трапеции по внутренним узлам (как cast.gen_hessian в SAXSEV).

Показатели при каждом alpha:
    Phi    (24) = (1/N) sum ((I_j(f) - J_j)/S_j)^2 — оценочная функция,
    Phi_+  (27) — то же для f_+ = max(f, 0) (отрицательные значения заменены нулями),
    X      (25) = f^T Omega f — квадратичная форма (мера негладкости),
    IMPMIN [КС2015, (9)] = (Phi_+ - Phi)/Phi — то же, что условие (26) [КС2012],
    ERRDEV [КС2015, (10)] = доля точек, где |I_j(f) - J_j| > k*S_j (k = 2 или 3).
S_j берутся из данных (третий столбец файла); если их нет — S_j = sqrt|J_j|.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError

from .grids import trap_weights


def second_difference_matrix(rg):
    """D размера (M-2) x M: вторая производная в узлах 2..M-1 на неравном шаге."""
    rg = np.asarray(rg, dtype=float)
    m = rg.size
    D = np.zeros((m - 2, m))
    h = np.diff(rg)
    for k in range(m - 2):
        h0, h1 = h[k], h[k + 1]
        D[k, k] = 2.0 / (h0 * (h0 + h1))
        D[k, k + 1] = -2.0 / (h0 * h1)
        D[k, k + 2] = 2.0 / (h1 * (h0 + h1))
    return D


def omega_matrix(rg):
    """Omega = D^T diag(C') D ~ int (d^2 f/dRg^2)^2 dRg [КС2012, (13)–(15)]."""
    rg = np.asarray(rg, dtype=float)
    D = second_difference_matrix(rg)
    cp = trap_weights(rg[1:-1])
    return D.T @ (cp[:, None] * D)


def alpha_grid(start=-10.0, end=10.0, per_decade=10):
    """Равномерно логарифмическая сетка alpha от 10^start до 10^end."""
    n = int(round((end - start) * per_decade)) + 1
    return np.logspace(start, end, n)


class Solution(object):
    """Решение при одном alpha и его показатели."""

    __slots__ = ("alpha", "f", "fpos", "df", "I", "Ipos", "phi", "phi_pos", "X",
                 "impmin", "errdev", "positiv")

    def as_dict(self):
        return dict((k, getattr(self, k)) for k in self.__slots__)


class SRM(object):
    """Решатель для одного набора данных и одного ядра."""

    def __init__(self, K, J, sigma, Om, errdev_k=2.0):
        self.K = np.asarray(K, dtype=float)
        self.J = np.asarray(J, dtype=float)
        self.sigma = np.asarray(sigma, dtype=float)
        if np.any(~np.isfinite(self.sigma)) or np.any(self.sigma <= 0):
            raise ValueError("погрешности S_j должны быть положительными числами")
        self.Om = np.asarray(Om, dtype=float)
        self.N = self.J.size
        self.M = self.K.shape[1]
        w = 1.0 / self.sigma ** 2
        self.B = self.K.T @ (w[:, None] * self.K)
        self.g = self.K.T @ (w * self.J)
        self.errdev_k = float(errdev_k)
        self._eye = np.eye(self.M)
        # X = f^T Omega f = sum lam_k (v_k^T f)^2: так X не теряет точность при больших alpha,
        # когда f почти линейна и прямое произведение f^T Omega f даёт шум округления
        lam, V = np.linalg.eigh(self.Om)
        self._lam = np.clip(lam, 0.0, None)
        self._V = V

    def _inverse(self, alpha):
        A = self.B + alpha * self.Om
        try:
            c = cho_factor(A, lower=False, check_finite=False)
            return cho_solve(c, self._eye, check_finite=False)
        except (LinAlgError, ValueError):
            try:
                return np.linalg.inv(A)
            except LinAlgError:
                # A вырождена в машинной точности (крайне малое alpha). Старые numpy (Python 3.8)
                # возвращают здесь из inv бессмысленное решение, новые (Python 3.14) останавливают
                # весь расчёт; псевдообратная даёт такое же бессмысленное решение без остановки,
                # и перебор alpha идёт дальше. Где inv работает, ничего не меняется.
                return np.linalg.pinv(A, hermitian=True)

    def solve(self, alpha):
        """Решение и все показатели при данном alpha."""
        alpha = float(alpha)
        Ainv = self._inverse(alpha)
        s = Solution()
        s.alpha = alpha
        s.f = Ainv @ self.g
        s.fpos = np.clip(s.f, 0.0, None)
        s.df = np.sqrt(np.abs(np.diag(Ainv)))
        s.I = self.K @ s.f
        s.Ipos = self.K @ s.fpos
        r = (s.I - self.J) / self.sigma
        rp = (s.Ipos - self.J) / self.sigma
        s.phi = float(np.sum(r ** 2) / self.N)
        s.phi_pos = float(np.sum(rp ** 2) / self.N)
        s.X = float(np.sum(self._lam * (self._V.T @ s.f) ** 2))
        s.impmin = (s.phi_pos - s.phi) / s.phi if s.phi > 0 else np.inf
        s.errdev = float(np.count_nonzero(np.abs(r) > self.errdev_k) / self.N)
        nf = np.linalg.norm(s.f)
        s.positiv = float(np.linalg.norm(s.fpos) / nf) if nf > 0 else 1.0
        return s

    def scan(self, alphas, keep_f=False):
        """Показатели на сетке alpha. Возвращает словарь массивов."""
        alphas = np.asarray(alphas, dtype=float)
        keys = ("phi", "phi_pos", "X", "impmin", "errdev", "positiv")
        out = dict((k, np.empty(alphas.size)) for k in keys)
        out["alpha"] = alphas.copy()
        if keep_f:
            out["f"] = np.empty((alphas.size, self.M))
            out["df"] = np.empty((alphas.size, self.M))
        for i, a in enumerate(alphas):
            s = self.solve(a)
            for k in keys:
                out[k][i] = getattr(s, k)
            if keep_f:
                out["f"][i] = s.f
                out["df"][i] = s.df
        return out
