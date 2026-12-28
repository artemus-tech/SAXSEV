# -*- coding: utf-8 -*-
"""Чтение данных и запись результатов.

Файл данных — текст из столбцов чисел (разделители — пробелы, табуляция, запятая
или точка с запятой; строки с '#' в начале пропускаются):
  2 столбца: q, I                 — погрешности берутся как S = sqrt|I| (с предупреждением);
  3 столбца: q, I, S;
  4 столбца: q, I, dq, S          — как в SAXSEV 2.x (третий столбец — погрешность угла/q).
Единицы q: нм^-1 (по умолчанию) или А^-1 (тогда q умножается на 10).
"""
import io
import os
import numpy as np


class Data(object):
    def __init__(self, q, I, sigma, name="", sigma_given=True, note=""):
        self.q = np.asarray(q, dtype=float)
        self.I = np.asarray(I, dtype=float)
        self.sigma = np.asarray(sigma, dtype=float)
        self.name = name
        self.sigma_given = sigma_given
        self.note = note


def _read_numbers(path):
    rows = []
    with io.open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s[0] in "#;%!":
                continue
            s = s.replace(";", " ").replace(",", " ").replace("\t", " ")
            try:
                rows.append([float(v) for v in s.split()])
            except ValueError:
                continue          # строка заголовка
    if not rows:
        raise ValueError("в файле нет строк с числами")
    n = min(len(r) for r in rows)
    return np.array([r[:n] for r in rows], dtype=float)


def load_data(path, q_units="nm"):
    """Читает файл данных; возвращает Data. Точки с I <= 0 или S <= 0 отбрасываются."""
    a = _read_numbers(path)
    if a.shape[1] < 2:
        raise ValueError("нужно хотя бы два столбца: q и I")
    q, I = a[:, 0], a[:, 1]
    note = []
    if a.shape[1] >= 4:
        S, given = a[:, 3], True
    elif a.shape[1] == 3:
        S, given = a[:, 2], True
    else:
        S, given = np.sqrt(np.abs(I)), False
        note.append("погрешностей в файле нет: взято S = sqrt|I|")
    if q_units in ("A", "angstrom", "Å"):
        q = q * 10.0
    keep = np.isfinite(q) & np.isfinite(I) & np.isfinite(S) & (q > 0) & (I > 0) & (S > 0)
    if np.count_nonzero(~keep):
        note.append("отброшено точек с I <= 0, S <= 0 или q <= 0: %d" % np.count_nonzero(~keep))
    order = np.argsort(q[keep])
    return Data(q[keep][order], I[keep][order], S[keep][order], os.path.basename(path), given, "; ".join(note))


def save_table(path, columns, header):
    """Таблица столбцов в текстовый файл с заголовком-комментарием."""
    arr = np.column_stack([np.asarray(c, dtype=float) for c in columns])
    np.savetxt(path, arr, header=header, fmt="%.10e", encoding="utf-8")
