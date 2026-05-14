"""
fourier_numeric.py
==================
Быстрое векторизованное вычисление частичной суммы ряда Фурье
для функции на произвольном отрезке [a, b].

S_N(x) = a0/2 + Σ_{k=1}^N [ak·cos(2πk(x-a)/T) + bk·sin(2πk(x-a)/T)]
"""

import numpy as np


def fourier_partial_sum_ab(x_arr, a, b, a0_func, an_func, bn_func, N):
    """
    Parameters
    ----------
    x_arr           : np.ndarray  — точки вычисления
    a, b            : float       — границы отрезка
    a0_func         : callable () → float
    an_func, bn_func: callable (array_n) → array
    N               : int         — число гармоник

    Returns
    -------
    S_N : np.ndarray
    """
    T = b - a
    k = np.arange(1, N + 1, dtype=float)          # (N,)

    try:
        a_k = np.asarray(an_func(k), dtype=float)
        b_k = np.asarray(bn_func(k), dtype=float)
    except Exception:
        a_k = np.array([float(an_func(ki)) for ki in k])
        b_k = np.array([float(bn_func(ki)) for ki in k])

    # phase[i, j] = 2π·k[i]·(x[j]-a) / T   →  форма (N, M)
    phase = 2 * np.pi * np.outer(k, x_arr - a) / T

    series = (a_k[:, None] * np.cos(phase) +
              b_k[:, None] * np.sin(phase)).sum(axis=0)

    return float(a0_func()) / 2.0 + series


def piecewise_eval(x_arr, pieces_numeric):
    """
    Вычисляет кусочную функцию на массиве x.

    pieces_numeric : list of (callable, x_start, x_end)
    """
    y = np.zeros_like(x_arr, dtype=float)
    for i, (func, x0, x1) in enumerate(pieces_numeric):
        if i < len(pieces_numeric) - 1:
            mask = (x_arr >= x0) & (x_arr < x1)
        else:
            mask = (x_arr >= x0) & (x_arr <= x1)
        y[mask] = func(x_arr[mask])
    return y
