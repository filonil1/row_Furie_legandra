"""
convergence_analysis.py
======================
Анализ сходимости рядов Фурье.
Вычисляет погрешность для разных N и строит графики сходимости.
"""

import numpy as np
from scipy.integrate import quad
from fourier_numeric import fourier_partial_sum_ab, piecewise_eval


def compute_l2_error(x_arr, y_exact, y_approx):
    """
    Вычисляет L2-норму ошибки между точным и приближённым решением.
    
    ||error||_L2 = sqrt(∫(y_exact - y_approx)^2 dx)
    
    Для дискретной сетки используется квадратура трапеций.
    """
    dx = x_arr[1] - x_arr[0] if len(x_arr) > 1 else 1.0
    error_sq = np.sum((y_exact - y_approx) ** 2) * dx
    return np.sqrt(np.maximum(error_sq, 1e-15))


def compute_linf_error(y_exact, y_approx):
    """
    Вычисляет максимальную норму (Чебышёва):
    ||error||_∞ = max|y_exact - y_approx|
    """
    return np.max(np.abs(y_exact - y_approx))


def convergence_study(x_arr, y_exact, a, b, a0_func, an_func, bn_func, 
                     n_values=None, metric="L2"):
    """
    Вычисляет сходимость рядов Фурье для последовательности N.
    
    Parameters
    ----------
    x_arr : np.ndarray
        Точки, в которых вычисляем решение
    y_exact : np.ndarray
        Точное решение на x_arr
    a, b : float
        Границы отрезка
    a0_func, an_func, bn_func : callable
        Коэффициенты Фурье
    n_values : list or None
        Значения N для анализа. Если None, используется [1, 2, 5, 10, 20, 50, 100]
    metric : str
        "L2" или "Linf"
    
    Returns
    -------
    dict с ключами:
        'n_values': значения N
        'errors': погрешность для каждого N
        'metric': использованная норма
    """
    
    if n_values is None:
        n_values = [1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100]
    
    errors = []
    
    for N in n_values:
        y_approx = fourier_partial_sum_ab(x_arr, a, b, a0_func, an_func, bn_func, N)
        
        if metric == "L2":
            err = compute_l2_error(x_arr, y_exact, y_approx)
        elif metric == "Linf":
            err = compute_linf_error(y_exact, y_approx)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        errors.append(err)
        print(f"  N = {N:3d}: {metric:4s}-ошибка = {err:.6e}")
    
    return {
        'n_values': np.array(n_values),
        'errors': np.array(errors),
        'metric': metric
    }


def estimate_convergence_rate(n_values, errors):
    """
    Оценивает порядок сходимости.
    
    Если ошибка убывает как O(N^{-α}), возвращает α.
    Используется логарифмическая регрессия.
    
    Returns
    -------
    alpha : float
        Порядок сходимости (чем больше, тем быстрее сходится)
    """
    # log(error) ≈ -α * log(N) + const
    # α = -d(log error) / d(log N)
    
    log_n = np.log(n_values)
    log_err = np.log(errors)
    
    # Линейная регрессия
    A = np.vstack([log_n, np.ones(len(log_n))]).T
    coeff, _ = np.linalg.lstsq(A, log_err, rcond=None)[0]
    
    alpha = -coeff  # так как ошибка ~ N^{-alpha}
    
    return alpha


def analyze_pointwise_error(x_arr, y_exact, y_approx_dict):
    """
    Вычисляет поточечную ошибку для каждого приближения.
    
    y_approx_dict : dict
        {N: y_N} — приближения для разных N
    
    Returns
    -------
    dict с поточечными ошибками
    """
    pointwise_errors = {}
    
    for N, y_approx in y_approx_dict.items():
        err = np.abs(y_exact - y_approx)
        pointwise_errors[N] = err
    
    return pointwise_errors


def print_convergence_report(conv_data):
    """Печатает красивый отчёт о сходимости."""
    print("\n" + "=" * 70)
    print("  АНАЛИЗ СХОДИМОСТИ РЯДА ФУРЬЕ")
    print("=" * 70)
    
    n_vals = conv_data['n_values']
    errors = conv_data['errors']
    metric = conv_data['metric']
    
    print(f"\nМетрика: ||·||_{{{metric}}}")
    print(f"\n{'N':>6} | {metric}-ошибка    | Отношение ошибок")
    print("-" * 50)
    
    for i, (n, err) in enumerate(zip(n_vals, errors)):
        if i > 0:
            ratio = errors[i-1] / err
            print(f"{n:6d} | {err:.6e} | {ratio:.4f}")
        else:
            print(f"{n:6d} | {err:.6e} | —")
    
    alpha = estimate_convergence_rate(n_vals, errors)
    print(f"\nОцениваемый порядок сходимости: O(N^{{-{alpha:.2f}}})")
    print("=" * 70 + "\n")
