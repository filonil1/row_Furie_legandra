"""
legendre_approximation.py
=========================
Аппроксимация функций полиномами Лежандра.

Полиномы Лежандра P_n(x) на [-1, 1] ортогональны с весом 1:
  ∫_{-1}^{1} P_n(x)P_m(x) dx = (2/(2n+1)) δ_{nm}

Для функции на произвольном отрезке [a, b]:
  1. Трансформируем: t = 2(x-a)/(b-a) - 1  →  x ∈ [a, b] ↔ t ∈ [-1, 1]
  2. Разлагаем в ряд по P_n(t)
  3. Вычисляем интегралы численно или символьно
"""

import numpy as np
from scipy.special import legendre
from scipy.integrate import quad


def legendre_poly_values(n, x):
    """
    Вычисляет значение P_n(x) полинома Лежандра степени n в точке x.
    
    P_0(x) = 1
    P_1(x) = x
    P_2(x) = (3x^2 - 1)/2
    ...
    
    Использует рекуррентное соотношение:
    (n+1)P_{n+1}(x) = (2n+1)x·P_n(x) - n·P_{n-1}(x)
    """
    if n == 0:
        return np.ones_like(x, dtype=float)
    if n == 1:
        return np.asarray(x, dtype=float)
    
    p_prev2 = np.ones_like(x, dtype=float)
    p_prev1 = np.asarray(x, dtype=float)
    
    for k in range(2, n + 1):
        p_curr = ((2*k - 1) * np.asarray(x, dtype=float) * p_prev1 - 
                  (k - 1) * p_prev2) / k
        p_prev2 = p_prev1
        p_prev1 = p_curr
    
    return p_prev1


def legendre_derivative(n, x):
    """
    Вычисляет производную P'_n(x) полинома Лежандра.
    
    Формула: P'_n(x) = n · (x·P_n(x) - P_{n-1}(x)) / (x^2 - 1)
    
    На концах [-1, 1] используется l'Hôpital или пределы.
    """
    x = np.asarray(x, dtype=float)
    
    # На границах используем специальные формулы
    p_n = legendre_poly_values(n, x)
    p_n1 = legendre_poly_values(n-1, x) if n > 0 else np.zeros_like(x)
    
    # Основная формула
    denom = x**2 - 1
    mask_safe = np.abs(denom) > 1e-10
    
    result = np.zeros_like(x, dtype=float)
    
    # Для безопасных точек
    if np.any(mask_safe):
        result[mask_safe] = n * (x[mask_safe] * p_n[mask_safe] - 
                                 p_n1[mask_safe]) / denom[mask_safe]
    
    # На границах
    if np.any(~mask_safe):
        # x → 1: P'_n(1) = n(n+1)/2
        # x → -1: P'_n(-1) = (-1)^{n+1} n(n+1)/2
        mask_1 = (x > 0.99) & ~mask_safe
        mask_m1 = (x < -0.99) & ~mask_safe
        
        if np.any(mask_1):
            result[mask_1] = n * (n + 1) / 2.0
        if np.any(mask_m1):
            result[mask_m1] = ((-1) ** (n + 1)) * n * (n + 1) / 2.0
    
    return result


def transform_to_legendre_domain(x, a, b):
    """
    Трансформирует точки x из [a, b] в [-1, 1].
    
    t = 2(x - a) / (b - a) - 1
    """
    return 2 * (np.asarray(x, dtype=float) - a) / (b - a) - 1


def transform_from_legendre_domain(t, a, b):
    """
    Обратная трансформация из [-1, 1] в [a, b].
    
    x = a + (b - a) * (t + 1) / 2
    """
    return a + (b - a) * (np.asarray(t, dtype=float) + 1) / 2


def compute_legendre_coefficients(func_pieces, a, b, N, symbolic=False):
    """
    Вычисляет коэффициенты разложения в ряд по полиномам Лежандра.
    
    c_n = (2n+1)/2 ∫_{-1}^{1} f(t) P_n(t) dt
    
    где f(t) — исходная функция в координатах t ∈ [-1, 1].
    
    Parameters
    ----------
    func_pieces : list of (callable, x_start, x_end)
        Кусочная функция в координатах [a, b]
    a, b : float
        Границы отрезка
    N : int
        Максимальное число полиномов для разложения
    symbolic : bool
        Если True, использует SymPy для точных интегралов (медленнее)
    
    Returns
    -------
    c : np.ndarray
        Коэффициенты c[n] для n = 0, 1, ..., N
    """
    
    c = np.zeros(N + 1, dtype=float)
    
    for n in range(N + 1):
        # Вычисляем интеграл ∫_a^b f(x) P_n(t(x)) |dt/dx| dx
        # где t = 2(x-a)/(b-a) - 1, dt/dx = 2/(b-a)
        
        def integrand_piece(x, piece_func, n_poly):
            t = transform_to_legendre_domain(x, a, b)
            return piece_func(x) * legendre_poly_values(n_poly, t)
        
        # Интегрируем по каждому куску
        integral = 0.0
        for func, x0, x1 in func_pieces:
            try:
                val, _ = quad(lambda x: integrand_piece(x, func, n),
                             x0, x1, limit=100, epsabs=1e-10, epsrel=1e-9)
                integral += val
            except Exception as e:
                print(f"    ⚠️  Ошибка при интегрировании куска [{x0}, {x1}]: {e}")
                integral += 0.0
        
        # Норма полинома Лежандра: ||P_n||^2 = 2/(2n+1)
        # c_n = (2n+1)/2 * ∫ f(x) P_n(t(x)) dx
        c[n] = (2 * n + 1) / 2.0 * integral
        
        print(f"  c_{n} = {c[n]:.6e}")
    
    return c


def legendre_partial_sum(x_arr, c, a, b):
    """
    Вычисляет частичную сумму разложения по полиномам Лежандра.
    
    S_N(x) = Σ_{n=0}^N c_n P_n(t(x))
    
    где t(x) = 2(x-a)/(b-a) - 1
    
    Parameters
    ----------
    x_arr : np.ndarray
        Точки, в которых вычисляем приближение
    c : np.ndarray or list
        Коэффициенты c[n]
    a, b : float
        Границы отрезка
    
    Returns
    -------
    S : np.ndarray
        Значения частичной суммы
    """
    x_arr = np.asarray(x_arr, dtype=float)
    t = transform_to_legendre_domain(x_arr, a, b)
    
    S = np.zeros_like(x_arr, dtype=float)
    
    for n, c_n in enumerate(c):
        if c_n != 0:  # Оптимизация
            P_n = legendre_poly_values(n, t)
            S += c_n * P_n
    
    return S


def convergence_legendre(x_arr, y_exact, func_pieces, a, b, 
                        n_values=None, metric="L2"):
    """
    Анализ сходимости разложения по полиномам Лежандра.
    
    Parameters
    ----------
    x_arr : np.ndarray
        Точки на отрезке [a, b]
    y_exact : np.ndarray
        Точное значение функции на x_arr
    func_pieces : list
        Определение функции кусочно
    a, b : float
        Границы отрезка
    n_values : list or None
        Максимальные степени полиномов для анализа
    metric : str
        "L2" или "Linf"
    
    Returns
    -------
    dict с ключами: 'n_values', 'errors', 'approximations', 'metric'
    """
    
    if n_values is None:
        n_values = [1, 2, 3, 5, 10, 15, 20, 30, 50]
    
    from convergence_analysis import compute_l2_error, compute_linf_error
    
    errors = []
    approximations = {}
    
    print("  Вычисляю коэффициенты Лежандра...")
    
    max_n = max(n_values)
    c_all = compute_legendre_coefficients(func_pieces, a, b, max_n)
    
    print("\n  Анализирую сходимость:")
    for N in n_values:
        c_truncated = c_all[:N+1]
        y_approx = legendre_partial_sum(x_arr, c_truncated, a, b)
        approximations[N] = y_approx
        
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
        'approximations': approximations,
        'coefficients': c_all,
        'metric': metric
    }


def print_legendre_report(conv_data):
    """Печатает отчёт о сходимости разложения Лежандра."""
    print("\n" + "=" * 70)
    print("  АНАЛИЗ СХОДИМОСТИ: ПОЛИНОМЫ ЛЕЖАНДРА")
    print("=" * 70)
    
    n_vals = conv_data['n_values']
    errors = conv_data['errors']
    metric = conv_data['metric']
    
    print(f"\nМетрика: ||·||_{{{metric}}}")
    print(f"\n{'N':>6} | {metric}-ошибка    | Отношение ошибок | Первые 5 коэфф.")
    print("-" * 75)
    
    for i, (n, err) in enumerate(zip(n_vals, errors)):
        if i > 0:
            ratio = errors[i-1] / err
            ratio_str = f"{ratio:.4f}"
        else:
            ratio_str = "—"
        
        print(f"{n:6d} | {err:.6e} | {ratio_str:>16s}")
    
    print("=" * 70 + "\n")
