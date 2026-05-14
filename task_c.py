"""
task_c.py
=========
Задание С - анализ сходимости и сравнение методов.

Вычисляет и визуализирует:
1. Сходимость рядов Фурье для разных N
2. Сходимость разложений по полиномам Лежандра
3. Поточечные ошибки
4. Сравнительный анализ
"""

import numpy as np
import matplotlib.pyplot as plt
from config import (A, B, PIECES, PIECES_NUMERIC, OUTPUT_DIR,
                   N1, N2, PLOT_RESOLUTION)
from fourier_core import compute_fourier_coeffs_ab
from fourier_numeric import fourier_partial_sum_ab, piecewise_eval
from convergence_analysis import (convergence_study, estimate_convergence_rate,
                                  print_convergence_report)
from legendre_approximation import (convergence_legendre, 
                                    print_legendre_report, PIECES)
from convergence_plots import (plot_convergence_comparison, plot_convergence_rates,
                               plot_pointwise_error, plot_approximation_sequence,
                               plot_comparative_slices)


def run_task_c(show=True):
    """
    Основная функция для анализа сходимости.
    """
    T = B - A
    
    print("\n" + "█" * 70)
    print("  ЗАДАНИЕ С - АНАЛИЗ СХОДИМОСТИ И СРАВНЕНИЕ МЕТОДОВ")
    print("█" * 70)
    
    # ========================================================================
    # ШАГИ ПОДГОТОВКИ
    # ========================================================================
    
    print("\n[1/6] Вычисляю коэффициенты Фурье (SymPy)...")
    coeffs = compute_fourier_coeffs_ab(PIECES, A, B)
    print("      ✓ Коэффициенты вычислены")
    
    print("\n[2/6] Формирую сетку x для анализа...")
    x_arr = np.linspace(A, B, PLOT_RESOLUTION, endpoint=False)
    y_exact = piecewise_eval(x_arr, PIECES_NUMERIC)
    print(f"      ✓ Сетка: {len(x_arr)} точек на [{A}, {B}]")
    
    # ========================================================================
    # АНАЛИЗ СХОДИМОСТИ: РЯДЫ ФУРЬЕ
    # ========================================================================
    
    print("\n[3/6] Анализирую сходимость РЯДОВ ФУРЬЕ...")
    print("      Вычисляю для разных N...")
    
    n_values_fourier = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100]
    
    fourier_conv = convergence_study(
        x_arr, y_exact, A, B,
        a0_func=coeffs["a0_func"],
        an_func=coeffs["an_func"],
        bn_func=coeffs["bn_func"],
        n_values=n_values_fourier,
        metric="L2"
    )
    
    print_convergence_report(fourier_conv)
    
    # ========================================================================
    # АНАЛИЗ СХОДИМОСТИ: ПОЛИНОМЫ ЛЕЖАНДРА
    # ========================================================================
    
    print("\n[4/6] Анализирую сходимость ПОЛИНОМОВ ЛЕЖАНДРА...")
    print("      Вычисляю коэффициенты и разложения...")
    
    n_values_legendre = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75]
    
    legendre_conv = convergence_legendre(
        x_arr, y_exact, PIECES, A, B,
        n_values=n_values_legendre,
        metric="L2"
    )
    
    print_legendre_report(legendre_conv)
    
    # ========================================================================
    # ВЫЧИСЛЕНИЕ ПРИБЛИЖЕНИЙ ДЛЯ ВИЗУАЛИЗАЦИИ
    # ========================================================================
    
    print("\n[5/6] Вычисляю приближения для избранных N...")
    
    vis_n_values = [2, 5, 10, 20, 50]
    fourier_approx_dict = {}
    legendre_approx_dict = {}
    
    for N in vis_n_values:
        # Фурье
        y_f = fourier_partial_sum_ab(
            x_arr, A, B,
            a0_func=coeffs["a0_func"],
            an_func=coeffs["an_func"],
            bn_func=coeffs["bn_func"],
            N=N
        )
        fourier_approx_dict[N] = y_f
        
        # Лежандра
        if N <= n_values_legendre[-1]:
            y_l = legendre_conv['approximations'].get(N)
            if y_l is not None:
                legendre_approx_dict[N] = y_l
    
    # ========================================================================
    # ПОСТРОЕНИЕ ГРАФИКОВ
    # ========================================================================
    
    print("\n[6/6] Строю графики сходимости...")
    
    # График 1: Сравнение сходимости
    fig1_path = f"{OUTPUT_DIR}/convergence_comparison.png"
    plot_convergence_comparison(
        fourier_conv['n_values'], fourier_conv['errors'],
        legendre_conv['n_values'], legendre_conv['errors'],
        title="Сравнение сходимости: ряды Фурье vs полиномы Лежандра",
        save_path=fig1_path,
        metric=fourier_conv['metric']
    )
    
    # График 2: Порядки сходимости (лог-лог)
    fig2a_path = f"{OUTPUT_DIR}/convergence_rate_fourier.png"
    fig_f, alpha_f = plot_convergence_rates(
        fourier_conv['n_values'], fourier_conv['errors'],
        method_name="Ряды Фурье",
        save_path=fig2a_path
    )
    print(f"  Фурье: порядок α ≈ {alpha_f:.3f}")
    
    fig2b_path = f"{OUTPUT_DIR}/convergence_rate_legendre.png"
    fig_l, alpha_l = plot_convergence_rates(
        legendre_conv['n_values'], legendre_conv['errors'],
        method_name="Полиномы Лежандра",
        save_path=fig2b_path
    )
    print(f"  Лежандра: порядок α ≈ {alpha_l:.3f}")
    
    # График 3: Последовательность приближений (Фурье)
    fig3_path = f"{OUTPUT_DIR}/fourier_sequence.png"
    plot_approximation_sequence(
        x_arr, y_exact, fourier_approx_dict,
        title="Последовательность приближений: ряды Фурье",
        save_path=fig3_path
    )
    
    # График 4: Последовательность приближений (Лежандра)
    fig4_path = f"{OUTPUT_DIR}/legendre_sequence.png"
    plot_approximation_sequence(
        x_arr, y_exact, legendre_approx_dict,
        title="Последовательность приближений: полиномы Лежандра",
        save_path=fig4_path
    )
    
    # График 5: Поточечная ошибка (Фурье)
    fig5a_path = f"{OUTPUT_DIR}/pointwise_error_fourier.png"
    plot_pointwise_error(
        x_arr, fourier_approx_dict, y_exact,
        title="Поточечная ошибка: ряды Фурье",
        save_path=fig5a_path
    )
    
    # График 6: Поточечная ошибка (Лежандра)
    fig5b_path = f"{OUTPUT_DIR}/pointwise_error_legendre.png"
    plot_pointwise_error(
        x_arr, legendre_approx_dict, y_exact,
        title="Поточечная ошибка: полиномы Лежандра",
        save_path=fig5b_path
    )
    
    # График 7: Сравнительные срезы
    fig6_path = f"{OUTPUT_DIR}/comparative_slices.png"
    plot_comparative_slices(
        x_arr, y_exact,
        fourier_approx_dict, legendre_approx_dict,
        save_path=fig6_path
    )
    
    # ========================================================================
    # ИТОГОВЫЙ ОТЧЁТ
    # ========================================================================
    
    print("\n" + "=" * 70)
    print("  ИТОГОВЫЙ ОТЧЁТ")
    print("=" * 70)
    
    err_fourier_10 = fourier_conv['errors'][np.where(fourier_conv['n_values'] == 10)[0][0]]
    err_legendre_10 = legendre_conv['errors'][np.where(legendre_conv['n_values'] == 10)[0][0]]
    
    print(f"\nОшибка при N = 10:")
    print(f"  Фурье:     {err_fourier_10:.6e}")
    print(f"  Лежандра:  {err_legendre_10:.6e}")
    print(f"  Соотношение: {err_fourier_10 / err_legendre_10:.2f}×")
    
    print(f"\nПорядки сходимости:")
    print(f"  Фурье:     O(N^{{-{alpha_f:.2f}}})")
    print(f"  Лежандра:  O(N^{{-{alpha_l:.2f}}})")
    
    print(f"\nВыводы:")
    if alpha_l > alpha_f:
        print(f"  ✓ Полиномы Лежандра сходятся БЫСТРЕЕ (α_L > α_F)")
    else:
        print(f"  ✓ Ряды Фурье сходятся БЫСТРЕЕ (α_F ≥ α_L)")
    
    print(f"\nГрафики сохранены в: {OUTPUT_DIR}/")
    print("  - convergence_comparison.png     (сравнение сходимости)")
    print("  - convergence_rate_fourier.png   (порядок Фурье)")
    print("  - convergence_rate_legendre.png  (порядок Лежандра)")
    print("  - fourier_sequence.png           (последовательность Фурье)")
    print("  - legendre_sequence.png          (последовательность Лежандра)")
    print("  - pointwise_error_fourier.png    (поточечная ошибка Фурье)")
    print("  - pointwise_error_legendre.png   (поточечная ошибка Лежандра)")
    print("  - comparative_slices.png         (сравнительные срезы)")
    
    print("=" * 70 + "\n")
    
    if show:
        plt.show()


if __name__ == "__main__":
    run_task_c(show=True)
