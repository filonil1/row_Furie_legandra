"""
task_a.py — Задание А.
Все настройки — в config.py, этот файл не трогай.
"""

import numpy as np
import matplotlib.pyplot as plt

from config          import (A, B, PIECES, PIECES_NUMERIC,
                              N1, N2, PERIODS_TO_SHOW, PLOT_RESOLUTION,
                              OUTPUT_DIR, FILENAME_A)
from fourier_core    import compute_fourier_coeffs_ab, print_latex_report
from fourier_numeric import fourier_partial_sum_ab, piecewise_eval
from fourier_plot    import plot_task_a


def run_task_a(show=True):
    T = B - A
    print("\n" + "█" * 55)
    print("  ЗАДАНИЕ А")
    print("█" * 55)

    print("\n[1/4] Вычисляю коэффициенты (SymPy)...")
    coeffs = compute_fourier_coeffs_ab(PIECES, A, B)
    print_latex_report(coeffs, A, B)

    print("[2/4] Формирую сетку x...")
    x_one  = np.linspace(A, B, PLOT_RESOLUTION, endpoint=False)
    y_one  = piecewise_eval(x_one, PIECES_NUMERIC)
    extra  = PERIODS_TO_SHOW - 1
    x_full = np.concatenate([x_one + k * T for k in range(-extra, extra + 1)])
    y_full = np.tile(y_one, 2 * extra + 1)

    print(f"[3/4] Вычисляю S_{N1} и S_{N2}...")
    kw = dict(a=A, b=B,
              a0_func=coeffs["a0_func"],
              an_func=coeffs["an_func"],
              bn_func=coeffs["bn_func"])
    y_s1 = fourier_partial_sum_ab(x_full, **kw, N=N1)
    y_s2 = fourier_partial_sum_ab(x_full, **kw, N=N2)

    print("[4/4] Строю график...")
    save_path = f"{OUTPUT_DIR}/{FILENAME_A}"
    plot_task_a(x_full, y_full, y_s1, y_s2, A, B, save_path=save_path)

    print(f"\n✓ Готово → {save_path}")
    if show:
        plt.show()


if __name__ == "__main__":
    run_task_a(show=True)
