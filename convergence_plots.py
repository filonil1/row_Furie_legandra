"""
convergence_plots.py
====================
Визуализация сходимости рядов Фурье и полиномов Лежандра.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams.update({
    "text.usetex": False,
    "mathtext.fontset": "cm",
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})


def plot_convergence_comparison(n_vals_fourier, errs_fourier,
                                n_vals_legendre, errs_legendre,
                                title="Сравнение сходимости Фурье vs Лежандра",
                                save_path=None, metric="L2"):
    """
    Сравнительный график сходимости двух методов на логарифмической шкале.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # График 1: Линейная шкала
    ax1.semilogy(n_vals_fourier, errs_fourier, "o-", color="red", 
                 lw=2, ms=6, label="Ряд Фурье")
    ax1.semilogy(n_vals_legendre, errs_legendre, "s-", color="blue", 
                 lw=2, ms=6, label="Полиномы Лежандра")
    ax1.set_xlabel(r"$N$ (степень/число гармоник)")
    ax1.set_ylabel(f"Ошибка $||\\cdot||_{{{metric}}}$")
    ax1.set_title("Сходимость: логарифмическая шкала ошибки")
    ax1.grid(True, which="both", ls="-", lw=0.5, alpha=0.5)
    ax1.legend(loc="upper right", fontsize=10)
    ax1.set_xlim(left=0)
    
    # График 2: Лог-лог шкала (для определения степени)
    ax2.loglog(n_vals_fourier, errs_fourier, "o-", color="red", 
               lw=2, ms=6, label="Ряд Фурье")
    ax2.loglog(n_vals_legendre, errs_legendre, "s-", color="blue", 
               lw=2, ms=6, label="Полиномы Лежандра")
    
    # Добавляем опорные линии O(N^{-1}), O(N^{-2})
    n_ref = np.array([n_vals_fourier[0], n_vals_fourier[-1]])
    baseline_1 = errs_fourier[0] * (n_vals_fourier[0] / n_ref) ** 1
    baseline_2 = errs_fourier[0] * (n_vals_fourier[0] / n_ref) ** 2
    
    ax2.loglog(n_ref, baseline_1, "k--", alpha=0.4, lw=1, label=r"$O(N^{-1})$")
    ax2.loglog(n_ref, baseline_2, "k:", alpha=0.4, lw=2, label=r"$O(N^{-2})$")
    
    ax2.set_xlabel(r"$N$ (логарифмическая шкала)")
    ax2.set_ylabel(f"Ошибка (логарифмическая шкала)")
    ax2.set_title("Порядок сходимости (лог-лог)")
    ax2.grid(True, which="both", ls="-", lw=0.5, alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9)
    
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"  [сохранено] {save_path}")
    
    return fig


def plot_pointwise_error(x_arr, n_dict_approx, y_exact, 
                        title="Поточечная ошибка приближения",
                        save_path=None):
    """
    Визуализирует поточечную ошибку для разных приближений.
    
    n_dict_approx : dict
        {N: y_N} — приближения для разных N
    """
    fig, axes = plt.subplots(len(n_dict_approx), 1, 
                            figsize=(12, 3 * len(n_dict_approx)))
    
    if len(n_dict_approx) == 1:
        axes = [axes]
    
    for idx, (N, y_approx) in enumerate(sorted(n_dict_approx.items())):
        ax = axes[idx]
        
        error = np.abs(y_exact - y_approx)
        
        ax.semilogy(x_arr, error, color="darkred", lw=1.5, label=f"N = {N}")
        ax.fill_between(x_arr, error, alpha=0.3, color="red")
        ax.set_ylabel(f"$|e_{N}(x)|$")
        ax.set_title(f"Поточечная ошибка при N = {N}")
        ax.grid(True, which="both", ls="-", lw=0.5, alpha=0.5)
        ax.legend(loc="upper right")
        
        if idx == len(n_dict_approx) - 1:
            ax.set_xlabel("$x$")
    
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"  [сохранено] {save_path}")
    
    return fig


def plot_approximation_sequence(x_arr, y_exact, n_dict_approx,
                               title="Последовательность приближений",
                               save_path=None):
    """
    Показывает исходную функцию и приближения для разных N.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Исходная функция
    ax.plot(x_arr, y_exact, color="black", lw=2.5, label="Исходная функция",
           zorder=10)
    
    # Палитра цветов для приближений
    colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(n_dict_approx)))
    
    for (N, y_approx), color in zip(sorted(n_dict_approx.items()), colors):
        ax.plot(x_arr, y_approx, color=color, lw=1.3, alpha=0.8,
               label=f"N = {N}", linestyle="--")
    
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9, ncol=2)
    ax.grid(True, ls="--", lw=0.5, alpha=0.5)
    fig.tight_layout()
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"  [сохранено] {save_path}")
    
    return fig


def plot_convergence_rates(n_vals, errors, method_name="Фурье",
                          save_path=None):
    """
    Анализирует и визуализирует порядок сходимости на лог-лог диаграмме.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Основной график
    ax.loglog(n_vals, errors, "o-", color="darkblue", lw=2.5, 
             ms=8, label=f"{method_name}", markerfacecolor="lightblue",
             markeredgewidth=1.5)
    
    # Подгонка: ошибка ~ N^{-alpha}
    log_n = np.log(n_vals)
    log_err = np.log(errors)
    A = np.vstack([log_n, np.ones(len(log_n))]).T
    p, _ = np.linalg.lstsq(A, log_err, rcond=None)[0]
    alpha = -p
    
    # Теоретическая прямая
    n_fit = np.linspace(n_vals[0], n_vals[-1], 100)
    err_fit = errors[0] * (n_vals[0] / n_fit) ** alpha
    ax.loglog(n_fit, err_fit, "r--", lw=2, alpha=0.7,
             label=f"Подгонка: $O(N^{{-{alpha:.2f}}})$")
    
    ax.set_xlabel(r"$N$ (степень/число членов)", fontsize=12)
    ax.set_ylabel(r"Ошибка $||e_N||$", fontsize=12)
    ax.set_title(f"Анализ порядка сходимости: {method_name}", fontsize=13)
    ax.grid(True, which="both", ls="-", lw=0.5, alpha=0.6)
    ax.legend(loc="upper right", fontsize=11)
    
    # Текст с информацией о сходимости
    textstr = f"Порядок: $\\alpha \\approx {alpha:.3f}$\n"
    textstr += f"$N_{{min}} = {int(n_vals[0])}$,  $N_{{max}} = {int(n_vals[-1])}$"
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=11,
           verticalalignment='top', bbox=dict(boxstyle='round', 
           facecolor='wheat', alpha=0.8))
    
    fig.tight_layout()
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"  [сохранено] {save_path}")
    
    return fig, alpha


def plot_comparative_slices(x_arr, y_exact, y_fourier_dict, y_legendre_dict,
                           save_path=None):
    """
    Сравнивает аппроксимации Фурье и Лежандра на нескольких срезах.
    """
    n_samples = min(len(y_fourier_dict), len(y_legendre_dict), 3)
    
    fourier_ns = sorted(y_fourier_dict.keys())[-n_samples:]
    legendre_ns = sorted(y_legendre_dict.keys())[-n_samples:]
    
    fig, axes = plt.subplots(1, n_samples, figsize=(5*n_samples, 4.5))
    
    if n_samples == 1:
        axes = [axes]
    
    for idx, (ax, n_f, n_l) in enumerate(zip(axes, fourier_ns, legendre_ns)):
        ax.plot(x_arr, y_exact, "k-", lw=2.5, label="Точное решение", zorder=5)
        ax.plot(x_arr, y_fourier_dict[n_f], "r--", lw=1.8, 
               alpha=0.8, label=f"Фурье (N={n_f})")
        ax.plot(x_arr, y_legendre_dict[n_l], "b:", lw=2.2, 
               alpha=0.8, label=f"Лежандра (N={n_l})")
        
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.set_title(f"Сравнение при N ≈ {max(n_f, n_l)}")
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, ls="--", lw=0.5, alpha=0.5)
    
    fig.suptitle("Сравнение аппроксимаций: Фурье vs Лежандра", 
                fontsize=13, fontweight="bold")
    fig.tight_layout()
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"  [сохранено] {save_path}")
    
    return fig
