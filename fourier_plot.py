"""
fourier_plot.py — визуализация.
Подписи и цвета берутся из config.py.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from config import LABEL_ORIGINAL, LABEL_N1, LABEL_N2, PLOT_TITLE

rcParams.update({
    "text.usetex": False, "mathtext.fontset": "cm",
    "font.family": "serif", "font.size": 12,
    "axes.titlesize": 13, "axes.labelsize": 12,
    "legend.fontsize": 11, "figure.dpi": 150,
})


def plot_task_a(x_arr, y_orig, y_s1, y_s2, a, b, save_path=None):
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(x_arr, y_orig, color="black", lw=2.0, label=LABEL_ORIGINAL)
    ax.plot(x_arr, y_s1,   color="red",   lw=1.5, label=LABEL_N1)
    ax.plot(x_arr, y_s2,   color="blue",  lw=1.2, label=LABEL_N2)
    ax.axhline(0, color="black", lw=0.6, alpha=0.4)
    ax.axvline(0, color="black", lw=0.6, alpha=0.4)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_title(PLOT_TITLE, pad=10)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, ls="--", lw=0.45, alpha=0.55)
    ax.minorticks_on()
    ax.grid(True, which="minor", ls=":", lw=0.3, alpha=0.3)
    ax.set_xlim(x_arr[0], x_arr[-1])
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        print(f"  [сохранено] {save_path}")
    return fig


def plot_task_b(t_arr, y_seg, y_s1, y_s2, sr, save_path=None):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    ax_t = axes[0]
    ax_t.plot(t_arr*1000, y_seg, color="black", lw=1.0, alpha=0.7, label=LABEL_ORIGINAL)
    ax_t.plot(t_arr*1000, y_s1,  color="red",   lw=1.5, ls="--",   label=LABEL_N1)
    ax_t.plot(t_arr*1000, y_s2,  color="blue",  lw=1.2, ls="-.",   label=LABEL_N2)
    ax_t.set_xlabel("Время (мс)")
    ax_t.set_ylabel("Амплитуда")
    ax_t.set_title(f"Аппроксимация аудиосигнала рядом Фурье  (sr = {sr} Гц)")
    ax_t.legend(framealpha=0.9)
    ax_t.grid(True, ls="--", lw=0.4, alpha=0.5)
    ax_f = axes[1]
    N_spec = min(100, len(y_seg)//2)
    fft_amp  = np.abs(np.fft.rfft(y_seg)[:N_spec]) / len(y_seg) * 2
    fft_freq = np.fft.rfftfreq(len(y_seg), d=1.0/sr)[:N_spec]
    w = (fft_freq[1]-fft_freq[0])*0.8 if len(fft_freq) > 1 else 10
    ax_f.bar(fft_freq, fft_amp, width=w, color="steelblue", alpha=0.75, edgecolor="none")
    ax_f.set_xlabel("Частота (Гц)")
    ax_f.set_ylabel(r"$|C_k|$")
    ax_f.set_title("Амплитудный спектр сегмента")
    ax_f.set_xlim(0, min(sr/2, 5000))
    ax_f.grid(True, ls="--", lw=0.4, alpha=0.5)
    fig.tight_layout(pad=2.5)
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        print(f"  [сохранено] {save_path}")
    return fig
