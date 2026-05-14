"""
main.py — все задания: A (Фурье), B (аудио), C (сходимость), D (БПФ + новый WAV).
Запуск для гитары:
    python main.py --all --wav gitar.wav
"""
import argparse
import os
import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt
from config import OUTPUT_DIR, A, B, PIECES, PIECES_NUMERIC, N1, N2, PLOT_RESOLUTION
from fourier_core import compute_fourier_coeffs_ab, print_latex_report
from fourier_numeric import fourier_partial_sum_ab, piecewise_eval
from fourier_plot import plot_task_a

# ========================== ЗАДАНИЕ D ==========================
def load_audio_segment(wav_path, start_sec=0.2, duration=0.2):
    sr, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = data.mean(axis=1).astype(np.float64)
    else:
        data = data.astype(np.float64)
    data /= np.max(np.abs(data))                    # нормализация
    start_idx = int(start_sec * sr)
    end_idx = start_idx + int(duration * sr)
    y = data[start_idx:end_idx]
    t = np.arange(len(y)) / sr
    return t, y, sr

def reconstruct_from_top_fft(y, N):
    spectrum = np.fft.rfft(y)
    mag = np.abs(spectrum)
    idx = np.argsort(mag)[::-1]                     # по убыванию амплитуды
    mask = np.zeros_like(spectrum, dtype=bool)
    mask[idx[:N]] = True
    return np.fft.irfft(spectrum * mask, n=len(y))

def run_task_d(wav_path, show=True):
    print("\n" + "█" * 60)
    print("  ЗАДАНИЕ D – БПФ‑сходимость + запись WAV")
    print("█" * 60)

    if not wav_path or not os.path.exists(wav_path):
        print(f"❌ Файл не найден: {wav_path}")
        return

    t, y, sr = load_audio_segment(wav_path, start_sec=0.2, duration=0.2)
    print(f"✓ Сегмент: {len(y)} отсчётов, SR={sr} Гц")

    N_values = [1, 2, 3, 5, 10, 20, 30, 50, 75, 100]
    errors = []
    approx_dict = {}

    print("Вычисление аппроксимаций…")
    for N in N_values:
        y_hat = reconstruct_from_top_fft(y, N)
        approx_dict[N] = y_hat
        rmse = np.sqrt(np.mean((y - y_hat) ** 2))
        errors.append(rmse)
        print(f"  N={N:3d}  RMSE={rmse:.6f}")

    # -------------------- График --------------------
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(t * 1000, y, 'k', lw=1)
    ax0.set_title("Исходный сегмент (0.2 с)"); ax0.set_xlabel("мс"); ax0.grid(alpha=0.3)

    ax1 = fig.add_subplot(gs[0, 1:])
    ax1.semilogy(N_values, errors, 'o-', color='crimson', lw=2, ms=6)
    ax1.set_title("Сходимость RMSE"); ax1.set_xlabel("Число гармоник N"); ax1.set_ylabel("RMSE")
    ax1.grid(True, which='both', alpha=0.4)

    for i, (N, color) in enumerate(zip([3, 10, 50], ['red', 'green', 'blue'])):
        ax = fig.add_subplot(gs[1, i])
        ax.plot(t * 1000, y, 'gray', lw=0.8, alpha=0.6, label='исходный')
        ax.plot(t * 1000, approx_dict[N], color=color, lw=1.5, label=f'N={N}')
        ax.set_title(f"N = {N}"); ax.set_xlabel("мс"); ax.legend(); ax.grid(alpha=0.3)

    fig.suptitle(f"БПФ‑сходимость: {os.path.basename(wav_path)}", fontsize=14, y=1.01)
    fig.tight_layout()
    save_png = os.path.join(OUTPUT_DIR, "fft_convergence.png")
    fig.savefig(save_png, dpi=150, bbox_inches='tight')
    print(f"✅ График сохранён: {save_png}")

    # -------------------- Сохранение WAV (восстановленный сигнал для N=50) --------------------
    N_export = 50
    y_export = reconstruct_from_top_fft(y, N_export)
    # нормализуем под 16-битный WAV
    y_int16 = np.int16(y_export / np.max(np.abs(y_export)) * 32767)
    wav_export_path = os.path.join(OUTPUT_DIR, f"reconstructed_N{N_export}.wav")
    wavfile.write(wav_export_path, sr, y_int16)
    print(f"✅ Восстановленный WAV сохранён: {wav_export_path}")

    if show:
        plt.show()

# ========================== ГЛАВНАЯ ФУНКЦИЯ ==========================
def main():
    parser = argparse.ArgumentParser(description="Лабораторная Фурье / Лежандр / БПФ")
    parser.add_argument("--all",     action="store_true", help="Все задания (A, B, C, D)")
    parser.add_argument("--convergence", action="store_true", help="Анализ сходимости (C)")
    parser.add_argument("--wav",     default=None, help="Путь к WAV‑файлу")
    parser.add_argument("--fft",     action="store_true", help="Запустить задание D (БПФ)")
    parser.add_argument("--no-show", action="store_true", help="Не показывать графики")
    parser.add_argument("--task",    default=None, help="Конкретное задание: A, B, C, D")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    show = not args.no_show

    run_a = True
    run_b = args.all or args.wav or args.task == "B"
    run_c = args.all or args.convergence or args.task == "C"
    run_d = args.fft or args.task == "D"

    if args.task:
        run_a = args.task.upper() == "A"
        run_b = args.task.upper() == "B"
        run_c = args.task.upper() == "C"
        run_d = args.task.upper() == "D"

    # Задание A
    if run_a:
        try:
            from task_a import run_task_a
            run_task_a(show=show)
        except Exception as e:
            print(f"❌ Ошибка в задании A: {e}")
    # Задание B
    if run_b:
        try:
            from task_b import run_task_b
            run_task_b(wav_path=args.wav, show=show)
        except Exception as e:
            print(f"❌ Ошибка в задании B: {e}")
    # Задание C
    if run_c:
        try:
            from task_c import run_task_c
            run_task_c(show=show)
        except Exception as e:
            print(f"❌ Ошибка в задании C: {e}")
    # Задание D
    if run_d:
        run_task_d(wav_path=args.wav, show=show)

    print("\n" + "═" * 55)
    print(f"   Все результаты лежат в: {os.path.abspath(OUTPUT_DIR)}")
    print("═" * 55)

if __name__ == "__main__":
    main()