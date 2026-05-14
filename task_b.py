"""
task_b.py — Задание Б (рабочая версия для NumPy 2.x)
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

from config import OUTPUT_DIR, FILENAME_B, N1, N2, AUDIO_SEGMENT_DURATION
from fourier_plot import plot_task_b

# Совместимость с разными версиями NumPy
if hasattr(np, 'trapezoid'):
    trapz_func = np.trapezoid
elif hasattr(np, 'trapz'):
    trapz_func = np.trapz
else:
    # Своя реализация, если ничего нет
    def trapz_func(y, x):
        return np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2)

# Пытаемся импортировать librosa
try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False
    print("⚠️  librosa не установлена, использую scipy.io.wavfile")


def load_audio(path):
    """Загрузка WAV файла"""
    if HAS_LIBROSA:
        y, sr = librosa.load(path, sr=None, mono=True)
        return y.astype(np.float32), int(sr)
    else:
        sr, data = wavfile.read(path)
        if data.ndim > 1:
            data = data.mean(axis=1)
        y = data.astype(np.float32)
        if np.issubdtype(data.dtype, np.integer):
            y /= np.iinfo(data.dtype).max
        return y, int(sr)


def extract_segment(y, sr, duration=AUDIO_SEGMENT_DURATION):
    """Вырезает кусок из файла"""
    
    total_duration = len(y) / sr
    print(f"      общая длительность: {total_duration:.2f} сек")
    
    # Берём кусок из середины (с 30%)
    start_idx = int(len(y) * 0.3)
    n_samples = int(duration * sr)
    end_idx = min(start_idx + n_samples, len(y))
    
    seg = y[start_idx:end_idx].copy()
    t_seg = np.arange(len(seg)) / sr
    
    actual_duration = len(seg) / sr
    print(f"      вырезано: {actual_duration*1000:.0f} мс ({len(seg)} семплов)")
    
    return t_seg, seg


def compute_fourier_series(t, y, N):
    """Вычисляет ряд Фурье для сигнала y(t)"""
    
    T = t[-1] - t[0]  # период = длительность сегмента
    
    # Постоянная составляющая
    a0 = 2 * trapz_func(y, t) / T
    result = np.full_like(t, a0 / 2)
    
    print(f"      вычисляю {N} гармоник...")
    
    # Вычисляем гармоники
    for k in range(1, N + 1):
        omega = 2 * np.pi * k / T
        
        # Коэффициенты Фурье
        an = 2 * trapz_func(y * np.cos(omega * t), t) / T
        bn = 2 * trapz_func(y * np.sin(omega * t), t) / T
        
        # Добавляем гармонику
        result += an * np.cos(omega * t) + bn * np.sin(omega * t)
        
        # Показываем прогресс
        if k % 10 == 0 or k == N:
            print(f"        готово {k}/{N} гармоник")
    
    return result


def run_task_b(wav_path=None, show=True):
    print("\n" + "█" * 55)
    print("  ЗАДАНИЕ Б - АППРОКСИМАЦИЯ АУДИО")
    print("█" * 55)

    if not wav_path:
        print("\n⚠️  Укажите WAV файл: python main.py --wav песня.wav --all")
        return
    
    print(f"\n[1/4] Загружаю: {wav_path}")
    y, sr = load_audio(wav_path)
    print(f"      частота: {sr} Гц")
    print(f"      длительность: {len(y)/sr:.2f} сек")
    
    print(f"\n[2/4] Вырезаю сегмент для анализа...")
    t_seg, y_seg = extract_segment(y, sr, duration=0.2)
    
    # Нормализация
    max_val = np.max(np.abs(y_seg))
    if max_val > 1e-10:
        y_seg = y_seg / max_val
        print(f"      уровень сигнала: нормализован")
    else:
        print(f"      ⚠️  ВНИМАНИЕ: сигнал очень тихий или нулевой!")
    
    print(f"\n[3/4] Вычисляю ряд Фурье для N={N1}...")
    y_fourier_1 = compute_fourier_series(t_seg, y_seg, N1)
    
    print(f"\n[4/4] Вычисляю ряд Фурье для N={N2}...")
    y_fourier_2 = compute_fourier_series(t_seg, y_seg, N2)
    
    # Сохраняем график
    save_path = f"{OUTPUT_DIR}/{FILENAME_B}"
    plot_task_b(t_seg, y_seg, y_fourier_1, y_fourier_2, sr, save_path=save_path)
    
    print(f"\n✅ Готово! График сохранен: {save_path}")
    
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", default=None)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    
    run_task_b(wav_path=args.wav, show=not args.no_show)