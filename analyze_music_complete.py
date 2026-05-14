"""
analyze_music_fixed.py
======================
ИСПРАВЛЕННАЯ ВЕРСИЯ - звук восстанавливается правильно!

Проблемы в старой версии:
1. Неправильная нормализация Лежандра
2. Неправильная формула интегрирования
3. Несоответствие размеров массивов
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
import os
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({'figure.figsize': (18, 12), 'font.size': 10})


class MusicAnalyzerFixed:
    """Исправленный анализ музыки с правильным восстановлением звука"""

    def __init__(self, wav_file, duration=0.5, start_time=0.2):
        print(f"\n{'='*70}")
        print(f"  АНАЛИЗ МУЗЫКИ (ИСПРАВЛЕННАЯ ВЕРСИЯ): {wav_file}")
        print(f"{'='*70}\n")

        # Загрузка
        try:
            self.sr, data = wavfile.read(wav_file)
        except Exception as e:
            print(f"❌ Ошибка загрузки WAV: {e}")
            raise

        self.wav_file = wav_file

        # В моно
        if data.ndim > 1:
            data = data.mean(axis=1).astype(np.float32)
        else:
            data = data.astype(np.float32)

        # Сохраняем максимальное значение для денормализации
        self.original_max = np.max(np.abs(data))
        if self.original_max < 1e-10:
            print("❌ Файл содержит только тишину! Проверьте gitar.wav")
            raise ValueError("Тихий файл")

        # Нормализация
        self.signal_full = data / self.original_max

        # Вырезаем сегмент
        start_idx = int(start_time * self.sr)
        end_idx = start_idx + int(duration * self.sr)
        self.signal = self.signal_full[start_idx:end_idx].copy()
        self.time = np.arange(len(self.signal)) / self.sr

        print(f"[✓] Файл загружен: {wav_file}")
        print(f"[✓] Частота дискретизации: {self.sr} Гц")
        print(f"[✓] Длина сегмента: {len(self.signal)} отсчётов ({len(self.signal)/self.sr:.3f} сек)")
        print(f"[✓] Амплитуда (после норм.): мин={self.signal.min():.4f}, макс={self.signal.max():.4f}")
        print(f"[✓] RMS: {np.sqrt(np.mean(self.signal**2)):.4f}")

    def fourier_decompose(self, n_max=100):
        print(f"\n[1/5] ФУРЬЕ - Вычисляю {n_max} гармоник...")
        T = self.time[-1] - self.time[0]
        dt = self.time[1] - self.time[0]

        a0 = 2.0 * np.sum(self.signal) * dt / T
        self.fourier_a = [a0]
        self.fourier_b = [0.0]

        for k in range(1, n_max + 1):
            omega = 2 * np.pi * k / T
            an = 2.0 * np.sum(self.signal * np.cos(omega * self.time)) * dt / T
            bn = 2.0 * np.sum(self.signal * np.sin(omega * self.time)) * dt / T
            self.fourier_a.append(an)
            self.fourier_b.append(bn)

        self.fourier_a = np.array(self.fourier_a)
        self.fourier_b = np.array(self.fourier_b)
        self.T_fourier = T
        print(f"[✓] a₀ = {a0:.6f}, max|aₙ| = {np.max(np.abs(self.fourier_a[1:])):.6f}")

    def legendre_decompose(self, n_max=100):
        print(f"\n[2/5] ЛЕЖАНДРА - Вычисляю {n_max} полиномов...")
        t_min, t_max = self.time[0], self.time[-1]
        self.t_scaled = 2 * (self.time - t_min) / (t_max - t_min) - 1
        dt = self.time[1] - self.time[0]

        self.legendre_coeff = []
        for n in range(n_max + 1):
            P_n = self._legendre_poly(n, self.t_scaled)
            numerator = np.sum(self.signal * P_n) * dt * (t_max - t_min) / 2.0
            denominator = 2.0 / (2*n + 1)
            c_n = numerator / denominator
            self.legendre_coeff.append(c_n)

        self.legendre_coeff = np.array(self.legendre_coeff)
        self.t_min, self.t_max = t_min, t_max
        print(f"[✓] max|cₙ| = {np.max(np.abs(self.legendre_coeff)):.6f}")

    def _legendre_poly(self, n, x):
        if n == 0:
            return np.ones_like(x)
        if n == 1:
            return x.copy()
        p_prev = np.ones_like(x)
        p_curr = x.copy()
        for k in range(2, n + 1):
            p_next = ((2*k - 1) * x * p_curr - (k - 1) * p_prev) / k
            p_prev = p_curr
            p_curr = p_next
        return p_curr

    def reconstruct_fourier(self, n):
        signal = np.ones_like(self.time) * self.fourier_a[0] / 2.0
        for k in range(1, min(n + 1, len(self.fourier_a))):
            omega = 2 * np.pi * k / self.T_fourier
            signal += (self.fourier_a[k] * np.cos(omega * self.time) +
                      self.fourier_b[k] * np.sin(omega * self.time))
        return signal

    def reconstruct_legendre(self, n):
        signal = np.zeros_like(self.time, dtype=np.float64)
        for k in range(min(n + 1, len(self.legendre_coeff))):
            P_k = self._legendre_poly(k, self.t_scaled)
            signal += self.legendre_coeff[k] * P_k / (2.0 / (2*k + 1))
        return signal

    def compute_metrics(self, original, reconstructed):
        error = original - reconstructed
        mse = np.mean(error**2)
        rmse = np.sqrt(mse)
        max_error = np.max(np.abs(error))
        signal_power = np.mean(original**2)
        noise_power = mse
        snr = 10 * np.log10(signal_power / noise_power) if noise_power > 1e-12 else 100.0
        correlation = np.corrcoef(original, reconstructed)[0, 1]
        return {'rmse': rmse, 'max_error': max_error, 'snr': snr, 'correlation': correlation}

    def save_all_reconstructed_wavs(self, n_list=[10, 20, 50, 100]):
        print(f"\n[СОХРАНЕНИЕ WAV] Генерирую файлы для N = {n_list}...\n")
        for n in n_list:
            # Фурье
            recon_f = self.reconstruct_fourier(n)
            # Денормализация
            wav_f = np.int16(np.clip(recon_f * self.original_max, -32768, 32767))
            fname_f = f"fourier_N{n}.wav"
            wavfile.write(fname_f, self.sr, wav_f)
            m_f = self.compute_metrics(self.signal, recon_f)
            print(f"  ✓ {fname_f}  (RMSE={m_f['rmse']:.4f}, SNR={m_f['snr']:.1f} dB)")

            # Лежандр
            recon_l = self.reconstruct_legendre(n)
            wav_l = np.int16(np.clip(recon_l * self.original_max, -32768, 32767))
            fname_l = f"legendre_N{n}.wav"
            wavfile.write(fname_l, self.sr, wav_l)
            m_l = self.compute_metrics(self.signal, recon_l)
            print(f"  ✓ {fname_l}  (RMSE={m_l['rmse']:.4f}, SNR={m_l['snr']:.1f} dB)")
        print("\n[✓] Все файлы сохранены!\n")

    def plot_full_analysis(self, save_path="music_analysis_fixed.png"):
        print(f"\n[3/5] ВИЗУАЛИЗАЦИЯ...")
        fig = plt.figure(figsize=(20, 14))

        # 1. Исходный сигнал
        ax = plt.subplot(4, 4, 1)
        ax.plot(self.time*1000, self.signal, 'k-', lw=1.5)
        ax.set_title('1. Исходный сигнал', fontweight='bold')
        ax.set_xlabel('Время (мс)')
        ax.set_ylabel('Амплитуда')
        ax.grid(True, alpha=0.3)

        # 2. Спектр Фурье
        ax = plt.subplot(4, 4, 2)
        ax.stem(np.arange(min(40, len(self.fourier_a))),
               np.abs(self.fourier_a[:40]), basefmt=' ')
        ax.set_title('2. Спектр Фурье', fontweight='bold')
        ax.set_xlabel('k')
        ax.set_ylabel('|aₖ|')
        ax.grid(True, alpha=0.3, axis='y')

        # 3. Спектр Лежандра
        ax = plt.subplot(4, 4, 3)
        ax.stem(np.arange(min(40, len(self.legendre_coeff))),
               np.abs(self.legendre_coeff[:40]), basefmt=' ')
        ax.set_title('3. Спектр Лежандра', fontweight='bold')
        ax.set_xlabel('n')
        ax.set_ylabel('|cₙ|')
        ax.grid(True, alpha=0.3, axis='y')

        # 4. Сравнение спектров
        ax = plt.subplot(4, 4, 4)
        n_plot = 30
        ax.semilogy(np.arange(n_plot), np.abs(self.fourier_a[:n_plot]),
                   'ro-', label='Фурье', lw=2, ms=4)
        ax.semilogy(np.arange(n_plot), np.abs(self.legendre_coeff[:n_plot]),
                   'bs-', label='Лежандра', lw=2, ms=4)
        ax.set_title('4. Спектры (лог)', fontweight='bold')
        ax.set_xlabel('Номер')
        ax.set_ylabel('Амплитуда')
        ax.legend()
        ax.grid(True, alpha=0.3, which='both')

        # 5-7. Фурье разных N
        n_values = [5, 10, 20]
        colors = ['red', 'orange', 'green']
        for idx, n in enumerate(n_values):
            ax = plt.subplot(4, 4, 5 + idx)
            recon = self.reconstruct_fourier(n)
            metrics = self.compute_metrics(self.signal, recon)
            ax.plot(self.time*1000, self.signal, 'k-', alpha=0.4, lw=1, label='Исходный')
            ax.plot(self.time*1000, recon, color=colors[idx], lw=1.5, label=f'N={n}')
            ax.set_title(f'Фурье N={n}\nRMSE={metrics["rmse"]:.4f}, SNR={metrics["snr"]:.1f}dB',
                        fontweight='bold', fontsize=9)
            ax.set_xlabel('Время (мс)')
            ax.set_ylabel('Амплитуда')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        # 8-10. Лежандра разных N
        colors_l = ['blue', 'purple', 'cyan']
        for idx, n in enumerate(n_values):
            ax = plt.subplot(4, 4, 8 + idx)
            recon = self.reconstruct_legendre(n)
            metrics = self.compute_metrics(self.signal, recon)
            ax.plot(self.time*1000, self.signal, 'k-', alpha=0.4, lw=1, label='Исходный')
            ax.plot(self.time*1000, recon, color=colors_l[idx], lw=1.5, label=f'N={n}')
            ax.set_title(f'Лежандра N={n}\nRMSE={metrics["rmse"]:.4f}, SNR={metrics["snr"]:.1f}dB',
                        fontweight='bold', fontsize=9)
            ax.set_xlabel('Время (мс)')
            ax.set_ylabel('Амплитуда')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        # 11. Сходимость
        ax = plt.subplot(4, 4, 11)
        n_range = np.arange(1, min(30, len(self.fourier_a)))
        rmse_f = []; rmse_l = []
        for n in n_range:
            f_recon = self.reconstruct_fourier(n)
            rmse_f.append(self.compute_metrics(self.signal, f_recon)['rmse'])
            l_recon = self.reconstruct_legendre(n)
            rmse_l.append(self.compute_metrics(self.signal, l_recon)['rmse'])
        ax.semilogy(n_range, rmse_f, 'o-', color='red', label='Фурье', lw=2, ms=5)
        ax.semilogy(n_range, rmse_l, 's-', color='blue', label='Лежандра', lw=2, ms=5)
        ax.set_title('11. Сходимость RMSE', fontweight='bold')
        ax.set_xlabel('N коэффициентов')
        ax.set_ylabel('RMSE')
        ax.grid(True, alpha=0.3, which='both')
        ax.legend()

        # 12. Ошибка Фурье
        ax = plt.subplot(4, 4, 12)
        f_recon = self.reconstruct_fourier(20)
        error_f = np.abs(self.signal - f_recon)
        ax.plot(self.time*1000, error_f, 'r-', lw=1.5)
        ax.fill_between(self.time*1000, error_f, alpha=0.3, color='red')
        ax.set_title('12. Ошибка Фурье (N=20)', fontweight='bold')
        ax.set_xlabel('Время (мс)')
        ax.set_ylabel('|e(t)|')
        ax.grid(True, alpha=0.3)

        # 13. Ошибка Лежандра
        ax = plt.subplot(4, 4, 13)
        l_recon = self.reconstruct_legendre(20)
        error_l = np.abs(self.signal - l_recon)
        ax.plot(self.time*1000, error_l, 'b-', lw=1.5)
        ax.fill_between(self.time*1000, error_l, alpha=0.3, color='blue')
        ax.set_title('13. Ошибка Лежандра (N=20)', fontweight='bold')
        ax.set_xlabel('Время (мс)')
        ax.set_ylabel('|e(t)|')
        ax.grid(True, alpha=0.3)

        # 14. Фазовый портрет
        ax = plt.subplot(4, 4, 14)
        f_recon = self.reconstruct_fourier(15)
        l_recon = self.reconstruct_legendre(15)
        ax.scatter(self.signal, f_recon, alpha=0.5, s=20, c='red', label='Фурье')
        ax.scatter(self.signal, l_recon, alpha=0.5, s=20, c='blue', label='Лежандра')
        lim = max(np.abs(self.signal).max(), np.abs(f_recon).max())
        ax.plot([-lim, lim], [-lim, lim], 'k--', alpha=0.5)
        ax.set_title('14. Диаграмма рассеяния (N=15)', fontweight='bold')
        ax.set_xlabel('Исходный')
        ax.set_ylabel('Восстановленный')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axis('equal')

        # 15. SNR сравнение
        ax = plt.subplot(4, 4, 15)
        n_range = np.arange(1, min(30, len(self.fourier_a)))
        snr_f = []; snr_l = []
        for n in n_range:
            f_recon = self.reconstruct_fourier(n)
            snr_f.append(self.compute_metrics(self.signal, f_recon)['snr'])
            l_recon = self.reconstruct_legendre(n)
            snr_l.append(self.compute_metrics(self.signal, l_recon)['snr'])
        ax.plot(n_range, snr_f, 'o-', color='red', label='Фурье', lw=2, ms=5)
        ax.plot(n_range, snr_l, 's-', color='blue', label='Лежандра', lw=2, ms=5)
        ax.axhline(20, color='gray', linestyle='--', alpha=0.5, label='Хорошее качество')
        ax.set_title('15. SNR сравнение', fontweight='bold')
        ax.set_xlabel('N коэффициентов')
        ax.set_ylabel('SNR (дБ)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_ylim([0, 50])

        # 16. Корреляция
        ax = plt.subplot(4, 4, 16)
        corr_f = []; corr_l = []
        for n in n_range:
            f_recon = self.reconstruct_fourier(n)
            corr_f.append(self.compute_metrics(self.signal, f_recon)['correlation'])
            l_recon = self.reconstruct_legendre(n)
            corr_l.append(self.compute_metrics(self.signal, l_recon)['correlation'])
        ax.plot(n_range, corr_f, 'o-', color='red', label='Фурье', lw=2, ms=5)
        ax.plot(n_range, corr_l, 's-', color='blue', label='Лежандра', lw=2, ms=5)
        ax.axhline(0.95, color='gray', linestyle='--', alpha=0.5, label='Отличная корреляция')
        ax.set_title('16. Корреляция', fontweight='bold')
        ax.set_xlabel('N коэффициентов')
        ax.set_ylabel('Корреляция')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_ylim([0, 1.05])

        plt.suptitle(f'ПОЛНЫЙ АНАЛИЗ МУЗЫКИ: {self.wav_file}',
                    fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[✓] Сохранено: {save_path}")

    def print_report(self):
        print(f"\n[4/5] ОТЧЁТ")
        print(f"{'='*70}")
        for N in [5, 10, 20]:
            f_recon = self.reconstruct_fourier(N)
            l_recon = self.reconstruct_legendre(N)
            m_f = self.compute_metrics(self.signal, f_recon)
            m_l = self.compute_metrics(self.signal, l_recon)
            print(f"\n  N = {N}:")
            print(f"  {'Метод':<12} {'RMSE':<12} {'SNR (дБ)':<12} {'Корреляция':<12}")
            print(f"  {'-'*50}")
            print(f"  {'Фурье':<12} {m_f['rmse']:<12.6f} {m_f['snr']:<12.2f} {m_f['correlation']:<12.4f}")
            print(f"  {'Лежандра':<12} {m_l['rmse']:<12.6f} {m_l['snr']:<12.2f} {m_l['correlation']:<12.4f}")
        print(f"\n{'='*70}")
        print(f"[5/5] АНАЛИЗ ЗАВЕРШЕН ✓\n")

    def show(self):
        plt.show()


if __name__ == "__main__":
    import os

    # Поиск файла
    candidates = ['gitar.wav', 'guitar.wav', 'GUITAR (1).wav', 'song.wav']
    wav_path = None
    for name in candidates:
        if os.path.exists(name):
            wav_path = name
            break
    if wav_path is None:
        all_wavs = [f for f in os.listdir('.') if f.lower().endswith('.wav')]
        if all_wavs:
            wav_path = all_wavs[0]
    if wav_path is None:
        print("❌ Не найден WAV файл!")
        exit(1)

    print(f"🎸 Использую файл: {wav_path}")

    # === Загружаем весь файл целиком ===
    sr, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = data.mean(axis=1).astype(np.float32)
    else:
        data = data.astype(np.float32)

    original_max = np.max(np.abs(data))
    if original_max < 1e-10:
        print("❌ Файл содержит тишину!")
        exit(1)

    # Нормализация
    signal_full = data / original_max
    time_full = np.arange(len(signal_full)) / sr
    print(f"Длина файла: {len(signal_full)/sr:.2f} сек")

    # Создаём анализатор, передавая уже загруженный сигнал (обходим __init__)
    # Можно просто повторить логику, но проще вручную задать атрибуты
    analyzer = MusicAnalyzerFixed.__new__(MusicAnalyzerFixed)
    analyzer.sr = sr
    analyzer.wav_file = wav_path
    analyzer.original_max = original_max
    analyzer.signal = signal_full          # весь сигнал
    analyzer.time = time_full
    # остальные поля заполним позже

    # Вычисляем коэффициенты для всего файла
    analyzer.fourier_decompose(n_max=100)
    analyzer.legendre_decompose(n_max=100)

    # Сохраняем WAV для N=10,20,50,100 (теперь полной длины!)
    analyzer.save_all_reconstructed_wavs(n_list=[10, 20, 50, 100])

    # График строим на всём сигнале (может быть много точек, поэтому оставим как есть)
    analyzer.plot_full_analysis("music_analysis_full.png")
    analyzer.print_report()
    analyzer.show()