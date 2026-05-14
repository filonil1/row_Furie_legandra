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