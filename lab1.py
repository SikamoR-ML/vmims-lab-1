"""Лабораторная работа 1. Эмпирическая функция распределения и гистограмма."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

SIZES = (10, 100, 1000, 10000)
OUTPUT = Path(__file__).resolve().parent
rng = np.random.default_rng(42)
samples = {n: rng.uniform(0, 1, n) for n in SIZES}

fig_cdf, axes_cdf = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
fig_hist, axes_hist = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
print('n | столбцов | ошибка Fₙ | средняя квадратичная ошибка плотности')
for n, ax_cdf, ax_hist in zip(SIZES, axes_cdf.flat, axes_hist.flat):
    x = np.sort(samples[n])
    counts, edges = np.histogram(x, bins=n // 10, range=(0, 1))
    heights = counts / (n * np.diff(edges))
    error_cdf = max(np.max(np.arange(1, n + 1) / n - x),
                    np.max(x - np.arange(n) / n))
    error_density = np.mean((heights - 1) ** 2)

    ax_cdf.step(np.r_[0, x, 1], np.r_[0, np.arange(n) / n, 1],
                where='pre', label='Эмпирическая функция')
    ax_cdf.plot([0, 1], [0, 1], '--', color='red', label='F(x) = x')
    ax_cdf.set(title=f'n = {n}, D = {error_cdf:.4f}', xlabel='x', ylabel='F(x)', xlim=(0, 1), ylim=(0, 1))
    ax_cdf.grid(alpha=.25)
    ax_cdf.legend(fontsize=8)

    ax_hist.stairs(heights, edges, fill=True, alpha=.65, label='Гистограмма плотности')
    ax_hist.axhline(1, color='red', linestyle='--', label='Истинная плотность')
    ax_hist.set(title=f'n = {n}, столбцов = {n // 10}', xlabel='x', ylabel='Плотность', xlim=(0, 1))
    ax_hist.grid(alpha=.25)
    ax_hist.legend(fontsize=8)
    print(f'{n:5} | {n // 10:8} | {error_cdf:.5f} | {error_density:.5f}')

fig_cdf.suptitle('Эмпирическая функция распределения и F(x) = x')
fig_hist.suptitle('Гистограмма и плотность равномерного распределения')
fig_cdf.savefig(OUTPUT / 'empirical_cdf.png', dpi=180)
fig_hist.savefig(OUTPUT / 'histograms.png', dpi=180)
plt.show()
