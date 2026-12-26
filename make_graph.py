"""Построение трёх графиков: время, ускорение, эффективность (CUDA vs CPU, Tesla T4).
Данные — реальный прогон в Colab (см. README). Запуск: python3 make_graph.py
"""
import matplotlib.pyplot as plt

sizes     = [64, 128, 256, 512, 768, 1024]
# время, сек
t_cpu     = [0.000115, 0.000797, 0.006276, 0.056624, 0.180129, 0.422363]
t_cuda16  = [0.000025, 0.000042, 0.000200, 0.001374, 0.005722, 0.017513]
t_cuda32  = [0.000076, 0.000070, 0.000227, 0.001487, 0.005908, 0.017765]
# производительность, GFLOPS
gf_cpu    = [4.56, 5.26, 5.35, 4.74, 5.03, 5.08]
gf_cuda16 = [20.97, 99.86, 167.77, 195.37, 158.33, 122.62]
gf_cuda32 = [6.90, 59.92, 147.82, 180.52, 153.35, 120.88]
PEAK_T4_FP64 = 254.4   # пиковая FP64 производительность Tesla T4, GFLOPS

# ---------- 1. Время от размера ----------
plt.figure(figsize=(9, 6))
plt.plot(sizes, t_cpu,    'ro-',  lw=2, ms=7, label='CPU')
plt.plot(sizes, t_cuda16, 'bs-',  lw=2, ms=7, label='CUDA 16x16')
plt.plot(sizes, t_cuda32, 'g^-',  lw=2, ms=7, label='CUDA 32x32')
plt.yscale('log')
plt.xlabel('Размер матрицы N'); plt.ylabel('Время, сек (лог-шкала)')
plt.title('Время умножения матриц T(N)'); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig('time_vs_N.png', dpi=300); plt.close()

# ---------- 2. Ускорение S(N) = T_cpu / T_cuda ----------
s16 = [c / g for c, g in zip(t_cpu, t_cuda16)]
s32 = [c / g for c, g in zip(t_cpu, t_cuda32)]
plt.figure(figsize=(9, 6))
plt.plot(sizes, s16, 'bs-', lw=2, ms=7, label='CUDA 16x16')
plt.plot(sizes, s32, 'g^-', lw=2, ms=7, label='CUDA 32x32')
plt.axhline(1, color='gray', ls='--', lw=1, label='S = 1 (окупаемость)')
plt.xlabel('Размер матрицы N'); plt.ylabel('Ускорение S = T_cpu / T_gpu')
plt.title('Ускорение GPU над CPU'); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig('speedup.png', dpi=300); plt.close()

# ---------- 3. Эффективность E = GFLOPS_actual / пик T4 ----------
e16 = [g / PEAK_T4_FP64 * 100 for g in gf_cuda16]
e32 = [g / PEAK_T4_FP64 * 100 for g in gf_cuda32]
plt.figure(figsize=(9, 6))
plt.plot(sizes, e16, 'bs-', lw=2, ms=7, label='CUDA 16x16')
plt.plot(sizes, e32, 'g^-', lw=2, ms=7, label='CUDA 32x32')
plt.axhline(100, color='gray', ls='--', lw=1, label='пик T4 FP64 (254.4 GFLOPS)')
plt.xlabel('Размер матрицы N'); plt.ylabel('Эффективность, % от пика T4')
plt.title('Эффективность относительно пиковой FP64 производительности T4')
plt.legend(); plt.grid(True, alpha=0.3); plt.ylim(0, 105)
plt.tight_layout(); plt.savefig('efficiency.png', dpi=300); plt.close()

print("Сохранены: time_vs_N.png, speedup.png, efficiency.png")
