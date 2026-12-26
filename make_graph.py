"""Построение графика производительности умножения матриц."""
import matplotlib.pyplot as plt

# Данные из реального прогона на Tesla T4 (Colab)
sizes     = [64, 128, 256, 512, 768, 1024]
gf_cpu    = [4.56, 5.26, 5.35, 4.74, 5.03, 5.08]
gf_cuda16 = [20.97, 99.86, 167.77, 195.37, 158.33, 122.62]
gf_cuda32 = [6.90, 59.92, 147.82, 180.52, 153.35, 120.88]

plt.figure(figsize=(12, 7))
plt.plot(sizes, gf_cpu,    'ro-', linewidth=2, markersize=8, label='CPU')
plt.plot(sizes, gf_cuda16, 'bs-', linewidth=2, markersize=8, label='CUDA 16x16')
plt.plot(sizes, gf_cuda32, 'g^-', linewidth=2, markersize=8, label='CUDA 32x32')

plt.xlabel('Размер матрицы (n × n)', fontsize=13)
plt.ylabel('Производительность (GFLOPS)', fontsize=13)
plt.title('Сравнение CPU и CUDA при умножении матриц (Tesla T4)', fontsize=15)
plt.legend(fontsize=12, loc='upper left')
plt.grid(True, alpha=0.3)

for x, y in zip(sizes, gf_cuda16):
    plt.annotate(f'{y:.0f}', (x, y), textcoords="offset points",
                 xytext=(0, 12), ha='center', fontsize=10, color='blue')

plt.tight_layout()
plt.savefig('performance_graph.png', dpi=300, bbox_inches='tight')
plt.show()
print("График сохранён как performance_graph.png")
