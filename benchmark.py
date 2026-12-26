"""Бенчмарк умножения матриц: CPU vs CUDA (разные конфигурации блоков).
Требует заранее собранный бинарник:  nvcc -O3 -o matmul matmul.cu
Запуск: python3 benchmark.py
"""
import subprocess, re, random

def gen(fn, n, seed):
    random.seed(seed)
    with open(fn, 'w') as f:
        f.write(f"{n}\n")
        for _ in range(n):
            f.write(" ".join(str(round(random.uniform(-10, 10), 4)) for _ in range(n)) + "\n")

def run_once(sz):
    gen("matrix_a.txt", sz, 42)
    gen("matrix_b.txt", sz, 1337)
    out = subprocess.check_output(
        ["./matmul", "matrix_a.txt", "matrix_b.txt", "result_cuda.txt"], text=True)
    cpu = float(re.search(r"CPU: ([\d.]+) сек", out).group(1))
    t = {b: float(t) for t, b in
         re.findall(r"Время ядра: ([\d.]+) сек \(block (\d+)x\d+\)", out)}
    return cpu, t

if __name__ == "__main__":
    print("Size,CPU_sec,CUDA16_sec,CUDA32_sec,CPU_GFLOPS,CUDA16_GFLOPS,CUDA32_GFLOPS")
    for sz in [64, 128, 256, 512, 768, 1024]:
        cpu, t = run_once(sz)
        ops = 2 * sz**3 / 1e9
        print(f"{sz},{cpu:.6f},{t.get('16',0):.6f},{t.get('32',0):.6f},"
              f"{ops/cpu:.2f},{ops/t.get('16',1):.2f},{ops/t.get('32',1):.2f}")
