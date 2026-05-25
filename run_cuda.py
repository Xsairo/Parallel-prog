import subprocess
import numpy as np
import os
import matplotlib.pyplot as plt


def generate_random_matrix(filename, size):
    matrix = np.random.rand(size, size) * 10
    np.savetxt(filename, matrix, fmt='%f')
    return matrix


def run_cuda_multiplier(exe_path, size, bx, by, file_a, file_b, file_c):
    cmd = [os.path.abspath(exe_path), str(size), str(bx), str(by), file_a, file_b, file_c]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        time_ms = None
        for line in result.stdout.split('\n'):
            if "Kernel time:" in line:
                time_ms = float(line.split(':')[1].strip().split()[0])
        return time_ms
    except subprocess.CalledProcessError as e:
        print(f"Ошибка CUDA: {e.stderr}")
        return None


def main():
    cpp_executable = "matrix_mul_cuda/x64/Debug/matrix_mul_cuda.exe"

    sizes = [200, 400, 800, 1200, 1600, 2000]
    block_configs = [(4, 4), (16, 16), (32, 32)]

    results = {f"{b[0]}x{b[1]}": [] for b in block_configs}

    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_a = os.path.join(current_dir, "matrix_a.txt")
    file_b = os.path.join(current_dir, "matrix_b.txt")
    file_c_gpu = os.path.join(current_dir, "matrix_c_gpu.txt")

    print("Запуск CUDA тестов")

    for size in sizes:
        print(f"\nМатрица размера {size}x{size}")
        matrix_a = generate_random_matrix(file_a, size)
        matrix_b = generate_random_matrix(file_b, size)
        matrix_c_numpy = np.dot(matrix_a, matrix_b)

        for bx, by in block_configs:
            config_str = f"{bx}x{by}"
            print(f"Блок {config_str:5} -> ", end="", flush=True)

            t_gpu = run_cuda_multiplier(cpp_executable, size, bx, by, file_a, file_b, file_c_gpu)

            if t_gpu is not None:
                results[config_str].append(t_gpu)
                print(f"{t_gpu:.4f} мс (Верификация: ", end="")

                matrix_c_gpu = np.loadtxt(file_c_gpu)
                if np.allclose(matrix_c_gpu, matrix_c_numpy, rtol=1e-3, atol=1e-3):
                    print("ОК)")
                else:
                    print("ОШИБКА)")
            else:
                results[config_str].append(None)

    for f in [file_a, file_b, file_c_gpu]:
        if os.path.exists(f):
            os.remove(f)

    plt.figure(figsize=(12, 7))
    for config_str in results:
        plt.plot(sizes, results[config_str], marker='o', linewidth=2, label=f'Размер блока: {config_str}')

    plt.title('Зависимость времени выполнения CUDA-ядра от размера матрицы и конфигурации блока', fontsize=12,
              fontweight='bold')
    plt.xlabel('Размер матрицы N', fontsize=11)
    plt.ylabel('Время выполнения ядра (мс)', fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.savefig('cuda_performance.png', dpi=300)
    plt.show()


if __name__ == "__main__":
    main()