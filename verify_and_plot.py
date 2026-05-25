import subprocess
import numpy as np
import os
import matplotlib.pyplot as plt


def generate_random_matrix(filename, size):
    matrix = np.random.rand(size, size) * 10
    np.savetxt(filename, matrix, fmt='%f')
    return matrix


def run_omp_multiplier(cpp_path, size, threads, file_a, file_b, file_c):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    cmd = [cpp_path, str(size), file_a, file_b, file_c]
    try:
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        time_ms = None
        for line in result.stdout.split('\n'):
            if "Execution time:" in line:
                time_ms = float(line.split(':')[1].strip().split()[0])
        return time_ms
    except subprocess.CalledProcessError as e:
        print(f"Ошибка OpenMP для размера {size} на {threads} потоках: {e.stderr}")
        return None


def main():
    cpp_executable = "out/build/x64-Debug/matrix_mul_omp"

    sizes = [200, 400, 800, 1200, 1600, 2000]
    thread_counts = [1, 2, 4, 6, 12]
    results = {t: [] for t in thread_counts}
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_a = os.path.join(current_dir, "matrix_a.txt")
    file_b = os.path.join(current_dir, "matrix_b.txt")
    file_c_cpp = os.path.join(current_dir, "matrix_c_cpp.txt")
    print("Запуск экспериментов (OpenMP)")

    for size in sizes:
        print(f"\nГенерация матриц размера {size}x{size}")
        matrix_a = generate_random_matrix(file_a, size)
        matrix_b = generate_random_matrix(file_b, size)
        matrix_c_numpy = np.dot(matrix_a, matrix_b)

        for t in thread_counts:
            print(f"Запуск на {t} пот.", end="", flush=True)
            t_cpp = run_omp_multiplier(cpp_executable, size, t, file_a, file_b, file_c_cpp)

            if t_cpp is not None:
                results[t].append(t_cpp)
                print(f"{t_cpp:.2f} мс (Верификация: ", end="")
                matrix_c_cpp = np.loadtxt(file_c_cpp)
                if np.allclose(matrix_c_cpp, matrix_c_numpy, rtol=1e-4, atol=1e-4):
                    print("ОК)")
                else:
                    print("ОШИБКА РАСХОЖДЕНИЯ ДАННЫХ!)")
            else:
                results[t].append(None)
    for f in [file_a, file_b, file_c_cpp]:
        if os.path.exists(f):
            os.remove(f)

    print("\nПостроение графиков")
    plt.figure(figsize=(12, 7))
    for t in thread_counts:
        plt.plot(sizes, results[t], marker='o', label=f'Потоков: {t}')

    plt.title('Зависимость времени умножения от размера матрицы и числа потоков OpenMP', fontsize=12, fontweight='bold')
    plt.xlabel('Размер матрицы N', fontsize=11)
    plt.ylabel('Время выполнения (мс)', fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.savefig('omp_absolute_time.png', dpi=300)
    plt.show()


if __name__ == "__main__":
    main()