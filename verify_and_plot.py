import subprocess
import numpy as np
import os
import time
import matplotlib.pyplot as plt


def generate_random_matrix(filename, size):
    """Генерирует случайную матрицу и сохраняет в файл."""
    matrix = np.random.rand(size, size) * 100
    np.savetxt(filename, matrix, fmt='%f')
    return matrix


def run_cpp_multiplier(cpp_path, size, file_a, file_b, file_c):
    """Запускает C++ программу и возвращает время выполнения в мс."""
    cmd = [cpp_path, str(size), file_a, file_b, file_c]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        for line in result.stdout.split('\n'):
            if "Execution time:" in line:
                time_ms = float(line.split(':')[1].strip().split()[0])
                return time_ms
    except subprocess.CalledProcessError as e:
        print(f"Ошибка при выполнении C++ для размера {size}:")
        print(e.stderr)
        return None
    except Exception as e:
        print(f"Не удалось распарсить вывод C++: {e}")
        return None


def main():
    cpp_executable = "out/build/x64-Debug/matrix-mul.exe"

    sizes = [200, 400, 800, 1200, 1600, 2000]

    cpp_times = []
    numpy_times = []

    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_a = os.path.join(current_dir, "matrix_a.txt")
    file_b = os.path.join(current_dir, "matrix_b.txt")
    file_c_cpp = os.path.join(current_dir, "matrix_c_cpp.txt")

    print("Начало тестирования производительности")
    print(f"Используемый исполняемый файл: {cpp_executable}\n")

    for size in sizes:
        print(f"Тестирование размера {size}x{size}")
        matrix_a = generate_random_matrix(file_a, size)
        matrix_b = generate_random_matrix(file_b, size)
        t_cpp = run_cpp_multiplier(cpp_executable, size, file_a, file_b, file_c_cpp)
        if t_cpp is None:
            print("Тестирование прервано из-за ошибки в C++.")
            return
        cpp_times.append(t_cpp)
        print(f"C++ время: {t_cpp:.2f} мс")

        start_np = time.perf_counter()
        matrix_c_numpy = np.dot(matrix_a, matrix_b)
        end_np = time.perf_counter()
        t_np = (end_np - start_np) * 1000
        numpy_times.append(t_np)
        print(f"NumPy время: {t_np:.2f} мс")

        matrix_c_cpp = np.loadtxt(file_c_cpp)
        if np.allclose(matrix_c_cpp, matrix_c_numpy, rtol=1e-4, atol=1e-4):
            print("Верификация: УСПЕШНО")
        else:
            print("Верификация: ОШИБКА (значения не совпадают)")

    print("\nВсе тесты завершены. Построение графика")

    plt.figure(figsize=(10, 6))
    plt.plot(sizes, cpp_times, marker='o', linestyle='-', color='b', linewidth=2, label='C++')
    plt.plot(sizes, numpy_times, marker='s', linestyle='--', color='r', linewidth=2, label='Python (NumPy)')
    plt.title('Зависимость времени умножения матриц от их размера (N на N)', fontsize=14, fontweight='bold')
    plt.xlabel('Размер матрицы N', fontsize=12)
    plt.ylabel('Время выполнения (мс)', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=11)
    plt.savefig('matrix_performance_plot.png', dpi=300)
    print("График сохранен под именем 'matrix_performance_plot.png'")
    plt.show()


if __name__ == "__main__":
    main()