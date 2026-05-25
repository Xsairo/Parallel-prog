#include <mpi.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <chrono>
#include <string>

using namespace std;

bool readMatrix(const string& filename, vector<double>& matrix, int size) {
    ifstream file(filename);
    if (!file.is_open()) return false;
    matrix.resize(size * size);
    for (int i = 0; i < size * size; ++i) {
        if (!(file >> matrix[i])) return false;
    }
    return true;
}

bool writeMatrix(const string& filename, const vector<double>& matrix, int size) {
    ofstream file(filename);
    if (!file.is_open()) return false;
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            file << matrix[i * size + j] << (j == size - 1 ? "" : " ");
        }
        file << "\n";
    }
    return true;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int num_procs, my_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    int size = 0;
    string fileA, fileB, fileC;

    if (argc >= 5) {
        size = stoi(argv[1]);
        fileA = argv[2];
        fileB = argv[3];
        fileC = argv[4];
    }
    else {
        if (my_rank == 0) {
            cerr << "Usage: mpiexec -n <p> ./matrix_mul_mpi <size> <fileA> <fileB> <fileC>\n";
        }
        MPI_Finalize();
        return 1;
    }

    if (size % num_procs != 0) {
        if (my_rank == 0) {
            cerr << "Error: Matrix size " << size << " must be divisible by number of processes " << num_procs << "\n";
        }
        MPI_Finalize();
        return 1;
    }

    int rows_per_proc = size / num_procs;

    vector<double> full_A, full_B, full_C;
    vector<double> local_A(rows_per_proc * size);
    vector<double> local_C(rows_per_proc * size, 0.0);
    vector<double> B(size * size);

    if (my_rank == 0) {
        if (!readMatrix(fileA, full_A, size) || !readMatrix(fileB, B, size)) {
            cerr << "Error reading input files\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
        full_C.resize(size * size);
    }

    double start_time = MPI_Wtime();

    MPI_Bcast(B.data(), size * size, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Scatter(full_A.data(), rows_per_proc * size, MPI_DOUBLE,
        local_A.data(), rows_per_proc * size, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    for (int i = 0; i < rows_per_proc; ++i) {
        for (int k = 0; k < size; ++k) {
            double r = local_A[i * size + k];
            for (int j = 0; j < size; ++j) {
                local_C[i * size + j] += r * B[k * size + j];
            }
        }
    }

    MPI_Gather(local_C.data(), rows_per_proc * size, MPI_DOUBLE,
        full_C.data(), rows_per_proc * size, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double end_time = MPI_Wtime();
    double duration_ms = (end_time - start_time) * 1000.0;

    if (my_rank == 0) {
        size_t data_volume_bytes = 3 * size * size * sizeof(double);
        writeMatrix(fileC, full_C, size);

        cout << "Execution Results" << "\n";
        cout << "Processes used: " << num_procs << "\n";
        cout << "Execution time: " << duration_ms << " ms" << "\n";
        cout << "Task volume: " << data_volume_bytes << " bytes" << "\n";
    }

    MPI_Finalize();
    return 0;
}