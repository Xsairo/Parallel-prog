#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <cuda_runtime.h>

using namespace std;

__global__ void matrixMulKernel(const double* A, const double* B, double* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        double sum = 0.0;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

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
    if (argc < 7) {
        cerr << "Usage: " << argv[0] << " <size> <block_dim_x> <block_dim_y> <fileA> <fileB> <fileC>\n";
        return 1;
    }

    int N = stoi(argv[1]);
    int block_dim_x = stoi(argv[2]);
    int block_dim_y = stoi(argv[3]);
    string fileA = argv[4];
    string fileB = argv[5];
    string fileC = argv[6];

    vector<double> h_A, h_B, h_C(N * N);
    if (!readMatrix(fileA, h_A, N) || !readMatrix(fileB, h_B, N)) {
        cerr << "Error reading input files\n";
        return 1;
    }

    size_t matrix_size = N * N * sizeof(double);

    double *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    cudaMalloc(&d_A, matrix_size);
    cudaMalloc(&d_B, matrix_size);
    cudaMalloc(&d_C, matrix_size);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaMemcpy(d_A, h_A.data(), matrix_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), matrix_size, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(block_dim_x, block_dim_y);
    dim3 numBlocks((N + threadsPerBlock.x - 1) / threadsPerBlock.x, 
                   (N + threadsPerBlock.y - 1) / threadsPerBlock.y);
    cudaEventRecord(start);
    matrixMulKernel<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    cudaMemcpy(h_C.data(), d_C, matrix_size, cudaMemcpyDeviceToHost);
    writeMatrix(fileC, h_C, N);
    cout << "CUDA Execution Results" << "\n";
    cout << "Block configuration: " << block_dim_x << "x" << block_dim_y << "\n";
    cout << "Grid configuration: " << numBlocks.x << "x" << numBlocks.y << "\n";
    cout << "Kernel time: " << milliseconds << " ms" << "\n";

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}