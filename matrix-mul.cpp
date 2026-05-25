#include <iostream>
#include <vector>
#include <fstream>
#include <chrono>
#include <string>

using namespace std;

bool readMatrix(const string& filename, vector<vector<double>>& matrix, int size) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Error opening file for reading: " << filename << "\n";
        return false;
    }

    matrix.resize(size, vector<double>(size));
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            if (!(file >> matrix[i][j])) {
                cerr << "Error: Not enough data in file " << filename << "\n";
                return false;
            }
        }
    }
    return true;
}

bool writeMatrix(const string& filename, const vector<vector<double>>& matrix) {
    ofstream file(filename);
    if (!file.is_open()) {
        cerr << "Error opening file for writing: " << filename << "\n";
        return false;
    }

    for (const auto& row : matrix) {
        for (size_t j = 0; j < row.size(); ++j) {
            file << row[j] << (j == row.size() - 1 ? "" : " ");
        }
        file << "\n";
    }
    return true;
}

int main(int argc, char* argv[]) {
    int size = 0;
    string fileA, fileB, fileC;

    if (argc >= 5) {
        size = stoi(argv[1]);
        fileA = argv[2];
        fileB = argv[3];
        fileC = argv[4];
    }
    else {
        cout << "Enter matrix size (N): ";
        cin >> size;
        cout << "Enter matrix A path: ";
        cin >> fileA;
        cout << "Enter matrix B path: ";
        cin >> fileB;
        cout << "Enter output matrix C path: ";
        cin >> fileC;
    }

    if (size <= 0) {
        cerr << "Matrix size must be greater than 0.\n";
        return 1;
    }

    vector<vector<double>> A, B;
    if (!readMatrix(fileA, A, size) || !readMatrix(fileB, B, size)) {
        return 1;
    }

    vector<vector<double>> C(size, vector<double>(size, 0.0));

    auto start = chrono::high_resolution_clock::now();

    for (int i = 0; i < size; ++i) {
        for (int k = 0; k < size; ++k) {
            double r = A[i][k];
            for (int j = 0; j < size; ++j) {
                C[i][j] += r * B[k][j];
            }
        }
    }

    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> duration = end - start;

    size_t data_volume_bytes = 3 * size * size * sizeof(double);

    if (!writeMatrix(fileC, C)) {
        return 1;
    }

    cout << "Execution Results\n";
    cout << "Execution time: " << duration.count() << " ms\n";
    cout << "Task volume: " << data_volume_bytes << " bytes "<< "(" << (double)data_volume_bytes / (1024 * 1024) << " MB)\n";

    return 0;
}