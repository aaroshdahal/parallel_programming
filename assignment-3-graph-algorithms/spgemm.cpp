#include "functions.h"
#include <mpi.h>

#include <vector>
#include <unordered_map>
#include <utility>
#include <iostream>
#include <algorithm>

struct CompressedSparseRow {
    std::vector<int> rowIndex, colIndex;
    std::vector<double> values;
    int rowCount, colCount;
};

CompressedSparseRow convertToCSR(const std::vector<std::pair<std::pair<int, int>, int>> &cooData, int rowNum, int colNum, int rowOffset = 0) {
    CompressedSparseRow csrMatrix;
    csrMatrix.rowCount = rowNum;
    csrMatrix.colCount = colNum;

    // Convert cooData to internal representation with double values
    struct COOEntry {
        int row;
        int col;
        double value;
    };
    std::vector<COOEntry> entries;
    entries.reserve(cooData.size());
    for (const auto &entry : cooData) {
        entries.push_back({entry.first.first - rowOffset, entry.first.second, static_cast<double>(entry.second)});
    }

    // Sort entries by row and column to handle duplicates
    std::sort(entries.begin(), entries.end(), [](const COOEntry &a, const COOEntry &b) {
        if (a.row != b.row)
            return a.row < b.row;
        else
            return a.col < b.col;
    });

    // Combine duplicates by summing their values
    std::vector<COOEntry> uniqueEntries;
    if (!entries.empty()) {
        uniqueEntries.push_back(entries[0]);
        for (size_t i = 1; i < entries.size(); ++i) {
            if (entries[i].row == uniqueEntries.back().row && entries[i].col == uniqueEntries.back().col) {
                uniqueEntries.back().value += entries[i].value;
            } else {
                uniqueEntries.push_back(entries[i]);
            }
        }
    }

    int nnz = uniqueEntries.size();
    csrMatrix.rowIndex.assign(rowNum + 1, 0);
    csrMatrix.colIndex.resize(nnz);
    csrMatrix.values.resize(nnz);

    // Count the number of entries per row
    for (const auto &entry : uniqueEntries) {
        csrMatrix.rowIndex[entry.row + 1]++;
    }

    // Compute cumulative sum to get rowIndex
    for (int i = 1; i <= rowNum; i++) {
        csrMatrix.rowIndex[i] += csrMatrix.rowIndex[i - 1];
    }

    // Fill colIndex and values
    std::vector<int> offsets = csrMatrix.rowIndex;
    for (const auto &entry : uniqueEntries) {
        int currentRow = entry.row;
        int pos = offsets[currentRow]++;
        csrMatrix.colIndex[pos] = entry.col;
        csrMatrix.values[pos] = entry.value;
    }

    return csrMatrix;
}

void spgemm(int rowsA, int colsA, int colsB,
            std::vector<std::pair<std::pair<int, int>, int>> &cooA,
            std::vector<std::pair<std::pair<int, int>, int>> &cooB,
            std::vector<std::pair<std::pair<int, int>, int>> &cooC) {

    int processRank, numProcesses;
    MPI_Comm_rank(MPI_COMM_WORLD, &processRank);
    MPI_Comm_size(MPI_COMM_WORLD, &numProcesses);

    // Compute local row range based on 1D row-wise partitioning
    int totalRows = rowsA;
    int extraRows = totalRows % numProcesses;
    int rowsPerProcess = totalRows / numProcesses;

    int localRowStart, localRowEnd;
    if (processRank < extraRows) {
        localRowStart = processRank * (rowsPerProcess + 1);
        localRowEnd = localRowStart + rowsPerProcess + 1;
    } else {
        localRowStart = extraRows * (rowsPerProcess + 1) + (processRank - extraRows) * rowsPerProcess;
        localRowEnd = localRowStart + rowsPerProcess;
    }

    int localRowCount = localRowEnd - localRowStart;

    // Prepare data for MPI communication
    // Pack local cooB into a vector of ints for communication
    std::vector<int> packedLocalB;
    packedLocalB.reserve(cooB.size() * 3);
    for (const auto &entry : cooB) {
        packedLocalB.push_back(entry.first.first);
        packedLocalB.push_back(entry.first.second);
        packedLocalB.push_back(entry.second);
    }

    // Gather sizes of packedLocalB from all processes
    int localDataSize = packedLocalB.size();
    std::vector<int> allSizes(numProcesses);
    MPI_Allgather(&localDataSize, 1, MPI_INT, allSizes.data(), 1, MPI_INT, MPI_COMM_WORLD);

    // Compute offsets for MPI_Allgatherv
    std::vector<int> offsets(numProcesses, 0);
    for (int i = 1; i < numProcesses; i++) {
        offsets[i] = offsets[i - 1] + allSizes[i - 1];
    }

    int totalSize = offsets.back() + allSizes.back();
    std::vector<int> globalPackedB(totalSize);

    // Gather packedLocalB from all processes
    MPI_Allgatherv(packedLocalB.data(), localDataSize, MPI_INT,
                   globalPackedB.data(), allSizes.data(), offsets.data(), MPI_INT, MPI_COMM_WORLD);

    // Unpack globalPackedB into cooBAll
    std::vector<std::pair<std::pair<int, int>, int>> cooBAll;
    cooBAll.reserve(globalPackedB.size() / 3);
    for (size_t i = 0; i < globalPackedB.size(); i += 3) {
        cooBAll.push_back({{globalPackedB[i], globalPackedB[i + 1]}, globalPackedB[i + 2]});
    }

    // Convert cooA and cooBAll to CSR format
    CompressedSparseRow csrA = convertToCSR(cooA, localRowCount, colsA, localRowStart);
    CompressedSparseRow csrB = convertToCSR(cooBAll, colsA, colsB);

    // Initialize multiplication variables
    std::vector<double> rowValues(colsB, 0.0);
    std::vector<int> rowIndices;
    std::vector<int> visited(colsB, -1);

    // Perform multiplication
    for (int i = 0; i < csrA.rowCount; i++) {
        rowIndices.clear();

        for (int j = csrA.rowIndex[i]; j < csrA.rowIndex[i + 1]; j++) {
            int k = csrA.colIndex[j];
            double aValue = csrA.values[j];

            for (int l = csrB.rowIndex[k]; l < csrB.rowIndex[k + 1]; l++) {
                int colIdx = csrB.colIndex[l];
                double product = aValue * csrB.values[l];

                if (visited[colIdx] != i) {
                    visited[colIdx] = i;
                    rowIndices.push_back(colIdx);
                    rowValues[colIdx] = product;
                } else {
                    rowValues[colIdx] += product;
                }
            }
        }

        for (int idx : rowIndices) {
            if (rowValues[idx] != 0) {
                cooC.push_back({{i + localRowStart, idx}, static_cast<int>(rowValues[idx])});
                rowValues[idx] = 0.0;
            }
        }
    }
}


