#include "functions.h"
#include <mpi.h>
#include <vector>
#include <utility>
#include <unordered_set>

// Hash function for pairs
struct pair_hash {
    inline std::size_t operator()(const std::pair<int, int> & v) const {
        return v.first * 31 + v.second;
    }
};

int triangle_counts(int nodes, std::vector<std::pair<std::pair<int, int>, int>> &graph_coo) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Step 1: Compute A^2 using spgemm
    std::vector<std::pair<std::pair<int, int>, int>> cooA2;
    spgemm(nodes, nodes, nodes, graph_coo, graph_coo, cooA2);

    // Build a set for quick lookup of edges in the original graph (only store u <= v)
    std::unordered_set<std::pair<int, int>, pair_hash> edge_set;
    for (const auto &edge : graph_coo) {
        int u = edge.first.first;
        int v = edge.first.second;
        if (u <= v) {
            edge_set.insert({u, v});
        } else {
            edge_set.insert({v, u});
        }
    }

    // Step 2: Count triangles
    int localTriangleCount = 0;
    for (const auto &entry : cooA2) {
        int u = entry.first.first;
        int v = entry.first.second;
        int count = entry.second;

        // Only consider entries where u <= v to avoid double-counting
        if (u <= v && edge_set.find({u, v}) != edge_set.end()) {
            // Accumulate the number of triangles involving edge (u,v)
            localTriangleCount += count;
        }
    }

    // Each triangle is counted three times (once for each edge), so we divide the count by 3
    localTriangleCount /= 3;

    int globalTriangleCount = 0;
    MPI_Reduce(&localTriangleCount, &globalTriangleCount, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    return globalTriangleCount;
}
