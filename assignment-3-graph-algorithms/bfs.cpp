#include "functions.h"
#include <mpi.h>
#include <vector>
#include <utility>
#include <limits>
#include <algorithm>
#include <iostream>

void bfs(int nodes, int source,
    std::vector<std::pair<std::pair<int, int>, int>> &graph,
    std::vector<int> &result)
{
    // Reverse the edges in the graph to get the transpose
    std::vector<std::pair<std::pair<int, int>, int>> graph_transpose;
    for (const auto &edge : graph)
    {
        int u = edge.first.first;
        int v = edge.first.second;
        graph_transpose.push_back({{v, u}, edge.second});
    }

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Compute the number of nodes assigned to each process
    int n_rows = nodes / size;
    if (nodes % size > rank)
    {
        n_rows++;
    }

    // Compute the starting index for each process
    int local_start_index;
    std::vector<int> displs(size);
    std::vector<int> send_rows(size);
    for (int i = 0; i < size; i++)
    {
        send_rows[i] = nodes / size;
        if (nodes % size > i)
        {
            send_rows[i]++;
        }
    }
    displs[0] = 0;
    for (int i = 1; i < size; i++)
    {
        displs[i] = displs[i - 1] + send_rows[i - 1];
    }
    local_start_index = displs[rank];

    // Initialize result vector
    result.resize(n_rows, -1);

    // Initialize frontier B
    std::vector<std::pair<std::pair<int, int>, int>> frontier_B;

    if (source >= local_start_index && source < local_start_index + n_rows)
    {
        // Source node is in this process
        result[source - local_start_index] = 0;
        frontier_B.push_back({{source, 0}, 1});
    }

    int current_level = 0;

    // While frontier is not empty
    while (true)
    {
        // Check if frontier_B is empty
        int local_frontier_size = frontier_B.size();
        int global_frontier_size;
        MPI_Allreduce(&local_frontier_size, &global_frontier_size, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

        if (global_frontier_size == 0)
        {
            break; // No more nodes to process
        }

        // Prepare to collect frontier_B from all processes
        // Pack frontier_B into vector of ints for communication
        std::vector<int> packedLocalB;
        packedLocalB.reserve(frontier_B.size() * 3);
        for (const auto &entry : frontier_B)
        {
            packedLocalB.push_back(entry.first.first);
            packedLocalB.push_back(entry.first.second);
            packedLocalB.push_back(entry.second);
        }

        // Gather sizes of packedLocalB from all processes
        int localDataSize = packedLocalB.size();
        std::vector<int> allSizes(size);
        MPI_Allgather(&localDataSize, 1, MPI_INT, allSizes.data(), 1, MPI_INT, MPI_COMM_WORLD);

        // Compute offsets for MPI_Allgatherv
        std::vector<int> offsets(size, 0);
        for (int i = 1; i < size; i++)
        {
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
        for (size_t i = 0; i < globalPackedB.size(); i += 3)
        {
            cooBAll.push_back({{globalPackedB[i], globalPackedB[i + 1]}, globalPackedB[i + 2]});
        }

        // Now, perform spgemm: cooC = graph_transpose * cooBAll
        std::vector<std::pair<std::pair<int, int>, int>> cooC;
        spgemm(nodes, nodes, 1, graph_transpose, cooBAll, cooC);

        // Update result vector and build new frontier_B
        frontier_B.clear(); // Prepare for new frontier
        for (const auto &entry : cooC)
        {
            int node = entry.first.first; // Row index

            // Check if node is in local range
            if (node >= local_start_index && node < local_start_index + n_rows)
            {
                int local_node_index = node - local_start_index;
                if (result[local_node_index] == -1)
                {
                    // Node is discovered for the first time
                    result[local_node_index] = current_level + 1;

                    // Add to new frontier_B
                    frontier_B.push_back({{node, 0}, 1});
                }
            }
        }

        // Proceed to next level
        current_level++;
    }
}

