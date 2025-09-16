#include <stdio.h>
#include <ctime>
#include <cstring>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <mpi.h>


double pi_calc(long int n) {
    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    std::srand(time(NULL) + rank);

    long int circle = 0;
    long int num_points = n / p;
    long int remainder = n % p; 
    if (remainder && rank == 0) {
        num_points += remainder;
    }
    for (long int i = 0; i < num_points; i++) {
        double x = static_cast<double>(rand()) / RAND_MAX;
        double y = static_cast<double>(rand()) / RAND_MAX;
        double distance = x * x + y * y;
        if (distance <= 1.0) {
            circle++;
        }
    }

    long int global_circle = 0;
    MPI_Reduce(&circle, &global_circle, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double pi = 4.0 * static_cast<double>(global_circle) / n;
        return pi;
    } else {
        return 0;
    }
}