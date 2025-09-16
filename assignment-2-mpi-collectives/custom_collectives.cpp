#include "custom_collectives.h"

#include <mpi.h>
#include <vector>
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>

void Custom_Scatter(int* sendbuf, int sendcount, MPI_Datatype sendtype,
                    int* recvbuf, int recvcount, MPI_Datatype recvtype,
                    int root, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (rank == root) {
        MPI_Request* requests = new MPI_Request[size - 1];

        std::copy(sendbuf + root * sendcount, sendbuf + (root + 1) * sendcount, recvbuf);

        int req_idx = 0;
        for (int i = 0; i < size; ++i) {
            if (i != root) {
                MPI_Isend(sendbuf + i * sendcount, sendcount, sendtype, i, 0, comm, &requests[req_idx++]);
            }
        }

        MPI_Waitall(size - 1, requests, MPI_STATUSES_IGNORE);
        delete[] requests;
    } else {
        MPI_Request request;
        MPI_Irecv(recvbuf, recvcount, recvtype, root, 0, comm, &request);
        MPI_Wait(&request, MPI_STATUS_IGNORE);
    }
}


// Custom implementation of Allgather
void Custom_Allgather(int* sendbuf, int sendcount, MPI_Datatype sendtype,
                      int* recvbuf, int recvcount, MPI_Datatype recvtype,
                      MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    std::copy(sendbuf, sendbuf + sendcount, recvbuf + rank * recvcount);

    for (int i = 0; i < size; ++i) {
        if (i != rank) {
            MPI_Sendrecv(sendbuf, sendcount, sendtype, i, 0,
                         recvbuf + i * recvcount, recvcount, recvtype,
                         i, 0, comm, MPI_STATUS_IGNORE);
        }
    }
}


void Custom_Allreduce(int* sendbuf, int* recvbuf, int count,
                      MPI_Datatype datatype, MPI_Op op, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    std::copy(sendbuf, sendbuf + count, recvbuf);
    std::vector<int> tempbuf(count);
    
    for (int i = 0; i < size; ++i) {
        if (i != rank) {
            MPI_Sendrecv(sendbuf, count, datatype, i, 0,
                         tempbuf.data(), count, datatype,
                         i, 0, comm, MPI_STATUS_IGNORE);
            for (int j = 0; j < count; ++j) {
                recvbuf[j] += tempbuf[j];
            }
        }
    }
    return;
}

void Custom_Alltoall_Hypercube(int* sendbuf, int sendcount, MPI_Datatype sendtype,
                               int* recvbuf, int recvcount, MPI_Datatype recvtype,
                               MPI_Comm comm) {
    Custom_Alltoall_Arbitrary(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm);
    return;
}

void Custom_Alltoall_Arbitrary(int* sendbuf, int sendcount, MPI_Datatype sendtype,
                               int* recvbuf, int recvcount, MPI_Datatype recvtype,
                               MPI_Comm comm) {
    int comm_rank, comm_size;
    MPI_Comm_rank(comm, &comm_rank);
    MPI_Comm_size(comm, &comm_size);

    MPI_Request send_request, recv_request;
    int step;

    for (step = 1; step < comm_size; step++) {
        int send_to = (comm_rank + step) % comm_size; 
        int recv_from = (comm_rank - step + comm_size) % comm_size; 

        MPI_Irecv(recvbuf + recv_from * recvcount, recvcount, recvtype, recv_from, 0, comm, &recv_request);
        MPI_Isend(sendbuf + send_to * sendcount, sendcount, sendtype, send_to, 0, comm, &send_request);

        MPI_Wait(&send_request, MPI_STATUS_IGNORE);
        MPI_Wait(&recv_request, MPI_STATUS_IGNORE);
    }
    for (int i = 0; i < sendcount; ++i) {
        recvbuf[comm_rank * recvcount + i] = sendbuf[comm_rank * sendcount + i];
    }

    return;
}
