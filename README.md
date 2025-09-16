# CSE 6220 - High Performance Computing

This repository contains programming assignments for CSE 6220 High Performance Computing course, focusing on parallel algorithms, MPI programming, and performance optimization.

## Repository Structure

```
├── assignment-1-monte-carlo-pi/     # Monte Carlo Pi estimation using MPI
├── assignment-2-mpi-collectives/    # Custom MPI collective operations
└── assignment-3-graph-algorithms/   # Parallel graph algorithms (BFS, SpGEMM, Triangle counting)
```

## Assignments Overview

### Assignment 1: Monte Carlo Pi Estimation
**Location:** `assignment-1-monte-carlo-pi/`

Parallel implementation of Monte Carlo method for estimating π using MPI.

**Files:**
- `monte_carlo_pi.h` - Monte Carlo Pi calculation implementation
- `assignment-description.pdf` - Original assignment requirements

**Key Concepts:**
- Monte Carlo simulation
- MPI parallel programming
- Random number generation in parallel environments
- Reduction operations

### Assignment 2: Custom MPI Collectives
**Location:** `assignment-2-mpi-collectives/`

Implementation of custom MPI collective communication operations.

**Files:**
- `custom_collectives.cpp` - Custom implementations of MPI collective operations
- `assignment-description.pdf` - Original assignment requirements

**Key Concepts:**
- MPI collective communications
- Scatter/Gather operations
- AllGather and AllReduce
- Point-to-point communication patterns

### Assignment 3: Parallel Graph Algorithms
**Location:** `assignment-3-graph-algorithms/`

Implementation of parallel algorithms for graph processing.

**Files:**
- `bfs.cpp` - Parallel Breadth-First Search
- `spgemm.cpp` - Sparse matrix multiplication (SpGEMM)
- `triangle_counts.cpp` - Triangle counting in graphs
- `assignment-report.pdf` - Implementation report and analysis

**Key Concepts:**
- Graph algorithms parallelization
- Sparse matrix operations
- Load balancing in irregular computations
- Performance analysis and optimization

## Prerequisites

- **MPI Library:** OpenMPI or MPICH
- **Compiler:** GCC with C++11 support or later
- **Build System:** Make (for compilation)

## Building and Running

### General MPI Compilation
```bash
mpicxx -o program source.cpp
```

### Running MPI Programs
```bash
mpirun -np <num_processes> ./program [arguments]
```

### Example Usage

**Assignment 1 - Monte Carlo Pi:**
```bash
mpicxx -o monte_carlo monte_carlo_pi.cpp
mpirun -np 4 ./monte_carlo 1000000
```

**Assignment 2 - Custom Collectives:**
```bash
mpicxx -o collectives custom_collectives.cpp
mpirun -np 4 ./collectives
```

**Assignment 3 - Graph Algorithms:**
```bash
mpicxx -o bfs bfs.cpp
mpirun -np 4 ./bfs input_graph.txt

mpicxx -o spgemm spgemm.cpp
mpirun -np 4 ./spgemm matrix1.mtx matrix2.mtx

mpicxx -o triangle triangle_counts.cpp
mpirun -np 4 ./triangle graph.txt
```

## Performance Considerations

- **Scalability:** All implementations are designed to scale with increasing number of MPI processes
- **Load Balancing:** Algorithms include strategies for distributing work evenly across processes
- **Communication Optimization:** Minimized communication overhead through efficient collective operations
- **Memory Efficiency:** Optimized memory usage for large-scale computations

## Course Information

**Course:** CSE 6220 - High Performance Computing
**Focus Areas:**
- Parallel algorithm design
- MPI programming
- Performance analysis and optimization
- Scalable computing systems

## Notes

- Each assignment includes the original PDF with detailed requirements and specifications
- Implementations focus on correctness, scalability, and performance
- Code follows modern C++ practices and MPI standards

## License

This repository contains academic coursework. Please respect academic integrity policies if you are currently enrolled in this or a similar course.