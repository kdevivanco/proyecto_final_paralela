#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define min(A,B) ((A) < (B) ? (A) : (B))
#define max(A,B) ((A) > (B) ? (A) : (B))

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int N = 80;
    int itmax = 1000;

    if (argc > 1) N = atoi(argv[1]);
    if (argc > 2) itmax = atoi(argv[2]);

    double eps = 1e-8;
    double dx = 1.0 / N;
    double dy = 1.0 / N;
    double dx2 = dx * dx;
    double dy2 = dy * dy;
    double dx2i = 1.0 / dx2;
    double dy2i = 1.0 / dy2;
    double dt = min(dx2, dy2) / 4.0;

    int base_rows = N / size;
    int remainder = N % size;
    int local_rows = base_rows + (rank < remainder ? 1 : 0);

    int dest_up   = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int dest_down = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    int width = N + 1;
    int height = local_rows + 2;

    std::vector<double> phi_vec(width * height, 0.0);
    std::vector<double> phin_vec(width * height, 0.0);

    #define PHI(r, c)  phi_vec[(r)*width + (c)]
    #define PHIN(r, c) phin_vec[(r)*width + (c)]

    for (int i = 1; i <= local_rows; i++) {
        PHI(i, N) = 1.0; 
    }

    if (rank == 0) {
        for (int k = 0; k <= N; k++) {
            PHI(0, k) = k * dx;
            PHI(1, k) = k * dx;
        }
    }

    if (rank == size - 1) {
        for (int k = 0; k <= N; k++) {
            PHI(local_rows+1, k) = k * dx;
            PHI(local_rows, k)   = k * dx;
        }
    }

    MPI_Request reqs[4];

    // --- Variables de Tiempo ---
    double t_comp = 0.0;
    double t_comm = 0.0;
    double t0;

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    for (int it = 1; it <= itmax; it++)
    {
        double dphimax_local = 0.0;

        // 1. Inicio Comunicacion (Overhead de startup)
        t0 = MPI_Wtime();
        MPI_Irecv(&PHI(0, 0), width, MPI_DOUBLE, dest_up, 1, MPI_COMM_WORLD, &reqs[0]);
        MPI_Irecv(&PHI(local_rows+1, 0), width, MPI_DOUBLE, dest_down, 0, MPI_COMM_WORLD, &reqs[1]);
        MPI_Isend(&PHI(1, 0), width, MPI_DOUBLE, dest_up, 0, MPI_COMM_WORLD, &reqs[2]);
        MPI_Isend(&PHI(local_rows, 0), width, MPI_DOUBLE, dest_down, 1, MPI_COMM_WORLD, &reqs[3]);
        t_comm += (MPI_Wtime() - t0);

        // 2. Calculo Interior (COMPUTO)
        t0 = MPI_Wtime();
        if (local_rows > 2) {
            for (int i = 2; i < local_rows; i++) {
                for (int k = 1; k < N; k++) {
                    double dphi = (PHI(i+1, k) + PHI(i-1, k) - 2.0 * PHI(i, k)) * dy2i +
                                  (PHI(i, k+1) + PHI(i, k-1) - 2.0 * PHI(i, k)) * dx2i;
                    dphi *= dt;
                    PHIN(i, k) = PHI(i, k) + dphi;
                    dphimax_local = max(dphimax_local, fabs(dphi));
                }
            }
        }
        t_comp += (MPI_Wtime() - t0);

        // 3. Waitall (COMUNICACION PURA - LATENCIA)
        t0 = MPI_Wtime();
        MPI_Waitall(4, reqs, MPI_STATUS_IGNORE);
        t_comm += (MPI_Wtime() - t0);

        // 4. Calculo Bordes (COMPUTO)
        t0 = MPI_Wtime();
        // Fila superior
        if (local_rows >= 1) {
            int i = 1;
            for (int k = 1; k < N; k++) {
                double dphi = (PHI(i+1, k) + PHI(i-1, k) - 2.0 * PHI(i, k)) * dy2i +
                              (PHI(i, k+1) + PHI(i, k-1) - 2.0 * PHI(i, k)) * dx2i;
                dphi *= dt;
                PHIN(i, k) = PHI(i, k) + dphi;
                dphimax_local = max(dphimax_local, fabs(dphi));
            }
        }
        // Fila inferior
        if (local_rows > 1) {
            int i = local_rows;
            for (int k = 1; k < N; k++) {
                double dphi = (PHI(i+1, k) + PHI(i-1, k) - 2.0 * PHI(i, k)) * dy2i +
                              (PHI(i, k+1) + PHI(i, k-1) - 2.0 * PHI(i, k)) * dx2i;
                dphi *= dt;
                PHIN(i, k) = PHI(i, k) + dphi;
                dphimax_local = max(dphimax_local, fabs(dphi));
            }
        }
        
        // Update matriz
        for (int i = 1; i <= local_rows; i++)
            for (int k = 1; k < N; k++)
                PHI(i, k) = PHIN(i, k);

        t_comp += (MPI_Wtime() - t0);

        // Convergencia
        if (it % 100 == 0) {
            double dphimax_global;
            double t_red = MPI_Wtime();
            MPI_Allreduce(&dphimax_local, &dphimax_global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            t_comm += (MPI_Wtime() - t_red);
            if (dphimax_global < eps) break;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();
    double total_time = t_end - t_start;

    if (rank == 0) {
        // Formato CSV: Size, N, Iters, Total, T_Comp, T_Comm
        printf("%d,%d,%d,%f,%f,%f\n", size, N, itmax, total_time, t_comp, t_comm);
    }

    MPI_Finalize();
    return 0;
}