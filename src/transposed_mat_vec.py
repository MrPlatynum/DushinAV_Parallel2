#!/usr/bin/env python3
"""
Часть 2. Параллельное умножение транспонированной матрицы на вектор: b = A.T @ x.

Запуск: mpiexec -n 4 python src/transposed_mat_vec.py [--data-dir data]
"""

import argparse
import time

import numpy as np
from mpi4py import MPI

try:
    from mpi_common import (
        auxiliary_arrays_determination,
        broadcast_sizes,
        load_on_root,
        scatter_blocks,
        write_vector,
    )
except ImportError:
    from .mpi_common import (
        auxiliary_arrays_determination,
        broadcast_sizes,
        load_on_root,
        scatter_blocks,
        write_vector,
    )

__all__ = ["parallel_transposed_mat_vec", "main"]


def parallel_transposed_mat_vec(comm, A=None, x=None):
    """A (M x N) и x (длины M) нужны только на процессе 0; b возвращается только на нём."""
    rank = comm.Get_rank()

    t0 = MPI.Wtime()
    M, N = broadcast_sizes(comm, A)
    rcounts, displs = auxiliary_arrays_determination(M, comm.Get_size())
    # x делится теми же rcounts/displs, что и строки A: строке j нужен ровно x[j].
    A_part = scatter_blocks(comm, A, rcounts, displs, (N,))
    x_part = scatter_blocks(comm, x, rcounts, displs)
    t1 = MPI.Wtime()

    # Вклад своих строк во все N компонент b; при 0 строк — нулевой вектор.
    b_temp = np.dot(A_part.T, x_part)
    t2 = MPI.Wtime()

    b = np.empty(N, dtype=np.float64) if rank == 0 else None
    recvbuf = [b, N, MPI.DOUBLE] if rank == 0 else None
    comm.Reduce([b_temp, N, MPI.DOUBLE], recvbuf, op=MPI.SUM, root=0)
    t3 = MPI.Wtime()

    return b, {"distribute": t1 - t0, "compute": t2 - t1, "collect": t3 - t2}


def main():
    parser = argparse.ArgumentParser(description="Параллельное вычисление b = A.T @ x")
    parser.add_argument(
        "--data-dir", default="data", help="каталог с in.dat, AData.dat, xData.dat"
    )
    parser.add_argument("--output", default="Results_parallel.dat")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    A, x = load_on_root(comm, args.data_dir)

    comm.Barrier()
    t0 = MPI.Wtime()
    b, phases = parallel_transposed_mat_vec(comm, A, x)
    elapsed = comm.reduce(MPI.Wtime() - t0, op=MPI.MAX, root=0)
    phases = {name: comm.reduce(t, op=MPI.MAX, root=0) for name, t in phases.items()}

    if rank != 0:
        return

    t0 = time.perf_counter()
    b_seq = np.dot(A.T, x)
    t_seq = time.perf_counter() - t0

    write_vector(args.output, b)
    ok = np.allclose(b, b_seq, rtol=1e-12, atol=1e-12)
    max_diff = float(np.max(np.abs(b - b_seq)))
    M, N = A.shape
    print(f"M = {M}, N = {N}, processes = {numprocs}")
    print(f"Sequential numpy.dot(A.T, x): {t_seq:.6f} seconds")
    print(
        "Phases (max over ranks): "
        + ", ".join(f"{k} = {v:.6f} s" for k, v in phases.items())
    )
    print(f"Execution time: {elapsed:.6f} seconds")
    print(f"Max |b - b_seq| = {max_diff:.3e}")
    print(f"Check with numpy.dot: {'OK' if ok else 'MISMATCH'}")
    print(f"Result written to {args.output}")


if __name__ == "__main__":
    main()
