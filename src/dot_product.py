#!/usr/bin/env python3
"""
Часть 1. Параллельное скалярное произведение (a, a), a = (1, 2, ..., M).

Запуск: mpiexec -n 4 python src/dot_product.py [--M 1000000]
"""

import argparse
import time
from fractions import Fraction

import numpy as np
from mpi4py import MPI

try:
    from mpi_common import auxiliary_arrays_determination, scatter_blocks
except ImportError:
    from .mpi_common import auxiliary_arrays_determination, scatter_blocks

__all__ = ["parallel_dot", "exact_dot_arange", "main"]

VARIANTS = (("Reduce", False), ("Allreduce", True))


def parallel_dot(comm, a, M, allreduce=False):
    """
    a нужен только на процессе 0. Результат: (a·a, phases).

    Reduce: значение только на процессе 0 (на остальных None); Allreduce: на всех процессах.
    """
    rank = comm.Get_rank()

    t0 = MPI.Wtime()
    rcounts, displs = auxiliary_arrays_determination(M, comm.Get_size())
    a_part = scatter_blocks(comm, a, rcounts, displs)
    t1 = MPI.Wtime()

    local_dot = np.array([np.dot(a_part, a_part)])
    t2 = MPI.Wtime()

    total = np.empty(1, dtype=np.float64)
    if allreduce:
        comm.Allreduce([local_dot, MPI.DOUBLE], [total, MPI.DOUBLE], op=MPI.SUM)
    else:
        recvbuf = [total, MPI.DOUBLE] if rank == 0 else None
        comm.Reduce([local_dot, MPI.DOUBLE], recvbuf, op=MPI.SUM, root=0)
    t3 = MPI.Wtime()

    value = float(total[0]) if allreduce or rank == 0 else None
    return value, {"scatter": t1 - t0, "compute": t2 - t1, "reduce": t3 - t2}


def exact_dot_arange(M):
    return M * (M + 1) * (2 * M + 1) // 6


def relative_error(value, exact):
    return float(abs(Fraction(value) - exact) / exact)


def main():
    parser = argparse.ArgumentParser(
        description="Параллельное скалярное произведение (a, a)"
    )
    parser.add_argument("--M", type=int, default=1_000_000, help="длина вектора a")
    args = parser.parse_args()
    if args.M < 1:
        parser.error("M должно быть положительным")
    M = args.M

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    numprocs = comm.Get_size()
    a = np.arange(1, M + 1, dtype=np.float64) if rank == 0 else None

    runs = {}
    for name, allreduce in VARIANTS:
        comm.Barrier()
        t0 = MPI.Wtime()
        value, phases = parallel_dot(comm, a, M, allreduce)
        elapsed = comm.reduce(MPI.Wtime() - t0, op=MPI.MAX, root=0)
        phases = {k: comm.reduce(v, op=MPI.MAX, root=0) for k, v in phases.items()}
        runs[name] = (value, elapsed, phases, comm.gather(value, root=0))

    if rank != 0:
        return

    t0 = time.perf_counter()
    seq = float(np.dot(a, a))
    t_seq = time.perf_counter() - t0
    exact = exact_dot_arange(M)

    print(f"M = {M}, processes = {numprocs}")
    print(f"Exact M(M+1)(2M+1)/6 = {exact}")
    print(
        f"Sequential numpy.dot: {seq:.16e}, time = {t_seq:.6f} s, "
        f"rel. error = {relative_error(seq, exact):.2e}"
    )
    ok = True
    for name, (value, elapsed, phases, values) in runs.items():
        details = ", ".join(f"{k} = {v:.6f} s" for k, v in phases.items())
        print(
            f"{name}: {value:.16e}, time = {elapsed:.6f} s ({details}), "
            f"rel. error = {relative_error(value, exact):.2e}"
        )
        ok &= bool(np.isclose(value, seq, rtol=1e-12, atol=0.0))
        if name == "Allreduce":
            same = all(v == value for v in values)
            print(
                f"  result is the same on all {numprocs} processes: {'yes' if same else 'NO'}"
            )
            ok &= same
    print(f"Check with numpy.dot: {'OK' if ok else 'MISMATCH'}")


if __name__ == "__main__":
    main()
