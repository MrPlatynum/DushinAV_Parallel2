#!/usr/bin/env python3
"""
Замер при P процессах (запускается из benchmark.py):
  mpiexec -n P python scripts/benchmark_worker.py dot M REPEATS
  mpiexec -n P python scripts/benchmark_worker.py tmatvec M N REPEATS OUT.npy
  mpiexec -n P python scripts/benchmark_worker.py collect N REPEATS
"""

import json
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dot_product import parallel_dot  # noqa: E402
from mpi_common import (  # noqa: E402
    auxiliary_arrays_determination,
    broadcast_sizes,
    scatter_blocks,
)
from transposed_mat_vec import parallel_transposed_mat_vec  # noqa: E402

WARMUP = 3


def measure(comm, run, repeats):
    """run() -> (result, phases). Медиана по повторам от максимума по процессам."""
    totals, phases_all = [], []
    for it in range(WARMUP + repeats):
        comm.Barrier()
        t0 = MPI.Wtime()
        result, phases = run()
        local = np.array([MPI.Wtime() - t0, *phases.values()])
        worst = np.empty_like(local)
        comm.Reduce(local, worst, op=MPI.MAX, root=0)
        if it >= WARMUP:
            totals.append(worst[0])
            phases_all.append(worst[1:])
    if comm.Get_rank() != 0:
        return None, result
    med = np.median(np.array(phases_all), axis=0)
    stats = {"total": float(np.median(totals))}
    stats.update({k: float(v) for k, v in zip(phases, med)})
    return stats, result


def parallel_transposed_mat_vec_gather(comm, A=None, x=None):
    """Для сравнения с Reduce: все b_temp собираются на процессе 0 и суммируются там."""
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    t0 = MPI.Wtime()
    M, N = broadcast_sizes(comm, A)
    rcounts, displs = auxiliary_arrays_determination(M, numprocs)
    A_part = scatter_blocks(comm, A, rcounts, displs, (N,))
    x_part = scatter_blocks(comm, x, rcounts, displs)
    t1 = MPI.Wtime()

    b_temp = np.dot(A_part.T, x_part)
    t2 = MPI.Wtime()

    b = None
    if rank == 0:
        parts = np.empty((numprocs, N), dtype=np.float64)
        comm.Gather([b_temp, MPI.DOUBLE], [parts, MPI.DOUBLE], root=0)
        b = parts.sum(axis=0)
    else:
        comm.Gather([b_temp, MPI.DOUBLE], None, root=0)
    t3 = MPI.Wtime()

    return b, {"distribute": t1 - t0, "compute": t2 - t1, "collect": t3 - t2}


def local_block(comm, M):
    rcounts, displs = auxiliary_arrays_determination(M, comm.Get_size())
    rank = comm.Get_rank()
    return int(rcounts[rank]), int(displs[rank])


def run_dot(comm, M, repeats):
    rank = comm.Get_rank()
    a = np.arange(1, M + 1, dtype=np.float64) if rank == 0 else None
    row = {}
    for name, allreduce in (("reduce", False), ("allreduce", True)):
        stats, value = measure(
            comm,
            lambda allreduce=allreduce: parallel_dot(comm, a, M, allreduce),
            repeats,
        )
        if rank == 0:
            row[name] = {**stats, "value": value}

    # Вектор уже распределён, как в методе сопряжённых градиентов: локальный dot + Allreduce.
    count, start = local_block(comm, M)
    a_part = np.arange(start + 1, start + count + 1, dtype=np.float64)
    total = np.empty(1, dtype=np.float64)

    def distributed():
        t0 = MPI.Wtime()
        local_dot = np.array([np.dot(a_part, a_part)])
        t1 = MPI.Wtime()
        comm.Allreduce([local_dot, MPI.DOUBLE], [total, MPI.DOUBLE], op=MPI.SUM)
        return None, {"compute": t1 - t0, "reduce": MPI.Wtime() - t1}

    stats, _ = measure(comm, distributed, repeats)
    if rank == 0:
        row["distributed"] = stats
    return row


def run_tmatvec(comm, M, N, repeats, out):
    rank = comm.Get_rank()
    A = x = None
    if rank == 0:
        rng = np.random.default_rng(42)
        A = rng.random((M, N))
        x = rng.random(M)

    row = {}
    stats, b = measure(comm, lambda: parallel_transposed_mat_vec(comm, A, x), repeats)
    if rank == 0:
        np.save(out, b)
        row["reduce"] = stats
    stats, b_gather = measure(
        comm, lambda: parallel_transposed_mat_vec_gather(comm, A, x), repeats
    )
    if rank == 0:
        assert np.allclose(b, b_gather, rtol=1e-12, atol=0.0)
        row["gather"] = stats

    # Полосы A и x уже лежат на процессах: локальное A_part.T @ x_part + Reduce.
    count, _ = local_block(comm, M)
    rng = np.random.default_rng(rank)
    A_part = rng.random((count, N))
    x_part = rng.random(count)
    b_buf = np.empty(N, dtype=np.float64) if rank == 0 else None

    def distributed():
        t0 = MPI.Wtime()
        b_temp = np.dot(A_part.T, x_part)
        t1 = MPI.Wtime()
        recvbuf = [b_buf, MPI.DOUBLE] if rank == 0 else None
        comm.Reduce([b_temp, MPI.DOUBLE], recvbuf, op=MPI.SUM, root=0)
        return None, {"compute": t1 - t0, "collect": MPI.Wtime() - t1}

    stats, _ = measure(comm, distributed, repeats)
    if rank == 0:
        row["distributed"] = stats
    return row


def run_collect(comm, N, repeats):
    """Только сбор вектора длины N: Reduce(SUM) против Gather на процесс 0 и суммирования там."""
    rank = comm.Get_rank()
    b_temp = np.random.default_rng(rank).random(N)
    b = parts = None
    if rank == 0:
        b = np.empty(N, dtype=np.float64)
        parts = np.empty((comm.Get_size(), N), dtype=np.float64)

    def reduce():
        t0 = MPI.Wtime()
        recvbuf = [b, MPI.DOUBLE] if rank == 0 else None
        comm.Reduce([b_temp, MPI.DOUBLE], recvbuf, op=MPI.SUM, root=0)
        return None, {"collect": MPI.Wtime() - t0}

    def gather():
        t0 = MPI.Wtime()
        recvbuf = [parts, MPI.DOUBLE] if rank == 0 else None
        comm.Gather([b_temp, MPI.DOUBLE], recvbuf, root=0)
        if rank == 0:
            parts.sum(axis=0, out=b)
        return None, {"collect": MPI.Wtime() - t0}

    row = {}
    for name, func in (("reduce", reduce), ("gather", gather)):
        stats, _ = measure(comm, func, repeats)
        if rank == 0:
            row[name] = stats["total"]
    return row


def main():
    comm = MPI.COMM_WORLD
    mode = sys.argv[1]
    if mode == "dot":
        M, repeats = map(int, sys.argv[2:4])
        row = {"M": M, **run_dot(comm, M, repeats)}
    elif mode == "collect":
        N, repeats = map(int, sys.argv[2:4])
        row = {"N": N, **run_collect(comm, N, repeats)}
    else:
        M, N, repeats = map(int, sys.argv[2:5])
        row = {"M": M, "N": N, **run_tmatvec(comm, M, N, repeats, sys.argv[5])}
    if comm.Get_rank() == 0:
        print(json.dumps({"p": comm.Get_size(), **row}))


if __name__ == "__main__":
    main()
