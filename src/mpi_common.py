"""Общие части обеих программ: разбиение данных, рассылка блоков, чтение файлов."""

from pathlib import Path

import numpy as np
from mpi4py import MPI

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def auxiliary_arrays_determination(M, numprocs):
    if M < 0 or numprocs < 1:
        raise ValueError("нужно M >= 0 и numprocs >= 1")
    ave, res = divmod(M, numprocs)
    rcounts = np.empty(numprocs, dtype=np.int32)
    displs = np.empty(numprocs, dtype=np.int32)
    displs[0] = 0
    for k in range(numprocs):
        rcounts[k] = ave + 1 if k < res else ave
        if k > 0:
            displs[k] = displs[k - 1] + rcounts[k - 1]
    return rcounts, displs


def scatter_blocks(comm, data, rcounts, displs, row_shape=()):
    """
    Раздаёт блоки подряд идущих строк data (нужна только на процессе 0).

    row_shape=() — data вектор, row_shape=(N,) — матрица M x N. Процесс 0 получает
    срез data без копирования.
    """
    rank = comm.Get_rank()
    row_size = int(np.prod(row_shape))
    # Scatterv считает в элементах MPI.DOUBLE, а не в строках.
    if rank == 0:
        comm.Scatterv(
            [data, rcounts * row_size, displs * row_size, MPI.DOUBLE],
            MPI.IN_PLACE,
            root=0,
        )
        return data[: rcounts[0]]
    part = np.empty((rcounts[rank], *row_shape), dtype=np.float64)
    comm.Scatterv(None, [part, MPI.DOUBLE], root=0)
    return part


def broadcast_sizes(comm, A):
    sizes = np.zeros(2, dtype=np.int64)
    if comm.Get_rank() == 0:
        sizes[:] = A.shape
    comm.Bcast([sizes, MPI.INT64_T], root=0)
    return int(sizes[0]), int(sizes[1])


def resolve_path(filename):
    path = Path(filename)
    if path.is_absolute() or path.exists():
        return path
    return PROJECT_ROOT / path


def read_numbers(filename):
    text = resolve_path(filename).read_text(encoding="utf-8")
    return np.array(text.split(), dtype=np.float64)


def read_params(filename="data/in.dat"):
    """Возвращает (N, M) в порядке записи в файле."""
    values = resolve_path(filename).read_text(encoding="utf-8").split()
    if len(values) < 2:
        raise ValueError(f"{filename}: ожидаются два числа N и M")
    N, M = int(values[0]), int(values[1])
    if N <= 0 or M <= 0:
        raise ValueError(f"{filename}: размеры матрицы должны быть положительными")
    return N, M


def read_input(data_dir="data"):
    """A размера M x N и x длины M (для b = A.T @ x)."""
    data_dir = Path(data_dir)
    N, M = read_params(data_dir / "in.dat")
    A = read_numbers(data_dir / "AData.dat")
    if A.size != M * N:
        raise ValueError(
            f"AData.dat: прочитано {A.size} чисел, ожидалось M*N = {M * N}"
        )
    x = read_numbers(data_dir / "xData.dat")
    if x.size != M:
        raise ValueError(f"xData.dat: длина вектора {x.size}, ожидалось M = {M}")
    return A.reshape(M, N), x


def load_on_root(comm, data_dir):
    A = x = None
    error = None
    if comm.Get_rank() == 0:
        try:
            A, x = read_input(data_dir)
        except (OSError, ValueError) as exc:
            error = str(exc)
    # Без этой рассылки остальные процессы зависли бы в ожидании Bcast от упавшего процесса 0.
    error = comm.bcast(error, root=0)
    if error is not None:
        if comm.Get_rank() == 0:
            print(f"Input error: {error}", flush=True)
        raise SystemExit(1)
    return A, x


def write_vector(filename, b):
    np.savetxt(filename, b, fmt="%.15e")
