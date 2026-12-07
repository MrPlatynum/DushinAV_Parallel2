#!/usr/bin/env python3
"""Эксперимент по производительности и точности; результаты сохраняются в report/."""

import os

# Иначе numpy.dot в последовательной версии сам использовал бы несколько ядер.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
PROCS = [1, 2, 4, 8]
# (M, повторов)
DOT_SIZES = [(100_000, 300), (1_000_000, 100), (10_000_000, 20)]
# (M, N, повторов)
TMATVEC_SIZES = [
    (1000, 1000, 100),
    (4000, 4000, 20),
    (16000, 1000, 20),
    (1000, 16000, 20),
]
# (N, повторов): только сбор вектора длины N
COLLECT_SIZES = [(1000, 300), (16000, 100), (250_000, 30), (2_000_000, 10)]

DOT_VERSIONS = (
    ("reduce", "Scatterv + Reduce", "o"),
    ("allreduce", "Scatterv + Allreduce", "s"),
    ("distributed", "без рассылки: dot + Allreduce", "^"),
)
DOT_PHASES = (
    ("scatter", "рассылка a"),
    ("compute", "локальный dot"),
    ("reduce", "Reduce / Allreduce"),
)
TMATVEC_VERSIONS = (
    ("reduce", "Scatterv + Reduce", "o"),
    ("gather", "Scatterv + Gather + сумма на 0", "s"),
    ("distributed", "без рассылки: A_part.T @ x_part + Reduce", "^"),
)
TMATVEC_PHASES = (
    ("distribute", "рассылка A и x"),
    ("compute", "A_part.T @ x_part"),
    ("collect", "сбор b"),
)


def median_time(func, repeats):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        func()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def split(a):
    c = 134217729.0 * a  # 2**27 + 1
    hi = c - (c - a)
    return hi, a - hi


def two_product(a, b):
    """p + e == a * b точно (Dekker); переполнения и денормализованных чисел нет."""
    p = a * b
    a_hi, a_lo = split(a)
    b_hi, b_lo = split(b)
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


def exact_transposed_mat_vec(A, x, chunk=256):
    """Правильно округлённое A.T @ x: точные произведения + math.fsum по каждому столбцу."""
    N = A.shape[1]
    ref = np.empty(N)
    for start in range(0, N, chunk):
        cols = slice(start, start + chunk)
        p, e = two_product(A[:, cols], x[:, None])
        terms = np.concatenate([p, e]).T
        ref[cols] = [math.fsum(row.tolist()) for row in terms]
    return ref


def rel_error(value, exact):
    return float(abs(Fraction(value) - exact) / exact)


def max_rel_error(b, ref):
    return float(np.max(np.abs(b - ref) / np.abs(ref)))


def run_worker(args, p):
    mpiexec = os.environ.get("MPIEXEC") or shutil.which("mpiexec")
    if mpiexec is None:
        sys.exit(
            "mpiexec не найден: добавьте MPI в PATH или задайте переменную MPIEXEC"
        )
    worker = str(ROOT / "scripts" / "benchmark_worker.py")
    cmd = [mpiexec, "-n", str(p), sys.executable, worker, *map(str, args)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def bench_dot():
    rows, seq = [], {}
    for M, repeats in DOT_SIZES:
        a = np.arange(1, M + 1, dtype=np.float64)
        exact = M * (M + 1) * (2 * M + 1) // 6
        value = float(np.dot(a, a))
        seq[M] = s = {
            "numpy": median_time(lambda: np.dot(a, a), 200),
            "value": value,
            "rel_error": rel_error(value, exact),
            "rounding_floor": rel_error(float(exact), exact),
        }
        print(
            f"dot M={M}: numpy = {s['numpy']:.6f} s, rel. error = {s['rel_error']:.2e}"
        )
        for p in PROCS:
            r = run_worker(["dot", M, repeats], p)
            for key in ("reduce", "allreduce"):
                r[key]["rel_error"] = rel_error(r[key]["value"], exact)
            rows.append(r)
            print(
                f"  p={p}: reduce = {r['reduce']['total']:.6f} s, "
                f"allreduce = {r['allreduce']['total']:.6f} s, "
                f"distributed = {r['distributed']['total']:.6f} s, "
                f"rel. error = {r['reduce']['rel_error']:.2e}"
            )
    return rows, seq


def bench_tmatvec(tmp):
    rows, seq = [], {}
    for M, N, repeats in TMATVEC_SIZES:
        rng = np.random.default_rng(42)
        A = rng.random((M, N))
        x = rng.random(M)
        ref = exact_transposed_mat_vec(A, x)
        seq[(M, N)] = s = {
            "numpy": median_time(lambda: np.dot(A.T, x), 50),
            "max_rel_error": max_rel_error(np.dot(A.T, x), ref),
        }
        print(
            f"tmatvec {M}x{N}: numpy = {s['numpy']:.6f} s, max rel. error = {s['max_rel_error']:.2e}"
        )
        for p in PROCS:
            out = Path(tmp) / f"b_{M}x{N}_{p}.npy"
            r = run_worker(["tmatvec", M, N, repeats, out], p)
            r["reduce"]["max_rel_error"] = max_rel_error(np.load(out), ref)
            rows.append(r)
            print(
                f"  p={p}: reduce = {r['reduce']['total']:.6f} s, "
                f"gather = {r['gather']['total']:.6f} s, "
                f"distributed = {r['distributed']['total']:.6f} s, "
                f"max rel. error = {r['reduce']['max_rel_error']:.2e}"
            )
    return rows, seq


def bench_collect():
    rows = []
    for N, repeats in COLLECT_SIZES:
        for p in PROCS:
            r = run_worker(["collect", N, repeats], p)
            rows.append(r)
            print(
                f"collect N={N} p={p}: reduce = {r['reduce']:.6f} s, gather = {r['gather']:.6f} s"
            )
    return rows


def plot(rows, seq, size_of, title_of, versions, phases, filename):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = list(dict.fromkeys(size_of(r) for r in rows))
    fig, axes = plt.subplots(
        2, len(sizes), figsize=(4.6 * len(sizes), 8.4), squeeze=False
    )

    for ax, size in zip(axes[0], sizes):
        sub = [r for r in rows if size_of(r) == size]
        ps = [r["p"] for r in sub]
        t_seq = seq[size]["numpy"]
        for key, label, marker in versions:
            ax.plot(
                ps, [t_seq / r[key]["total"] for r in sub], marker=marker, label=label
            )
        ax.plot(ps, ps, ":", color="gray", label="идеальное S = p")
        ax.axhline(1.0, color="black", linewidth=0.8)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ps, [str(p) for p in ps])
        ax.set_title(f"{title_of(size)}: ускорение")
        ax.set_xlabel("число процессов p")
        ax.grid(True, which="both", alpha=0.3)
    axes[0][0].set_ylabel("S = T_seq(numpy) / T_par")
    axes[0][0].legend(fontsize=7)

    full = versions[:2]
    for ax, size in zip(axes[1], sizes):
        sub = [r for r in rows if size_of(r) == size]
        runs = [(r, key) for r in sub for key, _, _ in full]
        labels = [
            f"p={r['p']}\n{'R' if key == full[0][0] else key[0].upper()}"
            for r, key in runs
        ]
        bottoms = np.zeros(len(runs))
        for phase, name in phases:
            heights = np.array([1e3 * r[key][phase] for r, key in runs])
            ax.bar(range(len(runs)), heights, bottom=bottoms, label=name)
            bottoms += heights
        ax.axhline(
            1e3 * seq[size]["numpy"],
            color="red",
            linestyle="--",
            label="последовательно (numpy)",
        )
        ax.set_xticks(range(len(runs)), labels, fontsize=7)
        ax.set_title(f"{title_of(size)}: время по фазам")
        ax.set_ylabel("время, мс")
        ax.grid(True, axis="y", alpha=0.3)
    axes[1][0].legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(REPORT / filename, dpi=130)
    plt.close(fig)


def save_csv(filename, header, lines):
    with open(REPORT / filename, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(lines)


def save(dot_rows, dot_seq, tm_rows, tm_seq, collect_rows):
    with open(REPORT / "raw_timings.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dot": {
                    "sequential": {str(m): v for m, v in dot_seq.items()},
                    "parallel": dot_rows,
                },
                "tmatvec": {
                    "sequential": {f"{m}x{n}": v for (m, n), v in tm_seq.items()},
                    "parallel": tm_rows,
                },
                "collect": collect_rows,
            },
            f,
            indent=2,
        )

    lines = []
    for r in dot_rows:
        s = dot_seq[r["M"]]
        for key, _, _ in DOT_VERSIONS:
            d = r[key]
            lines.append(
                [r["M"], r["p"], s["numpy"], key, d["total"]]
                + [d.get(k, "") for k, _ in DOT_PHASES]
                + [d.get("rel_error", "")]
            )
    save_csv(
        "dot_performance.csv",
        [
            "M",
            "p",
            "T_seq_numpy",
            "version",
            "T_total",
            "scatter",
            "compute",
            "reduce",
            "rel_error",
        ],
        lines,
    )

    lines = []
    for r in tm_rows:
        s = tm_seq[(r["M"], r["N"])]
        for key, _, _ in TMATVEC_VERSIONS:
            d = r[key]
            lines.append(
                [r["M"], r["N"], r["p"], s["numpy"], key, d["total"]]
                + [d.get(k, "") for k, _ in TMATVEC_PHASES]
                + [d.get("max_rel_error", "")]
            )
    save_csv(
        "tmatvec_performance.csv",
        [
            "M",
            "N",
            "p",
            "T_seq_numpy",
            "version",
            "T_total",
            "distribute",
            "compute",
            "collect",
            "max_rel_error",
        ],
        lines,
    )

    save_csv(
        "collect_performance.csv",
        ["N", "p", "T_reduce", "T_gather_sum"],
        [[r["N"], r["p"], r["reduce"], r["gather"]] for r in collect_rows],
    )


def main():
    REPORT.mkdir(exist_ok=True)
    dot_rows, dot_seq = bench_dot()
    with tempfile.TemporaryDirectory() as tmp:
        tm_rows, tm_seq = bench_tmatvec(tmp)
    collect_rows = bench_collect()
    save(dot_rows, dot_seq, tm_rows, tm_seq, collect_rows)
    plot(
        dot_rows,
        dot_seq,
        lambda r: r["M"],
        lambda M: f"M = {M:.0e}".replace("e+0", "e"),
        DOT_VERSIONS,
        DOT_PHASES,
        "dot_speedup.png",
    )
    plot(
        tm_rows,
        tm_seq,
        lambda r: (r["M"], r["N"]),
        lambda s: f"{s[0]} x {s[1]}",
        TMATVEC_VERSIONS,
        TMATVEC_PHASES,
        "tmatvec_speedup.png",
    )
    print(f"Saved to {REPORT}")


if __name__ == "__main__":
    main()
