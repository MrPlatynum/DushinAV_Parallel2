# Лабораторная работа № 2

## Коллективные операции MPI. Скалярное произведение и умножение транспонированной матрицы на вектор

| | |
|---|---|
| Студент | Душин Александр Владимирович |
| Группа | ПИН-м-о-26-1 |
| Дисциплина | Параллельные вычисления |

Часть 1 — скалярное произведение $(a, a)$ через `Scatterv` и `Reduce`/`Allreduce`.
Часть 2 — $b = A^T x$ через `Scatterv` и `Reduce(SUM)`.
Отчёт с описанием алгоритмов, замерами и анализом точности: [report.md](report.md).

## Установка

Windows (MPI ставится в виртуальное окружение пакетом Intel MPI `impi-rt` из `requirements-dev.txt`):

```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
set PATH=%CD%\.venv\Library\bin;%CD%\.venv\Scripts;%PATH%
```

В PowerShell последняя строка выглядит так:

```powershell
$env:PATH = "$PWD\.venv\Library\bin;$PWD\.venv\Scripts;$env:PATH"
```

Linux / WSL2:

```bash
sudo apt install openmpi-bin libopenmpi-dev
python3 -m pip install -r requirements.txt -r requirements-dev.txt
```

## Запуск

Команды выполняются из каталога `lab2/`.

### Часть 1: скалярное произведение

```bash
mpiexec -n 4 python src/dot_product.py
mpiexec -n 4 python src/dot_product.py --M 1000003
```

Процесс 0 создаёт $a = (1, 2, \dots, M)$, по умолчанию $M = 10^6$. За один запуск считаются оба варианта:
`Reduce` (результат на процессе 0) и `Allreduce` (результат на всех процессах). Программа сверяет ответ
с `numpy.dot(a, a)` и с точной формулой $M(M+1)(2M+1)/6$ и проверяет, что после `Allreduce` значение
одинаково на всех процессах.

### Часть 2: $b = A^T x$

```bash
mpiexec -n 2 python src/transposed_mat_vec.py
mpiexec -n 4 python src/transposed_mat_vec.py --data-dir data/test_503x300
mpiexec -n 8 python src/transposed_mat_vec.py --data-dir data/uneven_7x4
```

| Каталог | Размер | Зачем |
|---|---|---|
| `data/` | 5×3 | пример для проверки вручную: $b = (135, 150, 165)$ |
| `data/test_503x300` | 503×300 | основной тест; 503 не делится ни на какое число процессов |
| `data/uneven_7x4` | 7×4 | неравномерное разбиение и случай, когда процессов больше, чем строк |

Результат пишется в `Results_parallel.dat` в текущем каталоге (другое имя — параметр `--output`).
Программа сверяет его с `numpy.dot(A.T, x)` и печатает `Check with numpy.dot: OK`.

Формат данных: `in.dat` — `N`, затем `M`; `AData.dat` — $M \cdot N$ чисел по строкам матрицы;
`xData.dat` — **$M$** чисел (вектор умножается на $A^T$). Новый набор:

```bash
python scripts/generate_data.py --M 1000 --N 500 --out data/custom
mpiexec -n 4 python src/transposed_mat_vec.py --data-dir data/custom
```

## Проверки и замеры

```bash
flake8 src/ scripts/ --max-line-length=120 && black --check src/ scripts/ && mypy src/ scripts/ --ignore-missing-imports
python scripts/benchmark.py
```

`benchmark.py` запускает `mpiexec` на 1, 2, 4 и 8 процессах (если `mpiexec` нет в `PATH`, путь к нему
задаётся переменной `MPIEXEC`) и перезаписывает файлы в `report/`: таблицы `*_performance.csv`,
`raw_timings.json` и графики `dot_speedup.png`, `tmatvec_speedup.png`. Прогон занимает около 5 минут;
на время замеров лучше закрыть тяжёлые программы. Числа в `report.md` после этого нужно обновить вручную.
