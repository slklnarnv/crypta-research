"""Process pools sized for the machine they run on.

Each worker must run single-threaded: parallelism comes from the pool, and a
multi-threaded BLAS/OpenMP runtime in every worker reserves per-thread buffers
for all cores (measured: ~1.2 GB private memory per worker vs ~0.24 GB
single-threaded). The environment variables are read when a child process
first imports numpy/numba/torch, so they are set in the parent before the pool
spawns its children.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

_SINGLE_THREAD = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}
WORKER_MB = 300  # measured peak private memory of one benchmark/roll-out worker, with headroom


def auto_workers(requested: int | None = None) -> int:
    """``requested`` if given, else as many workers as cores and free commit memory allow."""
    if requested:
        return requested
    cores = max((os.cpu_count() or 2) - 1, 1)
    try:
        import psutil

        free_mb = (psutil.virtual_memory().available + psutil.swap_memory().free) / 2**20
        return max(1, min(cores, int(0.7 * free_mb / WORKER_MB)))
    except ImportError:
        return cores


def process_pool(workers: int | None = None) -> ProcessPoolExecutor:
    os.environ.update(_SINGLE_THREAD)
    return ProcessPoolExecutor(auto_workers(workers))
