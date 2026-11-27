"""Mô phỏng run length (RL), vector hóa theo replicate, chạy song song.

Zero-state: tau = 1 (dịch chuyển từ profile đầu tiên).
Steady-state: tau > 1; profile 1..tau-1 là IC, replicate báo động trước tau bị
loại (RL = -1), CED = E[RL - tau + 1 | RL >= tau].
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import os
import numpy as np

from . import charts
from .sampler import Shift, Scale, sample

IC = Shift()
# RAM máy hạn chế (~3 GB trống): giới hạn số tiến trình
DEFAULT_JOBS = int(os.environ.get("DCUSUM3_JOBS", min(6, os.cpu_count() or 1)))


@dataclass(frozen=True)
class Spec:
    chart: str
    shift: Shift = Shift()
    scale: Scale = Scale()
    params: str = "ISE"
    tau: int = 1
    chart_kw: tuple = ()            # tuple các cặp (key, value), để hash/pickle được
    max_t: int = 50_000


def run_chunk(spec: Spec, m: int, seed) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    ch = charts.make(spec.chart, m, params=spec.params, **dict(spec.chart_kw))
    rl = np.full(m, spec.max_t + 1, dtype=np.int64)   # chưa báo động trong max_t
    idx = np.arange(m)
    for t in range(1, spec.max_t + 1):
        if idx.size == 0:
            break
        sh = spec.shift if t >= spec.tau else IC
        zI, zS, e = sample(rng, idx.size, sh, spec.scale)
        alarm = ch.step(zI, zS, e)
        if alarm.any():
            rl[idx[alarm]] = t if t >= spec.tau else -1
            keep = ~alarm
            idx = idx[keep]
            ch.compress(keep)
    return rl


def run(spec: Spec, reps: int = 1_000_000, seed: int = 20261126,
        n_jobs: int | None = None, chunks: int = 64) -> np.ndarray:
    """RL của `reps` replicate. Cùng seed -> cùng số ngẫu nhiên (CRN)."""
    n_jobs = n_jobs or DEFAULT_JOBS
    chunks = min(chunks, reps)
    sizes = np.full(chunks, reps // chunks)
    sizes[: reps % chunks] += 1
    seeds = np.random.SeedSequence(seed).spawn(chunks)
    if n_jobs == 1:
        parts = [run_chunk(spec, int(s), sd) for s, sd in zip(sizes, seeds)]
    else:
        with ProcessPoolExecutor(n_jobs) as ex:
            parts = list(ex.map(run_chunk, [spec] * chunks, [int(s) for s in sizes], seeds))
    return np.concatenate(parts)


def run_many(specs, reps=1_000_000, seed=20261126, n_jobs=None, chunks=32):
    """Chạy nhiều Spec trong một pool (mỗi Spec dùng cùng seed -> CRN)."""
    n_jobs = n_jobs or DEFAULT_JOBS
    sizes = np.full(chunks, reps // chunks)
    sizes[: reps % chunks] += 1
    seeds = np.random.SeedSequence(seed).spawn(chunks)
    jobs = [(i, sp, int(s), sd) for i, sp in enumerate(specs) for s, sd in zip(sizes, seeds)]
    out = [[] for _ in specs]
    with ProcessPoolExecutor(n_jobs) as ex:
        futs = [(i, ex.submit(run_chunk, sp, s, sd)) for i, sp, s, sd in jobs]
        for i, f in futs:
            out[i].append(f.result())
    return [np.concatenate(o) for o in out]
