"""Thước đo RL và thước đo tổng hợp (Mục 3.1 của paper)."""
import numpy as np

QS = (5, 10, 25, 75, 90, 95)


def summarize(rl: np.ndarray, tau: int = 1) -> dict:
    """ARL (hoặc CED nếu tau > 1), SDRL, SE, MDRL, phân vị."""
    r = rl[rl >= tau].astype(float) - (tau - 1)
    n = r.size
    out = {"n": n, "ARL": r.mean(), "SDRL": r.std(ddof=1)}
    out["SE"] = out["SDRL"] / np.sqrt(n)
    out["MDRL"] = float(np.median(r))
    for q, v in zip(QS, np.percentile(r, QS)):
        out[f"P{q:02d}"] = float(v)
    return out


def eql(deltas, arls):
    """EQL ≈ (1/m)·Σ δ²·ARL(δ) trên các mức δ > 0 (đã kiểm với Table 6)."""
    d, a = np.asarray(deltas, float), np.asarray(arls, float)
    return float(np.mean(d**2 * a))


def rarl(arls, arls_bench):
    return float(np.mean(np.asarray(arls) / np.asarray(arls_bench)))


def rmi(arls, arls_min, kind="mean"):
    r = (np.asarray(arls) - np.asarray(arls_min)) / np.asarray(arls_min)
    return float(r.mean() if kind == "mean" else r.sum())
