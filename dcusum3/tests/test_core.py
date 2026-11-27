"""Test lõi. Chạy: python -m dcusum3.tests.test_core (hoặc pytest nếu có)."""
import math
import numpy as np
from scipy import stats

from dcusum3 import config as C
from dcusum3.sampler import Shift, Scale, sample, sample_from_Y, lnmse_bias
from dcusum3 import engine
from dcusum3.metrics import summarize


def test_xi():
    assert abs(C.XI - 1.6333) < 1e-3
    assert C.SXX == 20


def test_sampler_moments():
    rng = np.random.default_rng(1)
    zI, zS, e = sample(rng, 2_000_000, Shift(), Scale())
    assert abs(zI.mean()) < 0.005 and abs(zI.std() - 1) < 0.005
    assert abs(zS.mean()) < 0.005 and abs(zS.std() - 1) < 0.005
    raw = e * math.sqrt(C.XI)
    # ln(χ²_2/2): mean = ψ(1) = -0.5772, var = π²/6 = 1.6449
    assert abs(raw.mean() - lnmse_bias()) < 0.005
    assert abs(raw.var() - math.pi**2 / 6) < 0.01


def test_direct_vs_Y():
    """Sinh trực tiếp và sinh từ Y cho cùng phân phối (KS test)."""
    sh = Shift(0.3, 0.05, 1.3)
    a = sample(np.random.default_rng(2), 200_000, sh, Scale())
    b = sample_from_Y(np.random.default_rng(3), 200_000, sh, Scale())
    for u, v in zip(a, b):
        assert stats.ks_2samp(u, v).pvalue > 1e-3


def _shewhart_arl0_exact(p):
    lim = C.LIMITS["shewhart3"]
    if p == "E":
        # P(eE > L) = P(Exp(1) > exp(L·√ξ))
        return 1 / math.exp(-math.exp(lim["E"] * math.sqrt(C.XI)))
    lo, hi = lim[p]
    return 1 / (stats.norm.cdf(lo) + stats.norm.sf(hi))


def test_shewhart_sim_vs_exact():
    for p in "IE":
        rl = engine.run(engine.Spec("shewhart3", params=p), reps=200_000, n_jobs=1, chunks=4)
        s = summarize(rl)
        exact = _shewhart_arl0_exact(p)
        assert abs(s["ARL"] - exact) < 4 * s["SE"], (p, s["ARL"], exact)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("PASS", name)
