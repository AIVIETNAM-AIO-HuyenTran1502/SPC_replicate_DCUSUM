"""Sinh thống kê chuẩn hóa (zI, zS, eE) cho mỗi profile.

Với x đã mã hóa (tổng bằng 0), b0, b1 và MSE độc lập:
    zI = (b0 - B00) / (σ0/√n)    = c_I·δI + δE·Z1
    zS = (b1 - B10) / (σ0/√Sxx)  = c_S·δS + δE·Z2
    (và zI += cross_SI·δS: dịch độ dốc trên x chưa mã hóa kéo theo hệ số chặn ở tâm)
    eE = (ln MSE - center) / √ξ(n),  MSE = σ0²·δE²·χ²_{n-2}/(n-2)

`center` = ln σ0² = 0 theo paper (không hiệu chỉnh độ chệch của ln MSE).
"""
from dataclasses import dataclass
import math
import numpy as np

from . import config as C


@dataclass(frozen=True)
class Shift:
    dI: float = 0.0
    dS: float = 0.0
    dE: float = 1.0


@dataclass(frozen=True)
class Scale:
    c_I: float = C.C_I
    c_S: float = C.C_S_THEORY
    bias_correct: bool = False      # True: trừ E[ln MSE] thay vì ln σ0²
    cross_SI: float = C.CROSS_SI    # dịch zI thêm cross_SI·δS (dịch độ dốc trên x chưa mã hóa); 0 = mô tả của paper
    e_div: str = "sqrt_xi"          # chuẩn hóa ln MSE: chia √ξ(n) (paper) hoặc ξ(n) ("xi")


def lnmse_bias(n: int = C.N) -> float:
    """E[ln(χ²_ν/ν)] với ν = n - 2 (≈ -0.577 khi n = 4)."""
    from scipy.special import digamma   # import muộn: tiến trình con không cần scipy
    v = n - 2
    return float(digamma(v / 2) + math.log(2 / v))


def sample(rng: np.random.Generator, m: int, shift: Shift, scale: Scale, n: int = C.N):
    v = n - 2
    zI = rng.standard_normal(m)
    zS = rng.standard_normal(m)
    if v == 2:
        g = rng.standard_exponential(m)          # χ²_2/2 ~ Exp(1)
    else:
        g = rng.standard_gamma(v / 2, m) * (2 / v)
    if shift.dE != 1.0:
        zI *= shift.dE
        zS *= shift.dE
    if shift.dI:
        zI += scale.c_I * shift.dI
    if shift.dS:
        zS += scale.c_S * shift.dS
        if scale.cross_SI:
            zI += scale.cross_SI * shift.dS
    e = np.log(g)
    center = lnmse_bias(n) if scale.bias_correct else 0.0
    e += 2 * math.log(shift.dE) - center
    e *= 1 / (math.sqrt(C.xi(n)) if scale.e_div == "sqrt_xi" else C.xi(n))
    return zI, zS, e


def sample_from_Y(rng, m, shift: Shift, scale: Scale, n: int = C.N):
    """Cách chậm: sinh Y rồi ước lượng hồi quy (chỉ dùng để kiểm tra)."""
    x = np.asarray(C.X_CODED)
    sxx = float(x @ x)
    sig = C.SIGMA0 * shift.dE
    B0 = C.B00 + scale.c_I * shift.dI * C.SIGMA0 / math.sqrt(n)
    B1 = C.B10 + scale.c_S * shift.dS * C.SIGMA0 / math.sqrt(sxx)
    B0 += scale.cross_SI * shift.dS * C.SIGMA0 / math.sqrt(n)
    Y = B0 + B1 * x + sig * rng.standard_normal((m, n))
    b0 = Y.mean(axis=1)
    b1 = (Y @ x) / sxx
    res = Y - b0[:, None] - b1[:, None] * x
    mse = (res**2).sum(axis=1) / (n - 2)
    zI = (b0 - C.B00) / (C.SIGMA0 / math.sqrt(n))
    zS = (b1 - C.B10) / (C.SIGMA0 / math.sqrt(sxx))
    center = lnmse_bias(n) if scale.bias_correct else 0.0
    e = (np.log(mse / C.SIGMA0**2) - center) / math.sqrt(C.xi(n))
    return zI, zS, e


# Quy ước riêng của Table 5 (xem config.CROSS_SI)
SCALE_TABLE5 = Scale(cross_SI=0.0)
