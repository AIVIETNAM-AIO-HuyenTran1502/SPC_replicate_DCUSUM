"""Giai đoạn 5: ví dụ ứng dụng (Mục 5, Figure 9, bảng phát hiện, ma trận nhầm lẫn).

Chạy: python -m dcusum3.experiments.p5_application [R]

Thiết kế của paper: 125 profile, 5 khối × 25:
  I   (1–25)    IC
  II  (26–50)   δI = 0.02
  III (51–75)   δS = 0.02
  IV  (76–100)  δE = 1.002
  V   (101–125) δI = δS = 0.02
5 chart chạy liên tục qua các khối. "Tín hiệu" = profile có thống kê chuẩn hóa > 1.

Mỗi cấu hình mô phỏng R bộ dữ liệu độc lập (mỗi bộ = một "seed"), tính phân phối của:
số tín hiệu mỗi khối, profile tín hiệu đầu tiên, độ chính xác AR, đỉnh thống kê chuẩn hóa.

Các biến thể:
  - policy: "none" (không reset) | "reset" (đặt lại 0 sau mỗi tín hiệu)
  - slope : quy ước δS: "coded" (x mã hóa), "uncoded" (x = 2,4,6,8), "dose" (x = 0,0.5,1,1.5)
  - s     : hệ số phóng đại dịch chuyển (δI, δS -> s·0.02; δE -> 1 + s·0.002)
"""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dcusum3 import config as C
from dcusum3 import charts
from dcusum3.sampler import Shift, Scale, sample

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("DCUSUM3_RESULTS", ROOT / "results"))
OUT.mkdir(exist_ok=True)
BLOCKS = ["I", "II", "III", "IV", "V"]
SLOPE = {
    "coded": Scale(cross_SI=0.0),
    "uncoded": Scale(),                                            # x = 2,4,6,8 (Table 3)
    "dose": Scale(c_S=math.sqrt(C.SXX) / 4, cross_SI=2 * 0.75),    # x = 0,0.5,1,1.5 (Mục 5)
}

# Số liệu báo cáo trong paper (bảng phát hiện, ma trận nhầm lẫn, đỉnh trên Figure 9 đọc bằng mắt)
PAPER = {
    "shewhart3": dict(sig=[0, 2, 2, 1, 4], first=[None, 34, 56, 85, 108], AR=[0.54, 0.54, 0.52, 0.58], peakII=3.45),
    "ewma3": dict(sig=[1, 3, 2, 2, 3], first=[17, 33, 56, 85, 110], AR=[0.54, 0.52, 0.52, 0.54], peakII=2.2),
    "cusum3": dict(sig=[0, 8, 3, 3, 6], first=[None, 31, 53, 82, 109], AR=[0.66, 0.56, 0.56, 0.62], peakII=11.0),
    "dewma3": dict(sig=[1, 1, 0, 0, 5], first=[8, 47, None, None, 111], AR=[0.50, 0.48, 0.48, 0.58], peakII=1.1),
    "dcusum3": dict(sig=[0, 11, 4, 4, 6], first=[None, 31, 53, 81, 109], AR=[0.72, 0.58, 0.58, 0.62], peakII=19.0),
}


def block_shift(b, s):
    d = 0.02 * s
    return {"I": Shift(), "II": Shift(dI=d), "III": Shift(dS=d),
            "IV": Shift(dE=1 + 0.002 * s), "V": Shift(dI=d, dS=d)}[b]


def simulate(R, s=1.0, slope="uncoded", policy="none", seed=7):
    """Trả về dict chart -> mảng z (R × 125), dùng chung dữ liệu cho 5 chart."""
    rng = np.random.default_rng(seed)
    scale = SLOPE[slope]
    data = []
    for b in BLOCKS:
        sh = block_shift(b, s)
        for _ in range(25):
            data.append(sample(rng, R, sh, scale))
    out = {}
    for name in C.CHARTS:
        ch = charts.make(name, R)
        Z = np.empty((R, 125))
        for t, (zI, zS, e) in enumerate(data):
            ch.step(zI, zS, e)
            Z[:, t] = ch.zstat()
            if policy == "reset":
                ch.reset(Z[:, t] > 1)
        out[name] = Z
    return out


def summarize(Z):
    sig = (Z > 1).reshape(Z.shape[0], 5, 25)
    n = sig.sum(axis=2)                                       # R × 5
    first = np.where(sig.any(axis=2), sig.argmax(axis=2) + 1 + 25 * np.arange(5), np.nan)
    fp = n[:, 0]
    ar = ((25 - fp)[:, None] + n[:, 1:]) / 50.0               # R × 4 (khối II–V)
    peakII = Z[:, 25:50].max(axis=1)
    return n, first, ar, peakII


def row_stats(name, n, first, ar, peakII, tag):
    pp = PAPER[name]
    r = dict(tag=tag, chart=name)
    for j, b in enumerate(BLOCKS):
        r[f"sig_{b}_mean"] = n[:, j].mean()
        r[f"P(sig_{b}>=paper)"] = (n[:, j] >= pp["sig"][j]).mean()
    for j, b in enumerate(BLOCKS[1:]):
        r[f"AR_{b}_mean"] = ar[:, j].mean()
    r["P(FP_I=0)"] = (n[:, 0] == 0).mean()
    r["peakII_median"] = np.median(peakII)
    r["peakII_p99"] = np.quantile(peakII, 0.99)
    r["P(peakII>=paper)"] = (peakII >= pp["peakII"]).mean()
    # xác suất một bộ dữ liệu cho đúng cả 5 số tín hiệu như paper
    r["P(all5_sig=paper)"] = (n == np.array(pp["sig"])).all(axis=1).mean()
    return r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    R = int(float(sys.argv[1])) if len(sys.argv) > 1 else 2000
    t0 = time.time()

    # 1) Đúng thiết kế của paper (s = 1)
    rows = []
    for slope in SLOPE:
        for policy in ("none", "reset"):
            out = simulate(R, 1.0, slope, policy)
            for name, Z in out.items():
                rows.append(row_stats(name, *summarize(Z), tag=f"s=1|{slope}|{policy}"))
    base = pd.DataFrame(rows)
    base.to_csv(OUT / "p5_design_s1.csv", index=False)
    print(f"== 1) Thiết kế đúng như paper (δ = 0,02; δE = 1,002), R = {R} bộ dữ liệu ==")
    cols = ["tag", "chart"] + [f"sig_{b}_mean" for b in BLOCKS] + ["P(FP_I=0)", "peakII_median", "peakII_p99",
                                                                   "P(peakII>=paper)", "P(all5_sig=paper)"]
    print(base[base.tag.str.contains("uncoded")][cols].round(3).to_string(index=False))
    d = base[base.chart == "dcusum3"][["tag", "P(sig_II>=paper)", "P(sig_III>=paper)", "P(sig_IV>=paper)",
                                       "P(sig_V>=paper)", "P(peakII>=paper)"]]
    print("\nDCUSUM3: xác suất đạt ít nhất số tín hiệu paper báo cáo (11/4/4/6) và đỉnh ≥ 19:")
    print(d.round(4).to_string(index=False))

    # 2) Quét hệ số phóng đại s
    rows = []
    for policy in ("none", "reset"):
        for s in (1, 5, 10, 15, 20, 30, 50):
            out = simulate(R, s, "uncoded", policy)
            for name, Z in out.items():
                rows.append(row_stats(name, *summarize(Z), tag=f"s={s}|uncoded|{policy}") | {"s": s, "policy": policy})
    scan = pd.DataFrame(rows)
    scan.to_csv(OUT / "p5_scale_scan.csv", index=False)
    print("\n== 2) Quét hệ số phóng đại s (quy ước độ dốc x = 2,4,6,8) ==")
    for policy in ("none", "reset"):
        d = scan[(scan.policy == policy)]
        piv = d.pivot(index="s", columns="chart", values="sig_II_mean")[C.CHARTS]
        print(f"\n-- policy = {policy}: số tín hiệu trung bình ở khối II (paper: Shewhart 2, EWMA 3, CUSUM 8, DEWMA 1, DCUSUM 11)")
        print(piv.round(2).to_string())
        piv = d.pivot(index="s", columns="chart", values="peakII_median")[C.CHARTS]
        print(f"   đỉnh thống kê chuẩn hóa (trung vị) ở khối II (paper ≈ 3,45 / 2,2 / 11 / 1,1 / 19):")
        print(piv.round(2).to_string())

    # 3) Bảng tóm tắt cho DCUSUM3 ở cấu hình gần paper nhất
    print("\n== 3) Mọi chart: số tín hiệu trung bình ở các khối, s = 1, không reset ==")
    d = base[base.tag == "s=1|uncoded|none"]
    print(d[["chart"] + [f"sig_{b}_mean" for b in BLOCKS] + [f"AR_{b}_mean" for b in BLOCKS[1:]]].round(3).to_string(index=False))
    print(f"\nThời gian: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
