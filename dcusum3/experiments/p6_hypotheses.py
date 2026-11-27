"""Cách 2: tìm cơ chế sinh dữ liệu làm kết quả Mục 5 của paper trở nên "điển hình".

Chạy: python -m dcusum3.experiments.p6_hypotheses [R]

Mỗi cấu hình (giả thuyết × tham số × reset/không reset) sinh R bộ dữ liệu 125 profile ở mức
quan sát Y (nên ngoại lai một điểm đo tác động đồng thời lên b0, b1 và MSE như thực tế),
chạy 5 chart, rồi tính thống kê tóm tắt cho từng chart:
  - số tín hiệu mỗi khối (5 số), lấy từ bảng phát hiện của paper;
  - log(đỉnh) mỗi khối (5 số), lấy từ Figure 9 đã số hóa.
Mức hợp lý: p-value Monte Carlo của khoảng cách chuẩn hóa
  D = trung bình ((s − μ)/σ)², p = P(D_mô phỏng ≥ D_paper),
tính riêng cho nhóm A (Shewhart3, EWMA3, DEWMA3), nhóm B (CUSUM3, DCUSUM3) và cả 5 chart.

Giả thuyết:
  H0  thiết kế gốc: δI = δS = 0,02; δE = 1,002 (σ0 = 1)
  H1  dịch 2% tương đối: B0 13 → 13,26 (δI = 0,26), B1 2 → 2,04 (δS = 0,04), δE ∈ {1,002; 1,02}
  H2  σ dữ liệu = r·σ0 (giới hạn tính với σ0), r ∈ {1,2; 1,5}
  H3  ngoại lai từng điểm đo: Y += ±k·σ với xác suất ε
  H4  sai số Student-t(ν), không chuẩn hóa phương sai
  (H1 kết hợp H3, H4 cũng được thử.)
"""
import itertools
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dcusum3 import config as C
from dcusum3 import charts
from dcusum3.experiments.p5_application import PAPER

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("DCUSUM3_RESULTS", ROOT / "results"))
OUT.mkdir(exist_ok=True)
TGT = ROOT / "targets"
CH = C.CHARTS
GROUPS = {"A (Shewhart/EWMA/DEWMA)": ["shewhart3", "ewma3", "dewma3"],
          "B (CUSUM/DCUSUM)": ["cusum3", "dcusum3"],
          "cả 5 chart": CH}
X = np.array(C.X_CODED)


def gen(rng, R, h):
    """Sinh (zI, zS, eE) dạng (125, R) từ mô phỏng Y. h: dict tham số giả thuyết."""
    s = h.get("s", 1.0)
    dI, dS, dE = h.get("dI", 0.02) * s, h.get("dS", 0.02) * s, h.get("dE", 1.002)
    cross = 5.0 if h.get("slope", "uncoded") == "uncoded" else 0.0      # x̄ của x = 2,4,6,8
    r = h.get("r", 1.0)
    eps, k, nu = h.get("eps", 0.0), h.get("k", 0.0), h.get("nu", None)
    vp, vm = h.get("vp", 0.0), h.get("vm", 1.0)        # H5: ở khối II–V, xác suất vp một profile có σ nhân vm
    shifts = {0: (0, 0, 1.0), 1: (dI, 0, 1.0), 2: (0, dS, 1.0), 3: (0, 0, dE), 4: (dI, dS, 1.0)}
    out = np.empty((3, 125, R))
    for t in range(125):
        a, b, e = shifts[t // 25]
        sig = r * e
        if nu is None:
            err = rng.standard_normal((R, 4))
        else:
            err = rng.standard_t(nu, (R, 4))
        err *= sig
        if vp > 0 and t >= 25:
            big = rng.random(R) < vp
            err[big] *= vm
        if eps > 0:
            m = rng.random((R, 4)) < eps
            err += m * k * sig * rng.choice([-1.0, 1.0], (R, 4))
        B0 = C.B00 + a + cross * b
        B1 = C.B10 + b
        Y = B0 + B1 * X + err
        b0 = Y.mean(axis=1)
        b1 = (Y @ X) / C.SXX
        mse = ((Y - b0[:, None] - b1[:, None] * X) ** 2).sum(axis=1) / 2
        out[0, t] = (b0 - C.B00) / (1 / 2)
        out[1, t] = (b1 - C.B10) * math.sqrt(C.SXX)
        out[2, t] = np.log(mse) / math.sqrt(C.XI)
    return out


def run_charts(data, reset):
    R = data.shape[2]
    Z = {}
    for c in CH:
        ch = charts.make(c, R)
        z = np.empty((R, 125))
        for t in range(125):
            ch.step(data[0, t], data[1, t], data[2, t])
            z[:, t] = ch.zstat()
            if reset:
                ch.reset(z[:, t] > 1)
        Z[c] = z
    return Z


def stats_sim(Z):
    """Trả về dict chart -> mảng (R, 10): 5 số tín hiệu + 5 log(đỉnh) theo khối."""
    out = {}
    for c, z in Z.items():
        zb = z.reshape(z.shape[0], 5, 25)
        out[c] = np.concatenate([(zb > 1).sum(axis=2), np.log(np.maximum(zb.max(axis=2), 0.05))], axis=1)
    return out


def stats_obs():
    dig = pd.read_csv(TGT / "fig9_digitized.csv")
    out = {}
    for c in CH:
        v = dig[dig.chart == c].sort_values("profile").value.clip(lower=0).values.reshape(5, 25)
        out[c] = np.concatenate([np.array(PAPER[c]["sig"], float), np.log(np.maximum(v.max(axis=1), 0.05))])
    return out


def plausibility(sim, obs, charts_):
    S = np.concatenate([sim[c] for c in charts_], axis=1)
    o = np.concatenate([obs[c] for c in charts_])
    mu = S.mean(axis=0)
    floor = np.tile(np.r_[np.full(5, 0.5), np.full(5, 0.1)], len(charts_))
    sd = np.maximum(S.std(axis=0), floor)
    Dsim = (((S - mu) / sd) ** 2).mean(axis=1)
    Dobs = (((o - mu) / sd) ** 2).mean()
    return float((Dsim >= Dobs).mean()), float(Dobs), float(np.median(Dsim))


def acceptance(sim, obs, charts_):
    """Tỉ lệ bộ dữ liệu 'giống paper' (kiểu ABC rejection):
    - counts: khối I đúng bằng paper, các khối II–V lệch ≤ 1 tín hiệu, cho mọi chart của nhóm;
    - counts+peaks: thêm điều kiện đỉnh mỗi khối trong khoảng ×1,5 của paper."""
    ok_c = np.ones(next(iter(sim.values())).shape[0], bool)
    ok_p = ok_c.copy()
    for c in charts_:
        s, o = sim[c], obs[c]
        cnt = (s[:, 0] == o[0]) & (np.abs(s[:, 1:5] - o[1:5]) <= 1).all(axis=1)
        pk = (np.abs(s[:, 5:] - o[5:]) <= math.log(1.5)).all(axis=1)
        ok_c &= cnt
        ok_p &= cnt & pk
    return float(ok_c.mean()), float(ok_p.mean())


def _match(sim, o_by_chart, charts_, mode):
    ok = np.ones(next(iter(sim.values())).shape[0], bool)
    for c in charts_:
        s, o = sim[c], o_by_chart[c]
        if mode == "strict":
            ok &= (s[:, 0] == o[0]) & (np.abs(s[:, 1:5] - o[1:5]) <= 1).all(axis=1)
        else:   # nới lỏng: khối I đúng bằng, tổng khối II–V lệch ≤ 2
            ok &= (s[:, 0] == o[0]) & (np.abs(s[:, 1:5].sum(axis=1) - o[1:5].sum()) <= 2)
    return ok.mean()


def relative_plausibility(sim, obs, charts_, mode, n_ref=200, seed=0):
    """Tỉ lệ khớp của paper so với tỉ lệ khớp điển hình của một bộ dữ liệu sinh từ chính mô hình.
    Trả về (tỉ lệ paper, trung vị tỉ lệ tham chiếu, phân vị của paper trong các bộ tham chiếu)."""
    rng = np.random.default_rng(seed)
    R = next(iter(sim.values())).shape[0]
    a_obs = _match(sim, obs, charts_, mode)
    refs = []
    for i in rng.choice(R, n_ref, replace=False):
        o = {c: sim[c][i] for c in charts_}
        refs.append(_match(sim, o, charts_, mode) - 1.0 / R)        # bỏ chính nó
    refs = np.array(refs)
    return a_obs, float(np.median(refs)), float((refs <= a_obs).mean())


def configs():
    rel = dict(dI=0.26, dS=0.04)
    cfg = [("H0 thiết kế gốc", {})]
    for sl, de in itertools.product(("coded", "uncoded"), (1.002, 1.02)):
        cfg.append((f"H1 2% tương đối, δS {sl}, δE={de}", dict(rel, slope=sl, dE=de)))
    for r in (1.2, 1.5):
        cfg.append((f"H2 σ dữ liệu = {r}σ0", dict(r=r)))
    for eps, k in itertools.product((0.005, 0.01, 0.02, 0.05), (5, 10, 20, 40)):
        cfg.append((f"H3 ngoại lai ε={eps}, k={k}", dict(eps=eps, k=k)))
    for nu in (2.5, 3, 5):
        cfg.append((f"H4 Student-t ν={nu}", dict(nu=nu)))
    for eps, k in itertools.product((0.01, 0.02), (10, 20, 40)):
        cfg.append((f"H1+H3 2% tương đối + ngoại lai ε={eps}, k={k}", dict(rel, slope="uncoded", eps=eps, k=k)))
    for nu in (2.5, 3):
        cfg.append((f"H1+H4 2% tương đối + Student-t ν={nu}", dict(rel, slope="uncoded", nu=nu)))
    for s in (10, 20):
        cfg.append((f"H0' phóng đại s={s}", dict(s=s)))
    for vp, vm in itertools.product((0.08, 0.15), (10, 100, 1000)):
        cfg.append((f"H5 tăng phương sai rời rạc ở khối II–V: p={vp}, σ×{vm}", dict(vp=vp, vm=vm)))
    return cfg


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    R = int(float(sys.argv[1])) if len(sys.argv) > 1 else 20000
    obs = stats_obs()
    rows, t0 = [], time.time()
    detail = {}
    for i, (name, h) in enumerate(configs()):
        rng = np.random.default_rng(1000 + i)
        data = gen(rng, R, h)
        for reset in (False, True):
            sim = stats_sim(run_charts(data, reset))
            row = dict(hypothesis=name, reset=reset)
            for g, cs in GROUPS.items():
                p, d, dm = plausibility(sim, obs, cs)
                row[f"p {g}"] = p
                row[f"D {g}"] = d
                a_c, a_p = acceptance(sim, obs, cs)
                row[f"acc {g}"] = a_c
                row[f"acc+peak {g}"] = a_p
                for mode in ("strict", "relaxed"):
                    a, ref, q = relative_plausibility(sim, obs, cs, mode)
                    row[f"{mode} paper {g}"] = a
                    row[f"{mode} ref {g}"] = ref
                    row[f"{mode} pct {g}"] = q
            for c in CH:
                row[f"sig_{c}"] = "/".join(f"{v:.1f}" for v in sim[c][:, :5].mean(axis=0))
                row[f"peak_{c}"] = "/".join(f"{v:.1f}" for v in np.exp(np.median(sim[c][:, 5:], axis=0)))
            rows.append(row)
            detail[(name, reset)] = sim
        print(f"  {i + 1}/{len(configs())} {name} ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "p6_hypotheses.csv", index=False)

    pcols = [c for c in df.columns if c.startswith("p ")]
    acols = [c for c in df.columns if c.startswith("acc")]
    print("\n== Tỉ lệ bộ dữ liệu giống paper theo từng khối (ABC; R = %d) ==" % R)
    print(df[["hypothesis", "reset"] + acols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    for mode in ("strict", "relaxed"):
        cols = [c for c in df.columns if c.startswith(mode + " ")]
        print(f"\n== Tỉ lệ khớp ({mode}) của paper so với mức điển hình của mô hình "
              "(paper | ref = trung vị tham chiếu | pct = tỉ lệ bộ tham chiếu khớp kém hơn hoặc bằng paper) ==")
        print(df[["hypothesis", "reset"] + cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n== Mức hợp lý (p-value Monte Carlo; ≥ 0,05 nghĩa là số liệu paper là kết quả 'bình thường') ==")
    print(df[["hypothesis", "reset"] + pcols].round(3).to_string(index=False))
    print("\nSố liệu paper (số tín hiệu theo khối / đỉnh theo khối):")
    for c in CH:
        print(f"  {c:9s} " + "/".join(f"{v:.0f}" for v in obs[c][:5]) + "   đỉnh " + "/".join(f"{v:.1f}" for v in np.exp(obs[c][5:])))
    for g in GROUPS:
        best = df.sort_values(f"p {g}", ascending=False).iloc[0]
        print(f"\nTốt nhất cho nhóm {g}: {best.hypothesis}, reset={best.reset}, p={best[f'p {g}']:.3f}")
        for c in GROUPS[g]:
            print(f"   {c:9s} mô phỏng TB tín hiệu {best[f'sig_{c}']}  đỉnh trung vị {best[f'peak_{c}']}")
    print(f"\nThời gian: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
