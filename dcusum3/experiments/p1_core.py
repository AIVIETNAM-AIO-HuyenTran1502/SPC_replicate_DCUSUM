"""Giai đoạn 1: cổng kiểm tra.

Chạy:  python -m dcusum3.experiments.p1_core [arl0|tables24|slope|spot|all] [reps]

  arl0     : ARL0 riêng (15 chart con) và tổng (5 chart) so với Table 1/6
  tables24 : DCUSUM3 tại các điểm của Table 2 (intercept) và Table 4 (phương sai)
  slope    : chẩn đoán thang δS và kiểm Table 3
  spot     : kiểm điểm Table 5 (DCUSUM3) và Table 6 (5 chart)
"""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from dcusum3 import config as C
from dcusum3 import engine
from dcusum3.engine import Spec
from dcusum3.metrics import summarize
from dcusum3.sampler import Shift, Scale, SCALE_TABLE5

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("DCUSUM3_RESULTS", ROOT / "results"))
TGT = ROOT / "targets"
OUT.mkdir(exist_ok=True)


def tol_ok(sim, paper):
    """Tiêu chí đạt: lệch ≤ 2% hoặc ≤ 0.06 tuyệt đối. Lý do: bảng làm tròn 1–2 chữ số
    và giá trị của paper tự mang sai số Monte Carlo (không rõ số lần lặp)."""
    return bool(abs(sim - paper) <= max(0.02 * abs(paper), 0.06))


def shewhart_exact(p, lim=None):
    lim = lim or C.LIMITS["shewhart3"]
    if p == "E":
        return math.exp(math.exp(lim["E"] * math.sqrt(C.XI)))
    lo, hi = lim[p]
    return 1 / (stats.norm.cdf(lo) + stats.norm.sf(hi))


def part_arl0(reps):
    t1 = pd.read_csv(TGT / "table1_limits.csv")
    t6 = pd.read_csv(TGT / "table6_7_compare.csv")
    specs, keys = [], []
    for ch in C.CHARTS:
        for p in ("I", "S", "E", "ISE"):
            specs.append(Spec(ch, params=p))
            keys.append((ch, p))
    rls = engine.run_many(specs, reps=reps)
    rows = []
    for (ch, p), rl in zip(keys, rls):
        s = summarize(rl)
        if p == "ISE":
            # Table 6 in 3 giá trị ARL0 tổng (ở δI = 0, δS = 0, δE = 1): lấy trung bình
            ic = ((t6.param == "E") & (t6.delta == 1.0)) | ((t6.param != "E") & (t6.delta == 0))
            sub = t6[(t6.chart == ch) & ic]
            target, target_sd = sub.ARL.mean(), sub.SDRL.mean()
        else:
            target = float(t1[(t1.chart == ch) & (t1.param == p)].arl0_individual.iloc[0])
            target_sd = np.nan
        row = dict(chart=ch, params=p, ARL0_sim=s["ARL"], SE=s["SE"], SDRL_sim=s["SDRL"],
                   ARL0_paper=target, SDRL_paper=target_sd,
                   rel_pct=100 * (s["ARL"] / target - 1), ok=tol_ok(s["ARL"], target))
        if ch == "shewhart3" and p != "ISE":
            row["ARL0_exact"] = shewhart_exact(p)
            row["ARL0_exact_paper_limits"] = shewhart_exact(p, C.LIMITS_PAPER["shewhart3"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "p1_arl0.csv", index=False)
    return df


def part_tables24(reps):
    t2 = pd.read_csv(TGT / "table2_intercept.csv")
    t4 = pd.read_csv(TGT / "table4_variance.csv")
    pts = [("I", d) for d in (0.0, 0.1, 0.2, 0.4, 0.6, 1.0, 1.5, 2.0)] + \
          [("E", d) for d in (1.05, 1.2, 1.4, 1.6, 2.0, 3.0)]
    specs = [Spec("dcusum3", shift=Shift(dI=d) if p == "I" else Shift(dE=d)) for p, d in pts]
    rls = engine.run_many(specs, reps=reps)
    rows = []
    for (p, d), rl in zip(pts, rls):
        s = summarize(rl)
        t = t2 if p == "I" else t4
        tr = t.iloc[(t.delta - d).abs().argmin()]
        rows.append(dict(table="T2" if p == "I" else "T4", delta=d,
                         ARL_sim=s["ARL"], ARL_paper=tr.ARL, rel_pct=100 * (s["ARL"] / tr.ARL - 1),
                         SDRL_sim=s["SDRL"], SDRL_paper=tr.SDRL, MDRL_sim=s["MDRL"], MDRL_paper=tr.MDRL,
                         P05_sim=s["P05"], P05_paper=tr.P05, P95_sim=s["P95"], P95_paper=tr.P95,
                         ok=tol_ok(s["ARL"], tr.ARL)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "p1_tables24.csv", index=False)
    return df


def part_slope(reps):
    """(a) Chẩn đoán: nếu coi dịch độ dốc là dịch thuần b1 (cross_SI = 0), hệ số thang
    c_S ước lượng từ Table 3 không phải hằng số, tức mô hình đó sai.
    (b) Kiểm Table 3 với quy ước mặc định (dịch độ dốc trên x chưa mã hóa)."""
    t3 = pd.read_csv(TGT / "table3_slope.csv")
    u_grid = np.round(np.arange(0.05, 3.01, 0.05), 3)
    pure = Scale(c_S=1.0, cross_SI=0.0)
    rls = engine.run_many([Spec("dcusum3", shift=Shift(dS=u), scale=pure) for u in u_grid],
                          reps=reps // 4)
    arl_u = np.array([summarize(r)["ARL"] for r in rls])
    fit = t3[(t3.delta > 0) & (t3.ARL > 2.2)].copy()
    fit["u"] = np.interp(np.log(fit.ARL.values), np.log(arl_u)[::-1], u_grid[::-1])
    fit["c_S_naive"] = fit.u / fit.delta
    fit.to_csv(OUT / "p1_slope_naive_fit.csv", index=False)

    chk = t3[t3.delta.isin([0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5])]
    rls2 = engine.run_many([Spec("dcusum3", shift=Shift(dS=d)) for d in chk.delta], reps=reps)
    rows = []
    for (_, tr), rl in zip(chk.iterrows(), rls2):
        s = summarize(rl)
        rows.append(dict(delta=tr.delta, ARL_sim=s["ARL"], ARL_paper=tr.ARL,
                         rel_pct=100 * (s["ARL"] / tr.ARL - 1), SDRL_sim=s["SDRL"], SDRL_paper=tr.SDRL,
                         MDRL_sim=s["MDRL"], MDRL_paper=tr.MDRL, P95_sim=s["P95"], P95_paper=tr.P95,
                         ok=tol_ok(s["ARL"], tr.ARL)))
    chk_df = pd.DataFrame(rows)
    chk_df.to_csv(OUT / "p1_slope_check.csv", index=False)
    return fit, chk_df


def part_spot(reps):
    """Kiểm điểm: Table 5 (DCUSUM3, dịch đồng thời) và Table 6 (5 chart khi có dịch)."""
    t5 = pd.read_csv(TGT / "table5_joint.csv")
    t6 = pd.read_csv(TGT / "table6_7_compare.csv")
    cells5 = [(0.025, 0.025), (0.025, 0.325), (0.175, 0.175), (0.325, 0.025), (0.325, 0.325)]
    # thêm điểm dịch lớn để phân biệt phương sai tiệm cận / chính xác của EWMA, DEWMA
    pts6 = [("I", d) for d in (0.2, 0.6, 1.0, 2.0)] + [("S", d) for d in (0.025, 0.1, 0.2, 0.25)] + \
           [("E", d) for d in (1.2, 1.6, 2.0, 3.0)]
    specs, meta = [], []
    for dI, dS in cells5:
        specs.append(Spec("dcusum3", shift=Shift(dI=dI, dS=dS), scale=SCALE_TABLE5))
        r = t5[np.isclose(t5.deltaI, dI) & np.isclose(t5.deltaS, dS)].iloc[0]
        meta.append(("T5", "dcusum3", f"I={dI},S={dS}", r.ARL, r.SDRL))
    for ch in C.CHARTS:
        for p, d in pts6:
            sh = Shift(dI=d) if p == "I" else Shift(dS=d) if p == "S" else Shift(dE=d)
            specs.append(Spec(ch, shift=sh))
            r = t6[(t6.param == p) & np.isclose(t6.delta, d) & (t6.chart == ch)].iloc[0]
            meta.append(("T6", ch, f"{p}={d}", r.ARL, r.SDRL))
    rls = engine.run_many(specs, reps=reps)
    rows = []
    for (tab, ch, cell, arl, sdrl), rl in zip(meta, rls):
        s = summarize(rl)
        rows.append(dict(table=tab, chart=ch, cell=cell, ARL_sim=s["ARL"], ARL_paper=arl,
                         rel_pct=100 * (s["ARL"] / arl - 1), SDRL_sim=s["SDRL"], SDRL_paper=sdrl,
                         ok=tol_ok(s["ARL"], arl)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "p1_spot.csv", index=False)
    return df


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    reps = int(float(sys.argv[2])) if len(sys.argv) > 2 else 1_000_000
    pd.set_option("display.width", 220, "display.max_columns", 30)
    fmt = lambda df: df.round(3).to_string(index=False)
    t0 = time.time()
    if what in ("arl0", "all"):
        print("== ARL0 (reps=%d) ==" % reps)
        print(fmt(part_arl0(reps)))
    if what in ("tables24", "all"):
        print("\n== DCUSUM3: Table 2 và Table 4 ==")
        print(fmt(part_tables24(reps)))
    if what in ("slope", "all"):
        fit, chk = part_slope(reps)
        print("\n== Chẩn đoán: c_S nếu coi là dịch thuần b1 (không hằng số -> mô hình sai) ==")
        print(fmt(fit[["delta", "ARL", "u", "c_S_naive"]]))
        print("\n== Table 3 với quy ước dịch độ dốc trên x chưa mã hóa ==")
        print(fmt(chk))
    if what in ("spot", "all"):
        print("\n== Kiểm điểm Table 5 và Table 6 ==")
        print(fmt(part_spot(reps)))
    print("\nThời gian: %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
