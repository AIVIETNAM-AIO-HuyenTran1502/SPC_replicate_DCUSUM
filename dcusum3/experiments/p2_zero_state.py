"""Giai đoạn 2: zero-state của DCUSUM3 trên đủ lưới Table 2–5 (172 điểm).

Chạy: python -m dcusum3.experiments.p2_zero_state [reps]

Xuất results/p2_table{2,3,4,5}.csv (mô phỏng, paper, sai lệch, đạt/không) và in tóm tắt.
Dung sai: ARL lệch ≤ 2% hoặc ≤ 0.06; SDRL ≤ 3% hoặc ≤ 0.06;
phân vị và MDRL lệch ≤ max(1 profile, 3%).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dcusum3 import engine
from dcusum3.engine import Spec
from dcusum3.metrics import summarize
from dcusum3.sampler import Shift, SCALE_TABLE5, Scale

ROOT = Path(__file__).resolve().parents[1]
OUT, TGT = Path(os.environ.get("DCUSUM3_RESULTS", ROOT / "results")), ROOT / "targets"
OUT.mkdir(exist_ok=True)
QCOLS = ["MDRL", "P05", "P10", "P25", "P75", "P90", "P95"]


def ok_arl(s, p):
    return abs(s - p) <= max(0.02 * abs(p), 0.06)


def ok_sd(s, p):
    return abs(s - p) <= max(0.03 * abs(p), 0.06)


def ok_q(s, p):
    return abs(s - p) <= max(1.0, 0.03 * abs(p))


def run_table(name, tgt, make_shift, scale, reps, batch=16):
    rows = []
    recs = list(tgt.iterrows())
    for i in range(0, len(recs), batch):            # theo lô để giới hạn RAM
        part = recs[i:i + batch]
        specs = [Spec("dcusum3", shift=make_shift(r), scale=scale) for _, r in part]
        for (_, r), rl in zip(part, engine.run_many(specs, reps=reps)):
            s = summarize(rl)
            row = {k: r[k] for k in tgt.columns if k.startswith("delta")}
            row.update(ARL_sim=s["ARL"], ARL_paper=r.ARL, ARL_rel_pct=100 * (s["ARL"] / r.ARL - 1),
                       SE=s["SE"], SDRL_sim=s["SDRL"], SDRL_paper=r.SDRL)
            for q in QCOLS:
                row[f"{q}_sim"], row[f"{q}_paper"] = s[q], r[q]
            row["ok_ARL"] = ok_arl(s["ARL"], r.ARL)
            row["ok_SDRL"] = ok_sd(s["SDRL"], r.SDRL)
            row["ok_Q"] = all(ok_q(s[q], r[q]) for q in QCOLS)
            row["bad_Q"] = ";".join(f"{q}:{s[q]:g}/{r[q]:g}" for q in QCOLS if not ok_q(s[q], r[q]))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"p2_{name}.csv", index=False)
    return df


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    reps = int(float(sys.argv[1])) if len(sys.argv) > 1 else 1_000_000
    t0 = time.time()
    jobs = [
        ("table2", "table2_intercept.csv", lambda r: Shift(dI=r.delta), Scale()),
        ("table3", "table3_slope.csv", lambda r: Shift(dS=r.delta), Scale()),
        ("table4", "table4_variance.csv", lambda r: Shift(dE=r.delta), Scale()),
        ("table5", "table5_joint.csv", lambda r: Shift(dI=r.deltaI, dS=r.deltaS), SCALE_TABLE5),
    ]
    summary = []
    for name, f, mk, sc in jobs:
        df = run_table(name, pd.read_csv(TGT / f), mk, sc, reps)
        summary.append(dict(table=name, n=len(df), ARL_ok=int(df.ok_ARL.sum()), SDRL_ok=int(df.ok_SDRL.sum()),
                            Q_ok=int(df.ok_Q.sum()), max_abs_ARL_rel_pct=df.ARL_rel_pct.abs().max(),
                            median_abs_ARL_rel_pct=df.ARL_rel_pct.abs().median()))
        bad = df[~(df.ok_ARL & df.ok_SDRL & df.ok_Q)]
        print(f"\n== {name}: {len(df) - len(bad)}/{len(df)} điểm đạt cả ARL, SDRL, phân vị ==")
        if len(bad):
            cols = [c for c in df.columns if c.startswith("delta")] + \
                   ["ARL_sim", "ARL_paper", "ARL_rel_pct", "SDRL_sim", "SDRL_paper", "bad_Q"]
            print(bad[cols].round(3).to_string(index=False))
        print(f"   ({time.time() - t0:.0f} s)")
    sm = pd.DataFrame(summary)
    sm.to_csv(OUT / "p2_summary.csv", index=False)
    print("\n== Tóm tắt ==")
    print(sm.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
