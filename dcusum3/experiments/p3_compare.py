"""Giai đoạn 3: so sánh zero-state 5 chart (Table 6–7, Figure 3).

Chạy: python -m dcusum3.experiments.p3_compare [reps] [--no-sim]

1) Mô phỏng ARL, SDRL cho 5 chart × 3 tham số × 11 mức δ  -> results/p3_arl_sdrl.csv
2) Tính EQL, RARL, PCI, RMI theo nhiều cách định nghĩa, áp lên CHÍNH số ARL của paper,
   để xác định cách paper đã dùng                          -> results/p3_metric_variants.csv
3) Tính các thước đo từ ARL mô phỏng theo cách đã xác định  -> results/p3_summary.csv
4) Vẽ lại Figure 3                                          -> results/p3_figure3.png
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dcusum3 import config as C
from dcusum3 import engine
from dcusum3.engine import Spec
from dcusum3.metrics import summarize
from dcusum3.sampler import Shift

ROOT = Path(__file__).resolve().parents[1]
OUT, TGT = Path(os.environ.get("DCUSUM3_RESULTS", ROOT / "results")), ROOT / "targets"
OUT.mkdir(exist_ok=True)
PARAMS = ["I", "S", "E"]
IC_DELTA = {"I": 0.0, "S": 0.0, "E": 1.0}


def shift_of(p, d):
    return Shift(dI=d) if p == "I" else Shift(dS=d) if p == "S" else Shift(dE=d)


def simulate(reps, batch=16):
    t6 = pd.read_csv(TGT / "table6_7_compare.csv")
    keys = list(t6[["param", "delta", "chart"]].itertuples(index=False, name=None))
    rows = []
    for i in range(0, len(keys), batch):
        part = keys[i:i + batch]
        rls = engine.run_many([Spec(ch, shift=shift_of(p, d)) for p, d, ch in part], reps=reps)
        for (p, d, ch), rl in zip(part, rls):
            s = summarize(rl)
            rows.append(dict(param=p, delta=d, chart=ch, ARL_sim=s["ARL"], SE=s["SE"], SDRL_sim=s["SDRL"]))
        print(f"  {min(i + batch, len(keys))}/{len(keys)}", flush=True)
    sim = pd.DataFrame(rows).merge(t6, on=["param", "delta", "chart"])
    sim = sim.rename(columns={"ARL": "ARL_paper", "SDRL": "SDRL_paper"})
    sim["ARL_rel_pct"] = 100 * (sim.ARL_sim / sim.ARL_paper - 1)
    sim["SDRL_rel_pct"] = 100 * (sim.SDRL_sim / sim.SDRL_paper - 1)
    # Table 6–7 in 1 chữ số thập phân: đạt nếu lệch ≤ 2% hoặc ≤ 0.06 (ARL), ≤ 3% hoặc ≤ 0.06 (SDRL)
    sim["ok_ARL"] = (sim.ARL_sim - sim.ARL_paper).abs() <= np.maximum(0.02 * sim.ARL_paper, 0.06)
    sim["ok_SDRL"] = (sim.SDRL_sim - sim.SDRL_paper).abs() <= np.maximum(0.03 * sim.SDRL_paper, 0.06)
    sim.to_csv(OUT / "p3_arl_sdrl.csv", index=False)
    return sim


# ---------- thước đo tổng hợp ----------

def metrics(arl: pd.DataFrame, p: str, incl_ic_rarl: bool, incl_ic_rmi: bool, rmi_kind: str):
    """arl: bảng delta × chart (ARL) của một tham số. Trả về dict chart -> (EQL, RARL, PCI, RMI)."""
    ic = IC_DELTA[p]
    sh = arl[arl.index != ic]
    eql = (sh.index.values[:, None] ** 2 * sh).mean(axis=0)       # (1/m) Σ δ² ARL, δ ≠ IC
    bench = eql.idxmin()
    a_r = arl if incl_ic_rarl else sh
    rarl = (a_r.div(a_r[bench], axis=0)).mean(axis=0)
    pci = eql / eql[bench]
    a_m = arl if incl_ic_rmi else sh
    rel = a_m.sub(a_m.min(axis=1), axis=0).div(a_m.min(axis=1), axis=0)
    rmi = rel.mean(axis=0) if rmi_kind == "mean" else rel.sum(axis=0)
    return pd.DataFrame(dict(EQL=eql, RARL=rarl, PCI=pci, RMI=rmi)), bench


VARIANTS = [(r, m, k) for r in (False, True) for m in (False, True) for k in ("mean", "sum")]


def identify_definitions():
    """Áp mọi biến thể định nghĩa lên ARL của paper (Table 6), so với hàng EQL/RARL/PCI/RMI in sẵn."""
    t6 = pd.read_csv(TGT / "table6_7_compare.csv")
    printed = pd.read_csv(TGT / "table6_summary.csv").set_index(["param", "metric"])
    rows = []
    for p in PARAMS:
        arl = t6[t6.param == p].pivot(index="delta", columns="chart", values="ARL")[C.CHARTS]
        for inc_r, inc_m, kind in VARIANTS:
            m, bench = metrics(arl, p, inc_r, inc_m, kind)
            for met in ("EQL", "RARL", "PCI", "RMI"):
                pr = printed.loc[(p, met)][C.CHARTS].astype(float)
                err = (m[met] - pr).abs()
                rows.append(dict(param=p, metric=met, rarl_incl_ic=inc_r, rmi_incl_ic=inc_m, rmi_kind=kind,
                                 bench=bench, max_abs_err=err.max(),
                                 values=" ".join(f"{v:.2f}" for v in m[met]),
                                 printed=" ".join(f"{v:.2f}" for v in pr)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "p3_metric_variants.csv", index=False)
    return df


def summary_from(arl_long: pd.DataFrame, col: str, inc_r, inc_m, kind):
    out = []
    for p in PARAMS:
        arl = arl_long[arl_long.param == p].pivot(index="delta", columns="chart", values=col)[C.CHARTS]
        m, bench = metrics(arl, p, inc_r, inc_m, kind)
        m["param"], m["bench"] = p, bench
        out.append(m.reset_index().rename(columns={"index": "chart"}))
    return pd.concat(out, ignore_index=True)


def figure3(sim: pd.DataFrame, summ: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(shewhart3="#1f77b4", ewma3="#ff7f0e", cusum3="#2ca02c", dewma3="#9467bd", dcusum3="#d62728")
    names = dict(shewhart3="Shewhart₃", ewma3="EWMA₃", cusum3="CUSUM₃", dewma3="DEWMA₃", dcusum3="DCUSUM₃")
    titles = dict(I="Intercept (δ_I)", S="Slope (δ_S)", E="Phương sai (δ_E)")
    fig, ax = plt.subplots(3, 3, figsize=(15, 12))
    for j, p in enumerate(PARAMS):
        d = sim[sim.param == p]
        a = ax[0, j]
        for ch in C.CHARTS:
            dd = d[d.chart == ch].sort_values("delta")
            a.plot(dd.delta, dd.ARL_sim, "-o", ms=3, color=colors[ch], label=names[ch])
            a.plot(dd.delta, dd.ARL_paper, "x", ms=5, color=colors[ch], alpha=.7)
        a.set_yscale("log"); a.set_title(f"ARL – {titles[p]}  (đường: tái tạo, ×: paper)")
        a.set_xlabel(titles[p]); a.grid(alpha=.3)
        if j == 0:
            a.legend(fontsize=8)
        s = summ[summ.param == p].set_index("chart").loc[C.CHARTS]
        pr = pd.read_csv(TGT / "table6_summary.csv").set_index(["param", "metric"])
        for i, met in ((1, "EQL"), (2, "RMI")):
            a = ax[i, j]
            x = np.arange(len(C.CHARTS))
            a.bar(x - .2, s[met], .4, color=[colors[c] for c in C.CHARTS], label="tái tạo")
            a.bar(x + .2, pr.loc[(p, met)][C.CHARTS].astype(float), .4, color=[colors[c] for c in C.CHARTS],
                  alpha=.4, hatch="//", label="paper")
            a.set_xticks(x, [names[c] for c in C.CHARTS], fontsize=8)
            a.set_title(f"{met} – {titles[p]}  (đặc: tái tạo, gạch: paper)")
            a.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 60)
    reps = int(float(sys.argv[1])) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else 1_000_000
    t0 = time.time()

    print("== Xác định định nghĩa thước đo từ số ARL của paper ==")
    v = identify_definitions()
    # tổng sai số theo biến thể (bỏ EQL, PCI vì không phụ thuộc biến thể)
    score = v[v.metric.isin(["RARL", "RMI"])].groupby(["rarl_incl_ic", "rmi_incl_ic", "rmi_kind"]).max_abs_err.max()
    print(score.round(3).to_string())
    best = score.idxmin()
    print("Biến thể khớp nhất:", dict(zip(["rarl_incl_ic", "rmi_incl_ic", "rmi_kind"], best)))
    sel = v[(v.rarl_incl_ic == best[0]) & (v.rmi_incl_ic == best[1]) & (v.rmi_kind == best[2])]
    print(sel[["param", "metric", "bench", "max_abs_err", "values", "printed"]].round(3).to_string(index=False))

    if "--no-sim" in sys.argv:
        return
    print("\n== Mô phỏng 5 chart × 3 tham số × 11 mức δ ==")
    sim = simulate(reps)
    bad = sim[~(sim.ok_ARL & sim.ok_SDRL)]
    print(f"Đạt ARL: {sim.ok_ARL.sum()}/{len(sim)}, đạt SDRL: {sim.ok_SDRL.sum()}/{len(sim)}")
    for ch, d in sim.groupby("chart", sort=False):
        print(f"  {ch:9s} ARL {d.ok_ARL.sum()}/{len(d)} (max|lệch| {d.ARL_rel_pct.abs().max():.1f}%),"
              f" SDRL {d.ok_SDRL.sum()}/{len(d)} (max|lệch| {d.SDRL_rel_pct.abs().max():.1f}%)")
    if len(bad):
        print(bad[["param", "delta", "chart", "ARL_sim", "ARL_paper", "ARL_rel_pct", "SDRL_sim", "SDRL_paper"]]
              .round(2).to_string(index=False))

    summ = summary_from(sim, "ARL_sim", *best)
    paper_recalc = summary_from(sim, "ARL_paper", *best)
    pr = pd.read_csv(TGT / "table6_summary.csv")
    rows = []
    for _, r in summ.iterrows():
        q = paper_recalc[(paper_recalc.param == r.param) & (paper_recalc.chart == r.chart)].iloc[0]
        for met in ("EQL", "RARL", "PCI", "RMI"):
            printed = float(pr[(pr.param == r.param) & (pr.metric == met)][r.chart].iloc[0])
            rows.append(dict(param=r.param, chart=r.chart, metric=met, sim=r[met],
                             paper_printed=printed, paper_recalc=q[met], bench_sim=r.bench))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "p3_summary.csv", index=False)
    print("\n== Thước đo tổng hợp: tái tạo / paper in / tính lại từ ARL của paper ==")
    wide = out.assign(v=out.apply(lambda r: f"{r.sim:.2f} / {r.paper_printed:.2f} / {r.paper_recalc:.2f}", axis=1))
    print(wide.pivot(index=["param", "metric"], columns="chart", values="v")[C.CHARTS].to_string())

    print("\n== Xếp hạng theo EQL (tái tạo) ==")
    for p in PARAMS:
        d = out[(out.param == p) & (out.metric == "EQL")].sort_values("sim")
        print(f"  {p}: " + " < ".join(f"{c}({v:.2f})" for c, v in zip(d.chart, d.sim)))

    figure3(sim, summ, OUT / "p3_figure3.png")
    print(f"\nĐã lưu hình results/p3_figure3.png. Thời gian: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
