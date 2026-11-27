"""Giai đoạn 4: steady-state CED (Figure 4–7).

Chạy: python -m dcusum3.experiments.p4_steady [reps]

1) Hiệu chỉnh DEWMA3 "bản hình": giới hạn tiệm cận, nhân hệ số f để ARL0 = 200
   (Figure 4–7 dùng bản này, khác bản giới hạn chính xác của Table 6).
2) CED(τ) cho 4 chart × 80 ô (15 + 15 + 15 + 35), τ ∈ TAUS     -> results/p4_ced.csv
3) So với giá trị đọc bằng mắt trên hình (targets/fig4_7_digitized.csv) -> results/p4_check.csv
4) Chart thắng (CED nhỏ nhất) ở mỗi ô, tại τ = 1 và τ = 50         -> results/p4_winners.csv
5) Vẽ lại Figure 4–7                                              -> results/p4_figure{4..7}.png
"""
import json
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
from dcusum3.sampler import Shift, Scale, SCALE_TABLE5

ROOT = Path(__file__).resolve().parents[1]
OUT, TGT = Path(os.environ.get("DCUSUM3_RESULTS", ROOT / "results")), ROOT / "targets"
OUT.mkdir(exist_ok=True)
CHARTS4 = ["ewma3", "cusum3", "dewma3", "dcusum3"]
TAUS = [1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50]
GRID = {
    4: [Shift(dI=d) for d in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0)],
    5: [Shift(dS=d) for d in (0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25,
                               0.3, 0.35, 0.4, 0.45, 0.5)],
    6: [Shift(dE=d) for d in (1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.4, 3.8, 4.2, 4.6, 5.0)],
    7: [Shift(dI=a, dS=b) for a in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5) for b in (0.025, 0.05, 0.1, 0.15, 0.2)],
}
SCALE_FIG = {4: Scale(), 5: Scale(), 6: Scale(), 7: SCALE_TABLE5}   # Figure 7 dùng x đã mã hóa, như Table 5


def dewma_fig_kw(f):
    base = C.LIMITS["dewma3"]
    lim = {**base, "I": base["I"] * f, "S": base["S"] * f, "E": base["E"] * f}
    return (("exact_var", False), ("lim", lim))


def calibrate_dewma_fig(reps, target=200.0):
    """Chia đôi hệ số f (số ngẫu nhiên chung) để ARL0 tổng của DEWMA3 tiệm cận = target."""
    cache = OUT / "p4_dewma_fig_calib.json"
    if cache.exists():
        return json.loads(cache.read_text())["f"]
    lo, hi = 0.97, 1.0
    for _ in range(8):
        mid = (lo + hi) / 2
        a = summarize(engine.run(Spec("dewma3", chart_kw=dewma_fig_kw(mid)), reps=reps))["ARL"]
        print(f"   f = {mid:.5f}: ARL0 = {a:.2f}", flush=True)
        lo, hi = (mid, hi) if a < target else (lo, mid)
    f = (lo + hi) / 2
    a = summarize(engine.run(Spec("dewma3", chart_kw=dewma_fig_kw(f)), reps=reps))
    cache.write_text(json.dumps({"f": f, "ARL0": a["ARL"], "SE": a["SE"], "reps": reps}))
    return f


def spec_for(fig, sh, ch, tau, f):
    kw = dewma_fig_kw(f) if ch == "dewma3" else ()
    return Spec(ch, shift=sh, scale=SCALE_FIG[fig], tau=tau, chart_kw=kw)


def simulate(reps, f, batch=208):
    keys = [(fig, sh, ch, tau) for fig, shs in GRID.items() for sh in shs for ch in CHARTS4 for tau in TAUS]
    rows, t0 = [], time.time()
    for i in range(0, len(keys), batch):
        part = keys[i:i + batch]
        rls = engine.run_many([spec_for(*k, f) for k in part], reps=reps, chunks=6)
        for (fig, sh, ch, tau), rl in zip(part, rls):
            s = summarize(rl, tau)
            rows.append(dict(fig=fig, dI=sh.dI, dS=sh.dS, dE=sh.dE, chart=ch, tau=tau,
                             CED=s["ARL"], SE=s["SE"], n=s["n"]))
        print(f"   {min(i + batch, len(keys))}/{len(keys)} ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "p4_ced.csv", index=False)
    return df


def check_digitized(df):
    tg = pd.read_csv(TGT / "fig4_7_digitized.csv")
    m = tg.merge(df, on=["fig", "dI", "dS", "dE", "chart", "tau"], how="left")
    m["rel_pct"] = 100 * (m.CED / m.CED_approx - 1)
    m["ok_5pct"] = m.rel_pct.abs() <= 5      # dung sai rộng vì giá trị đích đọc bằng mắt
    m.to_csv(OUT / "p4_check.csv", index=False)
    return m


def winners(df):
    rows = []
    for (fig, dI, dS, dE), d in df.groupby(["fig", "dI", "dS", "dE"]):
        for tau in (1, 50):
            dd = d[d.tau == tau].set_index("chart").CED
            rows.append(dict(fig=fig, dI=dI, dS=dS, dE=dE, tau=tau, winner=dd.idxmin(),
                             **{f"CED_{c}": dd[c] for c in CHARTS4}))
    w = pd.DataFrame(rows)
    w.to_csv(OUT / "p4_winners.csv", index=False)
    return w


def plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tg = pd.read_csv(TGT / "fig4_7_digitized.csv")
    sty = dict(ewma3=("#1b9e77", ":"), cusum3=("#d95f02", "--"), dewma3=("#7570b3", "-."), dcusum3=("#e7298a", "-"))
    names = dict(ewma3="EWMA₃", cusum3="CUSUM₃", dewma3="DEWMA₃ (giới hạn tiệm cận)", dcusum3="DCUSUM₃")
    for fig, shs in GRID.items():
        ncol = 5 if fig == 7 else 3
        nrow = int(np.ceil(len(shs) / ncol))
        f_, ax = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.8 * nrow), squeeze=False)
        for k, sh in enumerate(shs):
            a = ax[k // ncol, k % ncol]
            d = df[(df.fig == fig) & np.isclose(df.dI, sh.dI) & np.isclose(df.dS, sh.dS) & np.isclose(df.dE, sh.dE)]
            for ch in CHARTS4:
                dd = d[d.chart == ch].sort_values("tau")
                a.plot(dd.tau, dd.CED, sty[ch][1], color=sty[ch][0], lw=1.6, label=names[ch])
                t = tg[(tg.fig == fig) & np.isclose(tg.dI, sh.dI) & np.isclose(tg.dS, sh.dS)
                       & np.isclose(tg.dE, sh.dE) & (tg.chart == ch)]
                a.plot(t.tau, t.CED_approx, "o", mfc="none", color=sty[ch][0], ms=6)
            lab = {4: f"δI = {sh.dI:g}", 5: f"δS = {sh.dS:g}", 6: f"δE = {sh.dE:g}",
                   7: f"δI = {sh.dI:g}, δS = {sh.dS:g}"}[fig]
            a.set_title(lab, fontsize=9)
            a.tick_params(labelsize=7)
            a.grid(alpha=.3)
        for k in range(len(shs), nrow * ncol):
            ax[k // ncol, k % ncol].axis("off")
        ax[0, 0].legend(fontsize=7)
        f_.suptitle(f"Figure {fig} tái tạo: CED theo τ (đường) – vòng tròn: giá trị đọc từ hình gốc", fontsize=11)
        f_.tight_layout(rect=(0, 0, 1, 0.97))
        f_.savefig(OUT / f"p4_figure{fig}.png", dpi=110)
        plt.close(f_)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if "--plot-only" in sys.argv:          # vẽ lại từ results/p4_ced.csv, không mô phỏng
        plot(pd.read_csv(OUT / "p4_ced.csv"))
        return
    pd.set_option("display.width", 220, "display.max_columns", 30)
    reps = int(float(sys.argv[1])) if len(sys.argv) > 1 else 100_000
    t0 = time.time()
    print("== Hiệu chỉnh DEWMA3 bản hình (giới hạn tiệm cận, ARL0 = 200) ==", flush=True)
    f = calibrate_dewma_fig(1_000_000)
    print(f"   f = {f:.5f}  (L_I, L_S, L_E = {[round(C.LIMITS['dewma3'][p] * f, 4) for p in 'ISE']})")
    print(f"\n== CED(τ): 4 chart × 80 ô × {len(TAUS)} giá trị τ, {reps} lần lặp ==", flush=True)
    df = simulate(reps, f)

    m = check_digitized(df)
    print(f"\n== So với giá trị đọc từ hình: {m.ok_5pct.sum()}/{len(m)} điểm lệch ≤ 5% ==")
    print(m[["fig", "dI", "dS", "dE", "chart", "tau", "CED_approx", "CED", "rel_pct"]].round(2).to_string(index=False))

    w = winners(df)
    print("\n== Chart có CED nhỏ nhất ở mỗi ô ==")
    for fig in GRID:
        for tau in (1, 50):
            ww = w[(w.fig == fig) & (w.tau == tau)]
            cnt = ww.winner.value_counts().to_dict()
            print(f"  Figure {fig}, τ = {tau:2d}: {cnt}")
    for fig, col in ((4, "dI"), (5, "dS"), (6, "dE")):
        ww = w[(w.fig == fig) & (w.tau == 50)]
        print(f"  Figure {fig} τ=50 theo {col}: " + ", ".join(f"{r[col]:g}:{r.winner}" for _, r in ww.iterrows()))
    ww = w[(w.fig == 7) & (w.tau == 50)].pivot(index="dI", columns="dS", values="winner")
    print("  Figure 7 τ=50:\n" + ww.to_string())

    plot(df)
    print(f"\nĐã lưu results/p4_figure4..7.png. Tổng thời gian: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
