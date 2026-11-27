"""Phân tích kết quả dựng ngược Figure 9 (sau p6_inverse).

Chạy: python -m dcusum3.experiments.p6_analyze

Đầu ra: results/p6_analysis.csv, results/p6_blocks.csv, results/p6_reconstruction.png
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dcusum3 import config as C
from dcusum3.experiments.p6_inverse import CH, SIG, VARIANTS, MU_E, MAIN_VARIANTS
from dcusum3.experiments.p5_application import PAPER

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("DCUSUM3_RESULTS", ROOT / "results"))
BLOCKS = ["I (IC)", "II (δI)", "III (δS)", "IV (δE)", "V (δI+δS)"]
NAMES = dict(shewhart3="Shewhart₃", ewma3="EWMA₃", cusum3="CUSUM₃", dewma3="DEWMA₃", dcusum3="DCUSUM₃")


def load(v):
    f = OUT / f"p6_inverse_{v}.csv"
    return pd.read_csv(f) if f.exists() else None


def analyze(v, df):
    res = df[[f"res_{c}" for c in CH]].abs().values            # đơn vị σ số hóa
    m = np.maximum(np.abs(df.zI), np.abs(df.zS)).values        # độ lớn vị trí (I và S không tách được)
    e = df.eE.values
    sig = df[[f"Zfit_{c}" for c in CH]].values > 1
    rows = []
    for b in range(5):
        sl = slice(25 * b, 25 * b + 25)
        rows.append(dict(variant=v, block=BLOCKS[b],
                         loc_mean=m[sl].mean(), loc_max=m[sl].max(), n_loc_gt4=int((m[sl] > 4).sum()),
                         eE_mean=e[sl].mean(), eE_max=e[sl].max(), n_eE_gt3=int((e[sl] > 3).sum()),
                         res_rms=float(np.sqrt((res[sl] ** 2).mean())), n_bad=int((res[sl].max(axis=1) > 5).sum()),
                         **{f"sig_{c}": int(sig[sl, j].sum()) for j, c in enumerate(CH)}))
    blk = pd.DataFrame(rows)
    # tín hiệu từ dữ liệu dựng lại so với bảng phát hiện
    match = sum(int(blk[f"sig_{c}"].iloc[b] == PAPER[c]["sig"][b]) for c in CH for b in range(5))
    worst = df.assign(maxres=res.max(axis=1)).nlargest(8, "maxres")[["profile", "maxres"] + [f"res_{c}" for c in CH]]
    return blk, match, worst


def expected_iid():
    """Kỳ vọng dưới thiết kế của paper (σ = 1, dịch 0,02): max(|zI|,|zS|) với zI, zS ~ N(0,1)."""
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((2, 200000))
    m = np.maximum(np.abs(a), np.abs(b))
    e = np.log(rng.standard_exponential(200000)) / math.sqrt(C.XI)
    return dict(loc_mean=m.mean(), p_loc_gt4=(m > 4).mean(), eE_mean=e.mean(), p_eE_gt3=(e > 3).mean())


def bound_test():
    """Kiểm tra cận gần như không cần mô hình, dùng trực tiếp số hóa Figure 9.

    Shewhart3 không có bộ nhớ => tại profile t: |zI|, |zS| ≤ Z_sh(t)·3,4131 (lấy cận rộng nhất, kể cả
    giới hạn in sai), eE ≤ Z_sh(t)·1,4506. Mỗi thành phần chuẩn hóa ở t−1 ≤ Z_c(t−1).
      CUSUM (thành phần p): Z(t) ≤ Z(t−1) + (x_max − k)/h          (reset chỉ làm nhỏ hơn)
      EWMA  (thành phần p): Z(t) ≤ (1−λ)·Z(t−1) + λ·x_max/(L·√(λ/(2−λ)))
    Cận dưới (chỉ khi KHÔNG reset): thành phần lớn nhất ở t−1 chỉ giảm được tối đa (x_max + k)/h.
    Thêm biên 3σ số hóa. Trả về các profile vi phạm."""
    dig = pd.read_csv(ROOT / "targets" / "fig9_digitized.csv")
    Z = {c: dig[dig.chart == c].sort_values("profile").value.clip(lower=0).values for c in CH}
    sg = dict(zip(CH, SIG))
    Lloc, LE = 3.4131, 1.4506
    cu = C.LIMITS["cusum3"]
    dc = C.LIMITS["dcusum3"]
    ew = C.LIMITS["ewma3"]
    f = math.sqrt(ew["lam"] / (2 - ew["lam"]))
    rows = []
    for t in range(1, 125):
        zsh = Z["shewhart3"][t] + 3 * sg["shewhart3"]
        xl, xe = zsh * Lloc, zsh * LE
        out = {"profile": t + 1, "Z_shewhart": Z["shewhart3"][t]}
        # CUSUM3: (k, h) theo tham số; h_E = 0,955 (bản sửa lỗi in) cho cận rộng hơn 0,995
        spec = {"cusum3": [(cu["k"], cu["I"], xl), (cu["k"], cu["E"], xe)],
                "dcusum3": [(dc["k1"], dc["I"][0], xl), (dc["k2"], dc["I"][1], xl),
                            (dc["k1"], dc["E"][0], xe), (dc["k2"], dc["E"][1], xe)]}
        for c, comps in spec.items():
            prev = Z[c][t - 1] + 3 * sg[c]
            ub = max(prev + max(x - k, 0) / h for k, h, x in comps)
            # cận dưới khi không reset: thành phần lớn nhất giảm tối đa (x + k)/h (lấy giảm lớn nhất có thể)
            lb = max(Z[c][t - 1] - 3 * sg[c] - max((x + k) / h for k, h, x in comps), 0)
            out[f"{c}_obs"], out[f"{c}_ub"], out[f"{c}_lb_noreset"] = Z[c][t], ub, lb
            out[f"{c}_viol_ub"] = Z[c][t] - 3 * sg[c] > ub
            out[f"{c}_viol_lb"] = Z[c][t] + 3 * sg[c] < lb
        prev = Z["ewma3"][t - 1] + 3 * sg["ewma3"]
        ub = (1 - ew["lam"]) * prev + ew["lam"] * max(xl / (ew["I"] * f), xe / (ew["E"] * f))
        out["ewma3_obs"], out["ewma3_ub"] = Z["ewma3"][t], ub
        out["ewma3_viol_ub"] = Z["ewma3"][t] - 3 * sg["ewma3"] > ub
        rows.append(out)
    return pd.DataFrame(rows)


def spike_ratio():
    """Đỉnh CUSUM3 nhảy từ gần 0: suy ra đầu vào x theo 2 giả thuyết (vị trí / phương sai),
    rồi dự báo DCUSUM3 và so với hình. Không phụ thuộc thuật toán dựng ngược."""
    d = pd.read_csv(ROOT / "targets" / "fig9_digitized.csv")
    Z = {c: d[d.chart == c].sort_values("profile").value.values for c in CH}
    cu, dc, sh = Z["cusum3"], Z["dcusum3"], Z["shewhart3"]
    L = C.LIMITS
    rows = []
    for t in range(1, 125):
        if cu[t] > 2 and cu[t - 1] < 1.2:
            xl = cu[t] * L["cusum3"]["I"] + L["cusum3"]["k"]
            xe = cu[t] * L["cusum3"]["E"] + L["cusum3"]["k"]
            dl = max((xl - L["dcusum3"]["k1"]) / L["dcusum3"]["I"][0], (xl - L["dcusum3"]["k2"]) / L["dcusum3"]["I"][1])
            de = max((xe - L["dcusum3"]["k1"]) / L["dcusum3"]["E"][0], (xe - L["dcusum3"]["k2"]) / L["dcusum3"]["E"][1])
            rows.append(dict(profile=t + 1, CUSUM_hinh=cu[t], DCUSUM_hinh=dc[t],
                             DCUSUM_du_bao_vi_tri=dl, DCUSUM_du_bao_phuong_sai=de,
                             x_vi_tri_sd=xl, eE_phuong_sai=xe, MSE_gap_lan=float(np.exp(xe * math.sqrt(C.XI))),
                             Shewhart_hinh=sh[t], Shewhart_E_neu_cung_du_lieu=xe / L["shewhart3"]["E"]))
    return pd.DataFrame(rows)


def plot_groups():
    """Hai bộ dữ liệu dựng ngược: A (Shewhart/EWMA/DEWMA) và B (CUSUM/DCUSUM, có reset)."""
    A, B = load("nhom_SED"), load("nhom_CU_reset")
    if A is None or B is None:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10})
    shade = ["#d6f5d6", "#d6eaf8", "#eeeeee", "#f0d9f5", "#f8dada"]
    fig, ax = plt.subplots(9, 1, figsize=(11, 18), sharex=True)
    t = A.profile.values
    for a in ax:
        for b in range(5):
            a.axvspan(25 * b + 0.5, 25 * b + 25.5, color=shade[b], lw=0)
    panels = [(A, "loc", "Bộ A: max(|zI|,|zS|)"), (A, "eE", "Bộ A: eE"),
              (A, "shewhart3", None), (A, "ewma3", None), (A, "dewma3", None),
              (B, "loc", "Bộ B: max(|zI|,|zS|)"), (B, "eE", "Bộ B: eE"),
              (B, "cusum3", None), (B, "dcusum3", None)]
    for a, (df, what, lab) in zip(ax, panels):
        if what == "loc":
            a.bar(t, np.maximum(np.abs(df.zI), np.abs(df.zS)), color="#1f4e8c", width=0.8)
            a.axhline(4, color="r", ls=":", lw=0.8); a.set_ylabel(lab)
        elif what == "eE":
            a.bar(t, df.eE, color="#8c1f6b", width=0.8)
            a.axhline(3, color="r", ls=":", lw=0.8); a.set_ylabel(lab)
        else:
            a.plot(t, df[f"Zobs_{what}"], "o", ms=3.2, mfc="none", color="k", label="số hóa Figure 9")
            a.plot(t, df[f"Zfit_{what}"], "-", color="#c2185b", lw=1.1, label="chart chạy trên dữ liệu dựng lại")
            a.axhline(1, color="r", ls="--", lw=0.7)
            a.set_ylabel(NAMES[what] + (" (bộ A)" if df is A else " (bộ B, reset)"))
    ax[2].legend(fontsize=8, loc="upper left")
    ax[0].set_title("Figure 9 chỉ khớp được bằng HAI bộ dữ liệu khác nhau: A cho Shewhart₃/EWMA₃/DEWMA₃, B (có reset) cho CUSUM₃/DCUSUM₃")
    ax[-1].set_xlabel("Profile"); ax[-1].set_xlim(0.5, 125.5)
    fig.tight_layout()
    fig.savefig(OUT / "p6_two_datasets.png", dpi=140)


def plot(best, df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10})
    fig, ax = plt.subplots(7, 1, figsize=(11, 15), sharex=True,
                           gridspec_kw=dict(height_ratios=[1.3, 1.0, 1, 1, 1, 1, 1]))
    t = df.profile.values
    shade = ["#d6f5d6", "#d6eaf8", "#eeeeee", "#f0d9f5", "#f8dada"]
    for a in ax:
        for b in range(5):
            a.axvspan(25 * b + 0.5, 25 * b + 25.5, color=shade[b], lw=0)
    m = np.maximum(np.abs(df.zI), np.abs(df.zS))
    ax[0].bar(t, m, color="#1f4e8c", width=0.8)
    ax[0].axhline(4, color="r", ls=":", lw=0.8)
    ax[0].set_ylabel("max(|zI|,|zS|)\n(sd)")
    ax[0].set_title(f"Dữ liệu dựng ngược từ Figure 9 (biến thể: {best}). Thiết kế của paper: zI, zS ~ N(0,04; 1), tức gần như không vượt 4")
    ax[1].bar(t, df.eE, color="#8c1f6b", width=0.8)
    ax[1].axhline(3, color="r", ls=":", lw=0.8)
    ax[1].set_ylabel("eE (ln MSE\nchuẩn hóa)")
    for j, c in enumerate(CH):
        a = ax[2 + j]
        a.plot(t, df[f"Zobs_{c}"], "o", ms=3.2, mfc="none", color="k", label="số hóa từ Figure 9")
        a.plot(t, df[f"Zfit_{c}"], "-", color="#c2185b", lw=1.1, label="chạy lại chart trên dữ liệu dựng lại")
        a.axhline(1, color="r", ls="--", lw=0.7)
        a.set_ylabel(NAMES[c])
        if j == 0:
            a.legend(fontsize=8, loc="upper left")
    ax[-1].set_xlabel("Profile")
    ax[-1].set_xlim(0.5, 125.5)
    fig.tight_layout()
    fig.savefig(OUT / "p6_reconstruction.png", dpi=150)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    exp = expected_iid()
    print("Kỳ vọng theo thiết kế paper: TB max(|zI|,|zS|) = %.2f; P(>4) = %.1e/profile; TB eE = %.2f; P(eE>3) = %.1e"
          % (exp["loc_mean"], exp["p_loc_gt4"], exp["eE_mean"], exp["p_eE_gt3"]))
    allblk, summ = [], []
    for v in VARIANTS:
        df = load(v)
        if df is None:
            continue
        blk, match, worst = analyze(v, df)
        allblk.append(blk)
        res = df[[f"res_{c}" for c in CH]].abs().values
        used = [j for j, c in enumerate(CH) if c in VARIANTS[v].get("use", CH)]
        summ.append(dict(variant=v, rms_res=float(np.sqrt((res ** 2).mean())),
                         rms_used=float(np.sqrt((res[:, used] ** 2).mean())),
                         n_profile_used_gt5=int((res[:, used].max(axis=1) > 5).sum()),
                         median_res=float(np.median(res)), n_profile_res_gt5=int((res.max(axis=1) > 5).sum()),
                         signals_match_table=f"{match}/25",
                         n_loc_gt4=int((np.maximum(np.abs(df.zI), np.abs(df.zS)) > 4).sum()),
                         n_eE_gt3=int((df.eE > 3).sum()),
                         loc_max=float(np.maximum(np.abs(df.zI), np.abs(df.zS)).max()), eE_max=float(df.eE.max())))
        print(f"\n== {v} ==")
        print(blk.drop(columns="variant").round(2).to_string(index=False))
        print("  Profile khớp kém nhất (phần dư, đơn vị σ số hóa):")
        print(worst.round(1).to_string(index=False))
    s = pd.DataFrame(summ)
    print("\n== Tổng hợp ==")
    print(s.round(2).to_string(index=False))
    s.to_csv(OUT / "p6_analysis.csv", index=False)
    pd.concat(allblk).to_csv(OUT / "p6_blocks.csv", index=False)
    bt = bound_test()
    bt.to_csv(OUT / "p6_bound_test.csv", index=False)
    print("\n== Kiểm tra cận (không phụ thuộc thuật toán dựng ngược) ==")
    for c in ("ewma3", "cusum3", "dcusum3"):
        v_ub = bt[bt[f"{c}_viol_ub"]]
        msg = f"  {NAMES[c]}: vượt cận trên ở {len(v_ub)} profile"
        if len(v_ub):
            msg += ": " + ", ".join(f"#{r.profile} (hình {r[f'{c}_obs']:.1f} > tối đa {r[f'{c}_ub']:.1f})"
                                    for _, r in v_ub.iterrows())
        print(msg)
        if f"{c}_viol_lb" in bt:
            v_lb = bt[bt[f"{c}_viol_lb"]]
            print(f"     dưới cận dưới khi không reset ở {len(v_lb)} profile: " + ", ".join(
                f"#{r.profile} ({r[f'{c}_obs']:.1f} < {r[f'{c}_lb_noreset']:.1f})" for _, r in v_lb.iterrows()))
    sr = spike_ratio()
    sr.to_csv(OUT / "p6_spike_ratio.csv", index=False)
    print("\n== Đỉnh CUSUM3/DCUSUM3: vị trí hay phương sai? ==")
    print(sr.round(2).to_string(index=False))
    best = s[s.variant.isin(MAIN_VARIANTS)].sort_values("rms_res").variant.iloc[0]
    plot(best, load(best))
    plot_groups()
    print(f"\nBiến thể khớp nhất: {best}. Hình: results/p6_reconstruction.png")


if __name__ == "__main__":
    main()
