"""Cách 3: làm lại thí nghiệm ứng dụng (Mục 5) một cách công bằng.

Chạy: python -m dcusum3.experiments.p7_fair [R]

Thiết kế giữ cấu trúc của paper: 125 profile, 5 khối × 25
(I: IC; II: δI; III: δS; IV: δE; V: δI + δS), nhưng dùng các mức dịch phát hiện được, chọn theo ARL
của DCUSUM3 ở Table 2–4. Năm chart chạy trên CÙNG dữ liệu, nên so sánh được từng cặp.

Chế độ chạy:
  lien_tuc   chạy liên tục qua các khối, không reset (như paper)
  reset      reset chart sau mỗi tín hiệu
  moi_khoi   khởi động lại chart ở đầu mỗi khối (bỏ trạng thái mang sang), không reset sau tín hiệu
Thước đo (mỗi khối II–V): xác suất phát hiện trong khối, độ trễ đến tín hiệu đầu tiên
(không phát hiện tính là 26, tức bị cắt), số tín hiệu, AR như paper, và xác suất mỗi chart phát hiện
sớm nhất (tính cả hòa).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dcusum3 import config as C
from dcusum3 import charts
from dcusum3.experiments.p6_hypotheses import gen

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("DCUSUM3_RESULTS", ROOT / "results"))
OUT.mkdir(exist_ok=True)
CH = C.CHARTS + ["dewma3_hinh"]        # thêm DEWMA3 bản giới hạn tiệm cận (bản dùng trong Figure 4–7)
NAMES = dict(shewhart3="Shewhart₃", ewma3="EWMA₃", cusum3="CUSUM₃", dewma3="DEWMA₃ (Table 6)",
             dcusum3="DCUSUM₃", dewma3_hinh="DEWMA₃ (giới hạn tiệm cận)")
# hai tập đối thủ: DEWMA3 bản Table 6 (giới hạn chính xác) hoặc bản tiệm cận
SETS = {"DEWMA bản Table 6": [c for c in CH if c != "dewma3_hinh"],
        "DEWMA bản tiệm cận": [c for c in CH if c != "dewma3"]}


def make_chart(c, R):
    if c == "dewma3_hinh":
        base = C.LIMITS["dewma3"]
        f = 0.98705
        return charts.make("dewma3", R, exact_var=False,
                           lim={**base, "I": base["I"] * f, "S": base["S"] * f, "E": base["E"] * f})
    return charts.make(c, R)
BLOCKS = ["II (δI)", "III (δS)", "IV (δE)", "V (δI+δS)"]

SCENARIOS = {
    "nho (ARL≈45)": dict(dI=0.2, dS=0.04, dE=1.15),
    "vua (ARL≈18)": dict(dI=0.4, dS=0.075, dE=1.3),
    "lon (ARL≈6)": dict(dI=0.75, dS=0.15, dE=1.6),
    "2% tuong doi": dict(dI=0.26, dS=0.04, dE=1.02),
}
MODES = ["lien_tuc", "reset", "moi_khoi"]


def run(data, mode):
    R = data.shape[2]
    sig = {}
    for c in CH:
        ch = make_chart(c, R)
        s = np.zeros((R, 125), bool)
        for t in range(125):
            if mode == "moi_khoi" and t % 25 == 0 and t > 0:
                ch = make_chart(c, R)                      # khởi động lại ở đầu khối
            ch.step(data[0, t], data[1, t], data[2, t])
            s[:, t] = ch.zstat() > 1
            if mode == "reset":
                ch.reset(s[:, t])
        sig[c] = s
    return sig


def summarize(sig):
    rows, first = [], {}
    for c, s in sig.items():
        sb = s.reshape(s.shape[0], 5, 25)
        det = sb.any(axis=2)
        delay = np.where(det, sb.argmax(axis=2) + 1, 26)            # profile thứ mấy trong khối
        first[c] = delay
        n = sb.sum(axis=2)
        ar = ((25 - n[:, [0]]) + n[:, 1:]) / 50
        for j, b in enumerate(BLOCKS):
            k = j + 1
            rows.append(dict(chart=c, block=b, P_detect=det[:, k].mean(), P_at_profile1=(delay[:, k] == 1).mean(),
                             delay_mean=delay[:, k].mean(), delay_median=float(np.median(delay[:, k])),
                             n_signals=n[:, k].mean(), AR=ar[:, j].mean(), FP_blockI=n[:, 0].mean()))
    df = pd.DataFrame(rows)
    pair, win = [], []
    for setname, cs in SETS.items():
        D = np.stack([first[c] for c in cs])
        best = D.min(axis=0)
        for i, c in enumerate(cs):
            for j, b in enumerate(BLOCKS):
                k = j + 1
                win.append(dict(set=setname, chart=c, block=b,
                                P_first=float(((D[i, :, k] == best[:, k]) & (best[:, k] < 26)).mean())))
        idx = cs.index("dcusum3")
        for j, b in enumerate(BLOCKS):
            k = j + 1
            others = {c: D[i, :, k].mean() for i, c in enumerate(cs) if c != "dcusum3"}
            rival = min(others, key=others.get)
            diff = D[idx, :, k] - D[cs.index(rival), :, k]          # < 0: DCUSUM3 sớm hơn
            rng = np.random.default_rng(0)
            boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(400)]
            pair.append(dict(set=setname, block=b, rival=rival, diff_mean=diff.mean(),
                             ci_lo=np.quantile(boots, 0.025), ci_hi=np.quantile(boots, 0.975),
                             P_dc_earlier=(diff < 0).mean(), P_dc_later=(diff > 0).mean()))
    w = pd.DataFrame(win)
    df = df.merge(w[w.set == "DEWMA bản Table 6"].drop(columns="set"), on=["chart", "block"], how="left")
    return df, pd.DataFrame(pair)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    R = int(float(sys.argv[1])) if len(sys.argv) > 1 else 5000
    t0 = time.time()
    allrows, allpairs = [], []
    for si, (sn, h) in enumerate(SCENARIOS.items()):
        data = gen(np.random.default_rng(500 + si), R, dict(h, slope="uncoded"))
        for mode in MODES:
            df, pair = summarize(run(data, mode))
            df.insert(0, "mode", mode); df.insert(0, "scenario", sn)
            pair.insert(0, "mode", mode); pair.insert(0, "scenario", sn)
            allrows.append(df); allpairs.append(pair)
        print(f"  {sn} xong ({time.time() - t0:.0f} s)", flush=True)
    res = pd.concat(allrows, ignore_index=True)
    pairs = pd.concat(allpairs, ignore_index=True)
    res.to_csv(OUT / "p7_fair.csv", index=False)
    pairs.to_csv(OUT / "p7_fair_pairs.csv", index=False)

    for sn in SCENARIOS:
        for mode in MODES:
            d = res[(res.scenario == sn) & (res["mode"] == mode)]
            print(f"\n== {sn} | {mode} ==  (độ trễ TB đến tín hiệu đầu tiên trong khối; 26 = không phát hiện)")
            piv = d.pivot(index="block", columns="chart", values="delay_mean")[CH].loc[BLOCKS]
            piv["nhanh nhất"] = piv.idxmin(axis=1).map(NAMES)
            print(piv.round(2).to_string())
            piv = d.pivot(index="block", columns="chart", values="P_first")[SETS["DEWMA bản Table 6"]].loc[BLOCKS]
            print("   P(phát hiện sớm nhất, kể cả hòa):")
            print(piv.round(2).to_string())
    print("\n== DCUSUM3 so với đối thủ nhanh nhất (hiệu độ trễ TB, < 0 là DCUSUM3 sớm hơn; KTC 95% bootstrap) ==")
    print(pairs.round(3).to_string(index=False))
    for setname, cs in SETS.items():
        r = res[res.chart.isin(cs)]
        w = r.loc[r.groupby(["scenario", "mode", "block"]).delay_mean.idxmin()]
        print(f"\n[{setname}] số ô mà mỗi chart có độ trễ TB nhỏ nhất, theo chế độ:")
        print(pd.crosstab(w.chart, w["mode"]).to_string())
        w = r.loc[r.groupby(["scenario", "mode", "block"]).n_signals.idxmax()]
        print(f"[{setname}] số ô mà mỗi chart có nhiều tín hiệu nhất, theo chế độ:")
        print(pd.crosstab(w.chart, w["mode"]).to_string())
    d = res[res.block != "II (δI)"]
    print("\nHiệu ứng mang sang: P(tín hiệu ngay profile đầu của khối III–V), trung bình mọi kịch bản:")
    print(d.pivot_table(index="chart", columns="mode", values="P_at_profile1").round(3).to_string())
    print(f"\nThời gian: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
