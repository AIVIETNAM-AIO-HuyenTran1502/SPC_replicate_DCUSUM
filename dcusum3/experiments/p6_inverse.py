"""Dựng ngược dữ liệu profile từ Figure 9 (5 chart × 125 profile).

Chạy:
  python -m dcusum3.experiments.p6_inverse selftest   # kiểm tra trên dữ liệu tổng hợp có đáp án
  python -m dcusum3.experiments.p6_inverse            # dựng ngược Figure 9 theo các biến thể

Ẩn số: (zI_t, zS_t, eE_t), t = 1..125 (thống kê chuẩn hóa như trong sampler.py).
Quan sát: Z_c(t) = thống kê chuẩn hóa của chart c (charts.zstat()), số hóa trong targets/fig9_digitized.csv.
Các chart đều nhân quả, nên khớp tuần tự từng profile:
  - lưới thô (khoảng 1,5 triệu điểm, vector hóa), rồi lưới mịn quanh 6 ứng viên tốt nhất;
  - hàm mất mát = Σ_c ((Z_pred − Z_obs)/σ_c)² + prior yếu (zI, zS ~ N(0,1); eE ~ N(μ_e, 1));
  - σ_c = sai số số hóa của panel (khoảng 1,5 px quy ra đơn vị trục).
Biến thể: có hoặc không reset chart sau tín hiệu; DEWMA3 bản Table 6 hoặc bản hình.
"""
import copy
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dcusum3 import config as C
from dcusum3 import charts
from dcusum3.sampler import lnmse_bias

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("DCUSUM3_RESULTS", ROOT / "results"))
OUT.mkdir(exist_ok=True)
TGT = ROOT / "targets"

CH = C.CHARTS                                    # thứ tự: shewhart3, ewma3, cusum3, dewma3, dcusum3
# σ số hóa ≈ 1,5 px / (px mỗi đơn vị) của từng panel
SIG = np.array([1.5 / 84.6, 1.5 / 100.8, 1.5 / 30.6, 1.5 / 134.6, 1.5 / 18.4])
MU_E = lnmse_bias() / math.sqrt(C.XI)            # ≈ −0,45: trung bình eE khi IC

VARIANTS = {
    "khong_reset": dict(reset=False, dewma="table6"),
    "reset": dict(reset=True, dewma="table6"),
    "reset_dewma_hinh": dict(reset=True, dewma="fig"),
    # dựng ngược riêng từng nhóm chart (giả thuyết: Figure 9 vẽ từ hơn một bộ dữ liệu)
    "nhom_SED": dict(reset=False, dewma="table6", use=["shewhart3", "ewma3", "dewma3"]),
    "nhom_CU_reset": dict(reset=True, dewma="table6", use=["cusum3", "dcusum3"]),
    "nhom_CU_khong_reset": dict(reset=False, dewma="table6", use=["cusum3", "dcusum3"]),
}
MAIN_VARIANTS = ["khong_reset", "reset", "reset_dewma_hinh"]
W = np.ones(5)                                   # trọng số chart trong hàm mất mát (0 = bỏ qua)


def dewma_kw(kind):
    if kind == "table6":
        return {}
    base = C.LIMITS["dewma3"]
    f = 0.98705                                      # hệ số hiệu chỉnh ARL0 = 200 (Giai đoạn 4)
    return dict(exact_var=False, lim={**base, "I": base["I"] * f, "S": base["S"] * f, "E": base["E"] * f})


def grid_axes():
    core = np.linspace(-6, 6, 25)                    # bước 0,5
    tail = np.arange(8, 72, 3.0)
    zz = np.unique(np.concatenate([-tail[::-1], core, tail]))
    ee = np.unique(np.concatenate([np.linspace(-6, 6, 25), np.arange(8, 44, 3.0)]))
    return zz, ee


class Bank:
    """5 chart chạy trên một mảng G ứng viên, nạp được trạng thái 'vô hướng' hiện tại."""

    def __init__(self, G, dewma):
        self.G = G
        self.ch = [charts.make(c, G, **(dewma_kw(dewma) if c == "dewma3" else {})) for c in CH]

    def load(self, snap):
        # tạo mảng MỚI: Shewhart3 lưu tham chiếu tới mảng đầu vào, ghi đè tại chỗ sẽ làm hỏng lưới ứng viên
        for c, s in zip(self.ch, snap):
            for k, v in s["state"].items():
                c.state[k] = np.full(self.G, v)
            for k, v in s["cnt"].items():
                setattr(c, k, v)

    def step(self, zI, zS, eE):
        Z = np.empty((len(zI), 5))
        for j, c in enumerate(self.ch):
            c.step(zI, zS, eE)
            Z[:, j] = c.zstat()
        return Z

    def snapshot(self, i):
        out = []
        for c in self.ch:
            out.append(dict(state={k: float(v[i]) for k, v in c.state.items()},
                            cnt={k: getattr(c, k) for k in ("t", "_acc", "f") if hasattr(c, k)}))
        return out


def init_snapshot(dewma):
    b = Bank(1, dewma)
    return b.snapshot(0)


def loss(Z, obs, x):
    zI, zS, eE = x
    r = ((Z - obs) / SIG) ** 2 * W
    prior = zI ** 2 + zS ** 2 + (eE - MU_E) ** 2
    return r.sum(axis=1) + prior, r


def _reset_snap(snap, Zp):
    for j, st in enumerate(snap):
        if Zp[j] > 1:
            for k in st["state"]:
                st["state"][k] = 0.0
    return snap


def beam_search(obs, cfg, K=16, per=6, verbose=False, label=""):
    """Tìm đường đi tốt qua 125 profile, giữ K nhánh tốt nhất sau mỗi bước."""
    zz, ee = grid_axes()
    GI, GS, GE = np.meshgrid(zz, zz, ee, indexing="ij")
    gI, gS, gE = GI.ravel(), GS.ravel(), GE.ravel()
    coarse = Bank(len(gI), cfg["dewma"])
    fine = Bank(9 ** 3, cfg["dewma"])
    beam = [(0.0, init_snapshot(cfg["dewma"]), [])]
    t0 = time.time()
    for t in range(obs.shape[0]):
        children = []
        for cum, snap, path in beam:
            coarse.load(snap)
            Z = coarse.step(gI, gS, gE)
            L, _ = loss(Z, obs[t], (gI, gS, gE))
            for i in np.argsort(L)[:per]:
                d = 0.5 if abs(gI[i]) <= 6 and abs(gS[i]) <= 6 and abs(gE[i]) <= 6 else 2.0
                g = np.linspace(-d, d, 9)
                A, B, Cc = np.meshgrid(gI[i] + g, gS[i] + g, gE[i] + g, indexing="ij")
                a, b, c = A.ravel(), B.ravel(), Cc.ravel()
                fine.load(snap)
                Zf = fine.step(a, b, c)
                Lf, _ = loss(Zf, obs[t], (a, b, c))
                j = int(np.argmin(Lf))
                ns = fine.snapshot(j)
                if cfg["reset"]:
                    ns = _reset_snap(ns, Zf[j])
                children.append((cum + Lf[j], ns, path + [(a[j], b[j], c[j])]))
        children.sort(key=lambda z: z[0])
        beam, seen = [], []
        for ch in children:                              # loại nhánh trùng trạng thái
            key = np.round([v for st in ch[1] for v in st["state"].values()], 2)
            if any(len(key) == len(k) and np.allclose(key, k, atol=0.02) for k in seen):
                continue
            seen.append(key); beam.append(ch)
            if len(beam) == K:
                break
        if verbose and (t + 1) % 25 == 0:
            print(f"   {label} beam: {t + 1}/125, loss tốt nhất {beam[0][0]:.0f} ({time.time() - t0:.0f} s)", flush=True)
    return np.array(beam[0][2])


def forward_batch(X, cfg):
    """X: (B, T, 3) -> Z: (B, T, 5), mô hình thuận cho B chuỗi cùng lúc."""
    B, T, _ = X.shape
    bank = Bank(B, cfg["dewma"])
    Z = np.empty((B, T, 5))
    for t in range(T):
        Z[:, t] = bank.step(X[:, t, 0], X[:, t, 1], X[:, t, 2])
        if cfg["reset"]:
            for j, c in enumerate(bank.ch):
                m = Z[:, t, j] > 1
                if m.any():
                    c.reset(m)
    return Z


def refine(obs, X0, cfg, verbose=False):
    """Levenberg–Marquardt trên cả 375 ẩn; Jacobian sai phân hữu hạn theo lô."""
    from scipy.optimize import least_squares
    T = obs.shape[0]
    prior_mu = np.tile([0.0, 0.0, MU_E], T)

    def resid_batch(Xflat):                              # (B, 3T) -> (B, 5T + 3T)
        Z = forward_batch(Xflat.reshape(-1, T, 3), cfg)
        r1 = ((Z - obs[None]) / SIG * W).reshape(len(Xflat), -1)
        return np.concatenate([r1, Xflat - prior_mu], axis=1)

    def fun(x):
        return resid_batch(x[None])[0]

    def jac(x):
        h = 1e-3
        P = np.repeat(x[None], len(x) + 1, axis=0)
        P[1:] += np.eye(len(x)) * h
        R = resid_batch(P)
        return ((R[1:] - R[0]) / h).T

    r = least_squares(fun, X0.ravel(), jac=jac, method="trf", max_nfev=60, verbose=0)
    if verbose:
        print(f"   tinh chỉnh: cost {0.5 * np.sum(fun(X0.ravel()) ** 2):.0f} -> {r.cost:.0f} ({r.nfev} lượt)")
    return r.x.reshape(T, 3)


def fit_series(obs, variant, verbose=False):
    """obs: mảng 125 × 5 (Z quan sát). Trả về DataFrame nghiệm + dự báo + phần dư."""
    cfg = VARIANTS[variant]
    W[:] = [1.0 if c in cfg.get("use", CH) else 0.0 for c in CH]
    X = beam_search(obs, cfg, verbose=verbose, label=variant)
    X = refine(obs, X, cfg, verbose=verbose)
    Z = forward_batch(X[None], cfg)[0]
    rows = []
    for t in range(obs.shape[0]):
        rows.append(dict(profile=t + 1, zI=X[t, 0], zS=X[t, 1], eE=X[t, 2],
                         **{f"Zobs_{c}": obs[t, j] for j, c in enumerate(CH)},
                         **{f"Zfit_{c}": Z[t, j] for j, c in enumerate(CH)},
                         **{f"res_{c}": (Z[t, j] - obs[t, j]) / SIG[j] for j, c in enumerate(CH)}))
    return pd.DataFrame(rows)


def simulate_Z(zI, zS, eE, variant):
    """Mô hình thuận: Z của 5 chart cho một chuỗi đã biết."""
    X = np.stack([zI, zS, eE], axis=1)[None]
    return forward_batch(X, VARIANTS[variant])[0]


def summarize(df, label):
    res = df[[f"res_{c}" for c in CH]].abs()
    sig = df[[f"Zfit_{c}" for c in CH]].values > 1
    blk = sig.reshape(5, 25, 5).sum(axis=1)          # khối × chart
    out = dict(variant=label,
               rms_res=float(np.sqrt((res ** 2).values.mean())),
               n_profile_bad=int((res.max(axis=1) > 3).sum()),
               max_res=float(res.values.max()))
    for j, c in enumerate(CH):
        out[f"rms_{c}"] = float(np.sqrt((res[f"res_{c}"] ** 2).mean()))
        out[f"sig_{c}"] = blk[:, j].tolist()
    return out


def selftest():
    print("== Tự kiểm tra: chuỗi tổng hợp có đáp án ==")
    rng = np.random.default_rng(1)
    zI = rng.standard_normal(125); zS = rng.standard_normal(125)
    eE = (np.log(rng.standard_exponential(125))) / math.sqrt(C.XI)
    zI[25:50] += 0.8; zS[50:75] += 0.6; eE[75:100] += 0.5; zI[100:] += 0.5; zS[100:] += 0.5
    zI[46] += 9.0; eE[90] += 3.0                     # vài ngoại lai
    for variant in ("khong_reset", "reset"):
        Z = simulate_Z(zI, zS, eE, variant)
        noisy = Z + rng.standard_normal(Z.shape) * SIG * 0.7
        df = fit_series(noisy, variant, verbose=True)
        # Z_fit có khớp Z thật không; ẩn số có gần đáp án không (dấu zI, zS không xác định được)
        zfit = df[[f"Zfit_{c}" for c in CH]].values
        err = np.abs(zfit - Z) / SIG
        dI = np.minimum(np.abs(df.zI - zI), np.abs(df.zI + zI))
        dS = np.minimum(np.abs(df.zS - zS), np.abs(df.zS + zS))
        print(f"  {variant:12s}: |Z_fit − Z_thật| trung vị {np.median(err):.2f}σ, max {err.max():.1f}σ;"
              f" |zI| sai trung vị {np.median(dI):.2f}, |zS| {np.median(dS):.2f}, eE {np.median(np.abs(df.eE - eE)):.2f};"
              f" ngoại lai zI@47: thật {zI[46]:.1f}, dựng {df.zI.iloc[46]:.1f}")
        # tín hiệu từ chuỗi dựng lại chạy lại mô hình thuận phải trùng
        Z2 = simulate_Z(df.zI.values, df.zS.values, df.eE.values, variant)
        print(f"     tín hiệu (Z>1) trùng khớp: {( (Z2 > 1) == (Z > 1)).mean() * 100:.1f}% ô")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
        return
    dig = pd.read_csv(TGT / "fig9_digitized.csv")
    obs = np.stack([dig[dig.chart == c].sort_values("profile").value.values for c in CH], axis=1)
    obs = np.maximum(obs, 0.0)
    summ = []
    for v in (sys.argv[1:] or MAIN_VARIANTS):
        print(f"== Biến thể: {v} ==", flush=True)
        df = fit_series(obs, v, verbose=True)
        df.to_csv(OUT / f"p6_inverse_{v}.csv", index=False)
        s = summarize(df, v)
        summ.append(s)
        print(f"   RMS phần dư {s['rms_res']:.2f}σ; profile lệch > 3σ: {s['n_profile_bad']}; "
              + ", ".join(f"{c} {s['rms_' + c]:.2f}" for c in CH))
    pd.DataFrame(summ).to_csv(OUT / "p6_inverse_summary.csv", index=False)


if __name__ == "__main__":
    main()
