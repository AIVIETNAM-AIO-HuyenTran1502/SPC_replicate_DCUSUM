"""Số hóa Figure 9 (5 panel) -> targets/fig9_digitized.csv.

Chạy: python -m dcusum3.experiments.p6_digitize_fig9

Cách làm:
  1. Mặt nạ chấm = pixel xanh lá (0,100,0) hoặc đỏ (255,0,0).
  2. Trục y hiệu chỉnh bằng tâm các nhãn số (panel a–d) hoặc nhãn 20,0 và đường ngưỡng = 1 (panel e).
     Trục x: lưới đều khớp từ tâm các chấm rời, neo bằng các đường chấm ngăn khối (XLAT).
  3. Mỗi profile t: tại cột x_t, chấm điểm từng y theo độ phủ của elip mẫu (rx = 7,5; ry = 6,5),
     giữ các ứng viên là cực đại địa phương có độ phủ ≥ 0,8.
  4. Chọn ứng viên bằng "vẽ lại và so sánh": hợp các elip phải khớp mặt nạ quan sát trong cửa sổ
     quanh x_t (lặp vài vòng).
  5. Màu (đỏ/xanh) đọc tại tâm chấm. Kiểm tra: số chấm đỏ theo khối so với bảng phát hiện.
Xuất kèm ảnh chồng (results/p6_fig9_overlay_*.png) để kiểm tra bằng mắt.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT.parent / "latex_source_hinh_bang"
OUT = Path(os.environ.get("DCUSUM3_RESULTS", ROOT / "results"))
OUT.mkdir(exist_ok=True)
TGT = ROOT / "targets"

RX, RY = 7.0, 6.0

# y(v) = y0 - k·v ; (y0, k) từ hồi quy tâm nhãn trục (xem fit_labels) hoặc 2 mốc
PANELS = {
    # tên: (file, chart, (y_top, y_bot) vùng vẽ, mốc trục y)
    "a": ("fig9a.png", "shewhart3", (60, 440), ("labels", 4.25, 0.25,
          [79.0, 101.0, 122.0, 143.0, 165.0, 185.0, 206.5, 228.0, 248.5, 270.0, 290.5, 312.5, 334.0, 354.0, 375.5, 397.0, 418.0])),
    "b": ("fig9a.png", "ewma3", (560, 930), ("labels", 3.50, 0.25,
          [576.5, 601.5, 627.0, 651.5, 676.5, 702.5, 727.0, 753.0, 777.5, 803.5, 828.0, 854.0, 879.0, 903.5, 929.0])),
    "c": ("fig9a.png", "cusum3", (1052, 1430), ("labels", 12.0, 0.5,
          [1062.0, 1077.0, 1092.0, 1108.0, 1123.0, 1138.0, 1153.0, 1168.5, 1183.5, 1199.0, 1214.5, 1229.5, 1245.0, 1260.5, 1275.5, 1291.0, 1306.0, 1322.0])),
    "d": ("fig9b.png", "dewma3", (60, 426), ("labels", 2.50, 0.25,
          [88.5, 122.5, 156.5, 189.5, 223.5, 257.0, 290.5, 323.5, 358.5, 391.5, 425.5])),
    "e": ("fig9b.png", "dcusum3", (548, 922), ("two", (554.0, 20.0), (903.0, 1.0))),
}
# Trục x: x(t) = a + b·t, khớp từ tâm các chấm rời (rms ≈ 0,4 px), chọn a để các đường chấm
# ngăn khối rơi vào t = 25,5 / 50,5 / 75,5 / 100,5
XLAT = {"a": (120.0, 5.888), "b": (121.3, 5.958), "c": (119.9, 5.982), "d": (118.1, 5.944), "e": (117.5, 5.976)}
PAPER_FIRST = {"shewhart3": [None, 34, 56, 85, 108], "ewma3": [17, 33, 56, 85, 110], "cusum3": [None, 31, 53, 82, 109],
               "dewma3": [8, 47, None, None, 111], "dcusum3": [None, 31, 53, 81, 109]}
PAPER_RED = {"shewhart3": [0, 2, 2, 1, 4], "ewma3": [1, 3, 2, 2, 3], "cusum3": [0, 8, 3, 3, 6],
             "dewma3": [1, 1, 0, 0, 5], "dcusum3": [0, 11, 4, 4, 6]}


def y_calib(spec):
    if spec[0] == "labels":
        _, top, step, centers = spec
        vals = top - step * np.arange(len(centers))
        k, y0 = np.polyfit(vals, centers, 1)          # y = y0 + k·v (k < 0)
        return y0, -k
    _, (ya, va), (yb, vb) = spec
    k = (yb - ya) / (va - vb)
    return yb + k * vb, k


def masks(im):
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    green = (np.abs(r - 0) < 50) & (np.abs(g - 100) < 45) & (b < 60)
    red = (r > 190) & (g < 80) & (b < 80)
    return green, red


def ellipse_offsets():
    dy, dx = np.mgrid[-7:8, -8:9]
    inside = (dx / RX) ** 2 + (dy / RY) ** 2 <= 1.0
    return dy[inside], dx[inside]


EDY, EDX = ellipse_offsets()


def coverage(mask, x, y, wild=None):
    """Tỉ lệ pixel trong elip là màu chấm; pixel tối (chữ, đường kẻ) tính là khớp,
    nhưng cần ít nhất 35% pixel thật sự là màu chấm."""
    yy, xx = (np.round(y + EDY)).astype(int), (np.round(x + EDX)).astype(int)
    ok = (yy >= 0) & (yy < mask.shape[0]) & (xx >= 0) & (xx < mask.shape[1])
    m = mask[yy[ok], xx[ok]]
    if wild is None:
        return m.mean()
    w = wild[yy[ok], xx[ok]]
    return (m | w).mean() if m.mean() >= 0.35 else m.mean()


def render(shape, xs, ys):
    canvas = np.zeros(shape, bool)
    for x, y in zip(xs, ys):
        yy, xx = (np.round(y) + EDY).astype(int), (np.round(x) + EDX).astype(int)
        ok = (yy >= 0) & (yy < shape[0]) & (xx >= 0) & (xx < shape[1])
        canvas[yy[ok], xx[ok]] = True
    return canvas


def digitize(name):
    f, chart, (ytop, ybot), yspec = PANELS[name]
    im = np.array(Image.open(IMG / f).convert("RGB")).astype(int)
    green, red = masks(im)
    dot = green | red
    wild = im.sum(axis=2) < 200          # chữ đen, trục, đường chấm: không xác định
    # chỉ giữ vùng vẽ của panel; bỏ chú thích góc trên trái
    region = np.zeros_like(dot)
    region[ytop - 8:ybot + 8, 112:892] = True
    region[ytop - 8:ytop + 110, 100:300] = False if name != "a" else region[ytop - 8:ytop + 110, 100:300]
    if name == "a":
        region[ytop - 8:ytop + 100, 100:160] = False
    dot &= region
    y0, k = y_calib(yspec)
    # trục x: biên mặt nạ ở dải đáy (nơi chấm profile đầu/cuối nằm gần 0)
    a, b = XLAT[name]
    xs = a + b * np.arange(1, 126)
    # ứng viên
    cands = []
    yr = np.arange(ytop - 2, ybot + 4)
    for x in xs:
        sc = np.array([coverage(dot, x, y, wild) for y in yr])
        loc = [i for i in range(len(yr)) if sc[i] >= 0.7 and sc[i] == sc[max(0, i - 3):i + 4].max()]
        # gộp các cực đại sát nhau (vùng phẳng): lấy tâm
        c, grp = [], []
        for i in loc:
            if grp and i - grp[-1] > 2:
                c.append(float(np.mean(yr[grp]))); grp = []
            grp.append(i)
        if grp:
            c.append(float(np.mean(yr[grp])))
        if not c:
            c = [float(yr[sc.argmax()])]
        cands.append(c)
    ys = np.array([c[0] if len(c) == 1 else c[int(np.argmax([coverage(dot, x, y, wild) for y in c]))]
                   for x, c in zip(xs, cands)])
    # vẽ lại và so sánh (cửa sổ cục bộ)
    for _ in range(4):
        changed = 0
        for t in range(125):
            if len(cands[t]) < 2:
                continue
            x0, x1w = int(xs[t] - 22), int(xs[t] + 23)
            nb = [j for j in range(125) if abs(xs[j] - xs[t]) < 40]
            best, bl = ys[t], None
            for y in cands[t]:
                trial = ys.copy(); trial[t] = y
                rend = render(dot.shape, xs[nb], trial[nb])
                diff = (rend[:, x0:x1w] ^ dot[:, x0:x1w]) & ~wild[:, x0:x1w]
                loss = diff.sum()
                if bl is None or loss < bl:
                    bl, best = loss, y
            if best != ys[t]:
                ys[t] = best; changed += 1
        if not changed:
            break
    vals = (y0 - ys) / k
    def frac(m, x, y):
        return m[int(round(y)) - 1:int(round(y)) + 2, int(round(x)) - 1:int(round(x)) + 2].mean()
    rf = np.array([frac(red, x, y) for x, y in zip(xs, ys)])
    gf = np.array([frac(green, x, y) for x, y in zip(xs, ys)])
    vals_ = (y0 - ys) / k
    # tín hiệu: theo màu nếu đọc được; nếu tâm chấm bị chữ che thì theo giá trị > 1
    is_red = np.where(rf > 0.5, True, np.where(gf > 0.5, False, vals_ > 1.0))
    ncand = np.array([len(c) for c in cands])
    # phần dư vẽ lại toàn panel
    rend = render(dot.shape, xs, ys)
    mism = ((rend ^ dot) & ~wild)[ytop - 8:ybot + 8].sum() / max(dot.sum(), 1)
    return dict(chart=chart, xs=xs, ys=ys, vals=vals, red=is_red, ncand=ncand, y0=y0, k=k,
                mismatch=mism, img=f, box=(ytop, ybot))


def overlay(res_by_panel):
    for f in ("fig9a.png", "fig9b.png"):
        im = Image.open(IMG / f).convert("RGB")
        d = ImageDraw.Draw(im)
        for name, r in res_by_panel.items():
            if r["img"] != f:
                continue
            for t, (x, y) in enumerate(zip(r["xs"], r["ys"])):
                col = (255, 200, 0) if r["red"][t] else (255, 0, 255)
                d.ellipse([x - 2, y - 2, x + 2, y + 2], outline=col, fill=col)
        im.save(OUT / f"p6_fig9_overlay_{f[:-4]}.png")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res = {n: digitize(n) for n in PANELS}
    rows = []
    for n, r in res.items():
        for t in range(125):
            rows.append(dict(panel=n, chart=r["chart"], profile=t + 1, value=r["vals"][t],
                             red=bool(r["red"][t]), n_candidates=int(r["ncand"][t])))
    df = pd.DataFrame(rows)
    df.to_csv(TGT / "fig9_digitized.csv", index=False)
    overlay(res)
    print("Panel  chart      y0      px/đv   lệch vẽ lại  profile nhiều ứng viên")
    for n, r in res.items():
        print(f"  {n}   {r['chart']:9s} {r['y0']:8.1f} {r['k']:7.2f}   {100 * r['mismatch']:5.1f}%     {int((r['ncand'] > 1).sum())}")
    print("\nKiểm tra nội bộ: số chấm đỏ theo khối (số hóa | bảng phát hiện) và đỏ ⇔ giá trị > 1")
    for n, r in res.items():
        red_blk = r["red"].reshape(5, 25).sum(axis=1).tolist()
        over_blk = (r["vals"] > 1).reshape(5, 25).sum(axis=1).tolist()
        incons = int(((r["vals"] > 1.05) & ~r["red"]).sum() + ((r["vals"] < 0.95) & r["red"]).sum())
        print(f"  {r['chart']:9s} đỏ {red_blk} | bảng {PAPER_RED[r['chart']]} | >1 {over_blk} | lệch màu/giá trị {incons}")
    print("\nProfile tín hiệu đầu tiên mỗi khối (số hóa | bảng):")
    for n, r in res.items():
        fs = []
        for bl in range(5):
            idx = np.where(r["red"][25 * bl:25 * bl + 25])[0]
            fs.append(int(25 * bl + idx[0] + 1) if len(idx) else None)
        print(f"  {r['chart']:9s} {fs} | {PAPER_FIRST[r['chart']]}")
    print("\nĐỉnh mỗi khối (giá trị lớn nhất):")
    for n, r in res.items():
        print(f"  {r['chart']:9s}", np.round(r["vals"].reshape(5, 25).max(axis=1), 2).tolist())


if __name__ == "__main__":
    main()
