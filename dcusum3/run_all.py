"""Chạy lại toàn bộ quá trình tái tạo.

    python -m dcusum3.run_all            # đầy đủ (khoảng 35 phút, gồm dựng ngược Figure 9)
    python -m dcusum3.run_all --quick    # ít lần lặp hơn (khoảng 5 phút), ghi vào results_quick/

Mỗi bước là một tiến trình con; log ghi vào results/<bước>_log.txt.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FULL = [
    ("tests", ["dcusum3.tests.test_core"]),
    ("p1", ["dcusum3.experiments.p1_core", "all", "1e6"]),
    ("p2", ["dcusum3.experiments.p2_zero_state", "1e6"]),
    ("p3", ["dcusum3.experiments.p3_compare", "1e6"]),
    ("p4", ["dcusum3.experiments.p4_steady", "1e5"]),
    ("p5", ["dcusum3.experiments.p5_application", "4000"]),
    ("p6a", ["dcusum3.experiments.p6_digitize_fig9"]),
    ("p6b", ["dcusum3.experiments.p6_inverse", "khong_reset", "reset", "reset_dewma_hinh",
             "nhom_SED", "nhom_CU_reset", "nhom_CU_khong_reset"]),
    ("p6c", ["dcusum3.experiments.p6_analyze"]),
    ("p6d", ["dcusum3.experiments.p6_hypotheses", "20000"]),
    ("p7", ["dcusum3.experiments.p7_fair", "5000"]),
]
SKIP_QUICK = {"p6b"}                                  # dựng ngược Figure 9 mất khoảng 18 phút
QUICK_REPS = {"p1": "1e5", "p2": "1e5", "p3": "1e5", "p4": "2e4", "p5": "1000", "p6d": "2000", "p7": "1000"}


def main():
    quick = "--quick" in sys.argv
    out = ROOT / ("results_quick" if quick else "results")      # bản nhanh không đè kết quả đầy đủ
    out.mkdir(exist_ok=True)
    t0 = time.time()
    for name, args in FULL:
        if quick and name in SKIP_QUICK:
            print(f"{name:6s} bỏ qua ở chế độ nhanh", flush=True)
            continue
        if name == "p6a" and not (ROOT.parent / "latex_source_hinh_bang" / "fig9a.png").exists():
            print(f"{name:6s} bỏ qua: không có ảnh Figure 9 của paper; dùng targets/fig9_digitized.csv có sẵn", flush=True)
            continue
        if quick and name in QUICK_REPS:
            args = args[:-1] + [QUICK_REPS[name]]
        log = out / f"{name}_log.txt"
        t = time.time()
        with open(log, "w", encoding="utf-8") as f:
            r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT.parent, stdout=f, stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8", "DCUSUM3_RESULTS": str(out)})
        status = "OK" if r.returncode == 0 else f"LỖI (mã {r.returncode})"
        print(f"{name:6s} {status:12s} {time.time() - t:6.0f} s   log: {log.relative_to(ROOT.parent)}", flush=True)
        if r.returncode != 0:
            sys.exit(r.returncode)
    print(f"Xong sau {time.time() - t0:.0f} s. Xem dcusum3/REPORT.md và dcusum3/results/.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
