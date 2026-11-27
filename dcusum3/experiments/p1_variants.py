"""Giai đoạn 1b: dò biến thể cài đặt cho các chart con lệch ARL0 so với Table 1.

Chạy: python -m dcusum3.experiments.p1_variants [reps]
"""
import os
import sys
from pathlib import Path
import pandas as pd

from dcusum3 import config as C, engine
from dcusum3.engine import Spec
from dcusum3.metrics import summarize
from dcusum3.sampler import Scale

OUT = Path(os.environ.get("DCUSUM3_RESULTS", Path(__file__).resolve().parents[1] / "results"))

import math
_r = math.sqrt(C.XI)
_cu = dict(C.LIMITS["cusum3"])
VARIANTS = [
    # (nhãn, chart, param, Scale, chart_kw)
    ("cusum E: K = k không nhân √ξ", "cusum3", "E", Scale(), (("lim", {**_cu, "kE": 0.625 / _r}),)),
    ("cusum E: H = h không nhân √ξ", "cusum3", "E", Scale(), (("lim", {**_cu, "E": 0.995 / _r}),)),
    ("cusum E: cả K, H không nhân √ξ", "cusum3", "E", Scale(), (("lim", {**_cu, "kE": 0.625 / _r, "E": 0.995 / _r}),)),
    ("cusum E: K, H nhân ξ thay vì √ξ", "cusum3", "E", Scale(), (("lim", {**_cu, "kE": 0.625 * _r, "E": 0.995 * _r}),)),
]

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    reps = int(float(sys.argv[1])) if len(sys.argv) > 1 else 300_000
    specs = [Spec(ch, params=p, scale=sc, chart_kw=kw, max_t=200_000) for _, ch, p, sc, kw in VARIANTS]
    rls = engine.run_many(specs, reps=reps)
    rows = []
    for (lab, ch, p, _, _), rl in zip(VARIANTS, rls):
        s = summarize(rl)
        tgt = C.ARL0_INDIVIDUAL[ch][p]
        rows.append(dict(variant=lab, ARL0_sim=round(s["ARL"], 1), SE=round(s["SE"], 2),
                         ARL0_paper=tgt, z=round((s["ARL"] - tgt) / s["SE"], 1)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "p1_variants.csv", index=False)
    print(df.to_string(index=False))
