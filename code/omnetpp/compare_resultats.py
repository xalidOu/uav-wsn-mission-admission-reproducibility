"""Compare OMNeT++/INET delivery to the article's analytic reachability.

Inputs : fanet_validation/results/<plan>_vectors.csv   (opp_scavetool CSV-R)
         fanet_validation/reference_analytique/<plan>.csv
Output : fanet_validation/comparaison.csv and comparaison.md

For every UAV and every 1-s probe, the probe's send instant is recovered
from (arrival time - end-to-end delay). A probe is "delivered" if it reached
the base. The analytic model predicts "reachable" at that instant. Reported:
agreement rate, PDR when the model says reachable / unreachable, delay
quantiles, and connectivity fraction model vs simulator.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# optional argument: the folder to compare (default fanet_validation, the
# 40 x 80 plans; fanet_validation_300x120 for the plans of the final campaign)
HERE = Path(__file__).resolve().parent / (sys.argv[1] if len(sys.argv) > 1 else "fanet_validation")
RES = HERE / "results"


def parse_csv_r(path: Path) -> pd.DataFrame:
    """Per-UAV (send_time, delay) from base.app[i] endToEndDelay vectors."""
    df = pd.read_csv(path)
    df = df[(df["type"] == "vector") & df["name"].str.startswith("endToEndDelay")]
    rows = []
    for _, r in df.iterrows():
        m = re.search(r"base\.app\[(\d+)\]", r["module"])
        if not m:
            continue
        t = np.array(str(r["vectime"]).split(), float)
        d = np.array(str(r["vecvalue"]).split(), float)
        rows.append(pd.DataFrame({"uav": int(m.group(1)),
                                  "t_send": t - d, "delay_s": d}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["uav", "t_send", "delay_s"])


out = []
for ref_path in sorted((HERE / "reference_analytique").glob("*.csv")):
    plan = ref_path.stem
    vec = RES / f"{plan}_vectors.csv"
    if not vec.exists():
        print("pas de resultat OMNeT++ pour", plan)
        continue
    ref = pd.read_csv(ref_path)
    got = parse_csv_r(vec)
    got["t"] = np.round(got["t_send"]).astype(int)     # probes sent at 1,2,3...s
    deliv = got.groupby(["uav", "t"]).size().rename("n").reset_index()
    ref = ref[ref["t"] >= 1].copy()
    ref["t"] = ref["t"].astype(int)
    m = ref.merge(deliv, on=["uav", "t"], how="left")
    m["delivered"] = m["n"].fillna(0) > 0
    reach = m["reachable"].astype(bool)
    out.append({
        "plan": plan, "probes": len(m),
        "conn_frac_model": reach.mean(),
        "conn_frac_omnetpp": m["delivered"].mean(),
        "agreement": (reach == m["delivered"]).mean(),
        "pdr_if_model_reachable": m.loc[reach, "delivered"].mean(),
        "pdr_if_model_unreachable": m.loc[~reach, "delivered"].mean(),
        "delay_median_ms": 1e3 * got["delay_s"].median(),
        "delay_p95_ms": 1e3 * got["delay_s"].quantile(0.95),
    })

res = pd.DataFrame(out)
res.to_csv(HERE / "comparaison.csv", index=False)
if len(res):
    cols = list(res.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v)
                                for v in row) + " |"
              for row in res.itertuples(index=False)]
    md = "\n".join(lines) + "\n"
else:
    md = "aucun resultat\n"
(HERE / "comparaison.md").write_text(md, encoding="utf-8")
print(res.round(4).to_string(index=False))
