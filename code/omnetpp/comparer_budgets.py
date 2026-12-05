"""Packet-level check: the five plans of each budget side by side.

Inputs : fanet_validation/comparaison.csv            (five 40 x 80 plans)
         fanet_validation_300x120/comparaison.csv    (five 300 x 120 plans)
Output : comparaison_budgets.csv and comparaison_budgets.md (next to this script)

Per plan: probes whose delivery matches the model's verdict ("concordant"),
total probes, agreement rate. Then the mean of the five per-plan rates (the
figure quoted in the article) and the pooled rate (all probes together).
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
rows = []
for budget, folder in (("40x80", "fanet_validation"), ("300x120", "fanet_validation_300x120")):
    c = pd.read_csv(HERE / folder / "comparaison.csv")
    for r in c.itertuples(index=False):
        rows.append({"budget": budget, "plan": r.plan, "probes": int(r.probes),
                     "concordant": int(round(r.agreement * r.probes)),
                     "agreement": r.agreement,
                     "pdr_if_model_reachable": r.pdr_if_model_reachable,
                     "pdr_if_model_unreachable": r.pdr_if_model_unreachable,
                     "conn_frac_model": r.conn_frac_model,
                     "conn_frac_omnetpp": r.conn_frac_omnetpp,
                     "delay_median_ms": r.delay_median_ms})
d = pd.DataFrame(rows)
d.to_csv(HERE / "comparaison_budgets.csv", index=False)

lines = ["| Budget | Plan | Concordant probes | Probes | Agreement |", "|---|---|---:|---:|---:|"]
for b, g in d.groupby("budget", sort=False):
    for r in g.itertuples(index=False):
        lines.append(f"| {b} | {r.plan} | {r.concordant} | {r.probes} | {100 * r.agreement:.2f} % |")
    lines.append(f"| {b} | **mean of the five rates** | | | **{100 * g.agreement.mean():.2f} %** |")
    lines.append(f"| {b} | all probes pooled | {g.concordant.sum()} | {g.probes.sum()} | "
                 f"{100 * g.concordant.sum() / g.probes.sum():.2f} % |")
(HERE / "comparaison_budgets.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
