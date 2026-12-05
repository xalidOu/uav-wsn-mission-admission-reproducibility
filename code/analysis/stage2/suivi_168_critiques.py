"""Fate of the critical legitimate reports initially assigned to an unusable
link (alive relay, infinite airtime), before and after the nearest-admissible
repair, over the 15 plans at 300 x 120.

Identification uses only the repair log (cause = lien_inexploitable) and the
"before" traces; it must find the 168 reports counted by the diagnostic.
"""
import json
from pathlib import Path
import pandas as pd

WS = Path(__file__).resolve().parents[1]
R = WS / "chantier_A_colab" / "resultats_wsl" / "etape2_300x120" / "reaffectation"
j = pd.read_csv(R / "journal_reaffectation.csv")
rows = []
for (scen, pol), g in j[j.cause == "lien_inexploitable"].groupby(["scenario_seed", "policy"]):
    av = pd.read_csv(R / f"traces_avant_{scen}_{pol}.csv").set_index("sensor")
    ap = pd.read_csv(R / f"traces_apres_{scen}_{pol}.csv").set_index("sensor")
    for _, r in g.iterrows():
        i = int(r.sensor)
        if av.loc[i, "is_spoofed"] or not av.loc[i, "is_critical"]:
            continue
        rows.append({"scenario_seed": scen, "policy": pol, "sensor": i,
                     "repaired": bool(r.repare),
                     "collected_before": bool(av.loc[i, "collected"]),
                     "collected_after": bool(ap.loc[i, "collected"]),
                     "on_time_after": bool(ap.loc[i, "on_time"]),
                     "outcome_after": ("livre_a_temps" if ap.loc[i, "on_time"] else
                                       ("livre_en_retard" if ap.loc[i, "non_delivery_cause"] == "livre"
                                        else ap.loc[i, "non_delivery_cause"]))})
d = pd.DataFrame(rows)
d.to_csv(R / "suivi_critiques_lien_inexploitable.csv", index=False)
out = {"n_reports": len(d),
       "all_repaired": bool(d.repaired.all()),
       "collected_before": int(d.collected_before.sum()),
       "collected_after": int(d.collected_after.sum()),
       "on_time_after": int(d.on_time_after.sum()),
       "outcomes_after": d.outcome_after.value_counts().to_dict(),
       "by_policy_collected_after": d.groupby("policy").collected_after.sum().astype(int).to_dict(),
       "by_policy_on_time_after": d.groupby("policy").on_time_after.sum().astype(int).to_dict(),
       "by_policy_n": d.groupby("policy").size().astype(int).to_dict()}
(WS / "tableaux_etape2" / "suivi_168.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
