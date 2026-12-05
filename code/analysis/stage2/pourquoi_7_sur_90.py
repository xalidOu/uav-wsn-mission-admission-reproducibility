"""Why are only 7 of the 90 re-collected critical reports on time?

For the 168 critical legitimate reports initially assigned to an unusable
link, after the nearest-admissible repair: when is the slot opened (t_slot)
relative to the deadline A_max = 900 s (reports are generated at t = 0, so a
slot opened after 900 s can never be on time), and how do late / refused /
on-time outcomes split by that criterion.
"""
import json
from pathlib import Path
import pandas as pd

WS = Path(__file__).resolve().parents[1]
R = WS / "chantier_A_colab" / "resultats_wsl" / "etape2_300x120" / "reaffectation"
A_MAX = 900.0
s = pd.read_csv(R / "suivi_critiques_lien_inexploitable.csv")
rows = []
for (scen, pol), g in s.groupby(["scenario_seed", "policy"]):
    ap = pd.read_csv(R / f"traces_apres_{scen}_{pol}.csv").set_index("sensor")
    for i in g.sensor:
        r = ap.loc[i]
        rows.append({"collected": bool(r.collected), "on_time": bool(r.on_time),
                     "cause": r.non_delivery_cause, "t_slot": float(r.t_slot),
                     "t_gen": float(r.t_gen), "age": float(r.age_at_reception_s)})
d = pd.DataFrame(rows)
c = d[d.collected]
out = {
    "collected": int(len(c)),
    "slot_after_deadline": int((c.t_slot - c.t_gen > A_MAX).sum()),
    "slot_before_deadline": int((c.t_slot - c.t_gen <= A_MAX).sum()),
    "on_time": int(c.on_time.sum()),
    "on_time_with_slot_before": int((c.on_time & (c.t_slot - c.t_gen <= A_MAX)).sum()),
    "late_slot_after": int(((c.cause == "livre") & ~c.on_time & (c.t_slot - c.t_gen > A_MAX)).sum()),
    "late_slot_before": int(((c.cause == "livre") & ~c.on_time & (c.t_slot - c.t_gen <= A_MAX)).sum()),
    "refused_slot_after": int(((c.cause == "refus_politique_reseau") & (c.t_slot - c.t_gen > A_MAX)).sum()),
    "refused_slot_before": int(((c.cause == "refus_politique_reseau") & (c.t_slot - c.t_gen <= A_MAX)).sum()),
    "median_slot_time_s": float(c.t_slot.median()),
}
(WS / "tableaux_etape2" / "pourquoi_7_sur_90.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
