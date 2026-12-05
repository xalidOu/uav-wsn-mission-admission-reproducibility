"""Balance of the reassignment repair on CRITICAL legitimate reports (300 x 120)."""
import json
from pathlib import Path
import pandas as pd

WS = Path(__file__).resolve().parents[1]
E = WS / "chantier_A_colab" / "resultats_wsl" / "etape2_300x120"
t = pd.read_csv(E / "reaffectation" / "transitions_brutes.csv")
n = t.groupby(["scenario_seed", "policy"]).ngroups
out = {"n_plans": n}
for pop, m in (("L", t.legitime), ("LC", t.legitime & t.critique)):
    d = t[m]
    was, now, r = d.avant == "livre_a_temps", d.apres == "livre_a_temps", d.reaffecte
    out[pop] = {"reaff_gained": float((r & ~was & now).sum() / n),
                "reaff_lost": float((r & was & ~now).sum() / n),
                "nonreaff_lost": float((~r & was & ~now).sum() / n),
                "nonreaff_gained": float((~r & ~was & now).sum() / n)}
    out[pop]["net"] = (out[pop]["reaff_gained"] - out[pop]["reaff_lost"]
                       + out[pop]["nonreaff_gained"] - out[pop]["nonreaff_lost"])
aa = pd.read_csv(E / "reaffectation" / "avant_apres.csv")
w = aa.pivot_table(index=["scenario_seed", "policy"], columns="phase", values=["S_crit", "S_gen"])
out["plans_S_crit_down"] = int((w[("S_crit", "apres")] < w[("S_crit", "avant")] - 1e-12).sum())
out["plans_S_crit_up"] = int((w[("S_crit", "apres")] > w[("S_crit", "avant")] + 1e-12).sum())
out["plans_S_gen_down"] = int((w[("S_gen", "apres")] < w[("S_gen", "avant")] - 1e-12).sum())
out["plans_S_gen_up"] = int((w[("S_gen", "apres")] > w[("S_gen", "avant")] + 1e-12).sum())
(WS / "tableaux_etape2" / "complements_reaffectation.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
