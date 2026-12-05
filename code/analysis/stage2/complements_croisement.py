"""Extra figures for section 6.6, from the verified crossing (8 distinct plans)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[1]
E = WS / "chantier_A_colab" / "resultats_wsl" / "etape2_300x120"
NM = {"A_dqn": "A", "B_deterministic_local": "B", "C_adaptive_reauth": "C"}
cr = pd.read_csv(E / "croisement" / "croisement.csv")
cr["o"], cr["p"] = cr.plan_origine.map(NM), cr.politique_executante.map(NM)
sols = json.loads((E / "solutions.json").read_text())
X = {(s["scenario_seed"], NM.get(s["policy"])): np.array(s["x"]) for s in sols}
ident = {s: np.array_equal(X[(s, "B")], X[(s, "C")]) for s in (1000, 1001, 1002)}
PLANS = [(s, o) for s in (1000, 1001, 1002) for o in "ABC" if not (o == "C" and ident[s])]


def v(s, o, p, c):
    return float(cr[(cr.scenario_seed == s) & (cr.o == o) & (cr.p == p)][c].iloc[0])


out = {}
out["auth_strat_s_mean"] = float(np.mean([v(s, o, "A", "auth_strat_s") for s, o in PLANS]))
out["strat_identical_across_policies"] = all(
    np.isclose(v(s, o, "A", "auth_strat_s"), v(s, o, p, "auth_strat_s"))
    for s, o in PLANS for p in "BC")
out["B_equals_C_S_crit_every_plan"] = all(
    np.isclose(v(s, o, "B", "S_crit"), v(s, o, "C", "S_crit")) for s, o in PLANS)
out["B_equals_C_S_gen_every_plan"] = all(
    np.isclose(v(s, o, "B", "S_gen"), v(s, o, "C", "S_gen")) for s, o in PLANS)
out["energy_duration_identical"] = all(
    np.isclose(v(s, o, "A", c), v(s, o, p, c))
    for s, o in PLANS for p in "BC" for c in ("e_uav_max_J", "mission_time_s"))
# direction of the resource trade-off, plan by plan, A vs B
dirs = []
for s, o in PLANS:
    dirs.append({"plan": f"{s}{o}",
                 "fewer_tact_rounds": v(s, o, "A", "n_reauth_tactical") < v(s, o, "B", "n_reauth_tactical"),
                 "more_refusals": v(s, o, "A", "echec_L_refus_politique_reseau") >= v(s, o, "B", "echec_L_refus_politique_reseau"),
                 "fewer_or_equal_late": v(s, o, "A", "echec_L_livre_en_retard") <= v(s, o, "B", "echec_L_livre_en_retard")})
d = pd.DataFrame(dirs)
out["direction_A_vs_B"] = {c: f"{int(d[c].sum())}/{len(d)}" for c in d.columns[1:]}
# S_crit gap A - best rule, by plan origin
gap = {f"{s}{o}": v(s, o, "A", "S_crit") - max(v(s, o, "B", "S_crit"), v(s, o, "C", "S_crit"))
       for s, o in PLANS}
out["gap_A_minus_rule_S_crit"] = {k: round(x, 4) for k, x in gap.items()}
out["mean_gap_on_A_plans"] = float(np.mean([gap[f"{s}A"] for s in (1000, 1001, 1002)]))
out["mean_gap_on_rule_plans"] = float(np.mean([g for k, g in gap.items() if not k.endswith("A")]))
out["counts"] = {"A_better": sum(g > 1e-9 for g in gap.values()),
                 "rules_better": sum(g < -1e-9 for g in gap.values()),
                 "equal": sum(abs(g) <= 1e-9 for g in gap.values())}
out["A_better_plans"] = [k for k, g in gap.items() if g > 1e-9]
out["rules_better_plans"] = [k for k, g in gap.items() if g < -1e-9]
gs = {f"{s}{o}": v(s, o, "A", "S_gen") - v(s, o, "B", "S_gen") for s, o in PLANS}
out["counts_S_gen"] = {"A_better": sum(g > 1e-9 for g in gs.values()),
                       "rules_better": sum(g < -1e-9 for g in gs.values()),
                       "equal": sum(abs(g) <= 1e-9 for g in gs.values())}
(WS / "tableaux_etape2" / "complements_croisement.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
