"""Fixed-plan effect of the local admission capability (D vs E), and D/E
against A/B/C on the same 8 plans. Writes tableaux_etape2/tab_capacite.tex
and capacite_DE.json."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[1]
E = WS / "chantier_A_colab" / "resultats_wsl" / "etape2_300x120"
T = WS / "tableaux_etape2"
NM = {"A_dqn": "A", "B_deterministic_local": "B", "C_adaptive_reauth": "C",
      "D_store_forward": "D", "E_reject_disconnected": "E"}
de = pd.read_csv(E / "croisement_DE" / "croisement_DE.csv")
abc = pd.read_csv(E / "croisement" / "croisement.csv")
dd = pd.read_csv(E / "croisement_DE" / "decisions_D_vs_E.csv")
cr = pd.concat([abc, de], ignore_index=True)
cr["o"], cr["p"] = cr.plan_origine.map(NM), cr.politique_executante.map(NM)
plans = [(int(r.scenario_seed), r.plan) for r in dd.itertuples()]
lab = {(1000, "B"): "B/C"}


def v(s, o, p, c):
    return float(cr[(cr.scenario_seed == s) & (cr.o == o) & (cr.p == p)][c].iloc[0])


out = {"plans": []}
lignes = []
for s, o in plans:
    row = {"scenario": s, "plan": lab.get((s, o), o)}
    for p in "ABCDE":
        row[f"S_crit_{p}"] = v(s, o, p, "S_crit")
        row[f"S_gen_{p}"] = v(s, o, p, "S_gen")
    r = dd[(dd.scenario_seed == s) & (dd.plan == o)].iloc[0]
    row["admission_differs"] = int(r.admission_differs)
    row["of_which_legit"] = int(r.of_which_legit)
    row["of_which_legit_critical"] = int(r.of_which_legit_critical)
    row["of_which_spoofed"] = int(r.of_which_spoofed)
    row["on_time_D_not_E_crit"] = int(r.on_time_D_not_E_crit)
    row["on_time_E_not_D_crit"] = int(r.on_time_E_not_D_crit)
    out["plans"].append(row)
    lignes.append(f"{s} & {row['plan']} & "
                  + " & ".join(f"${row['S_crit_' + p]:.3f}$" for p in "ABCDE")
                  + f" & ${row['S_crit_D'] - row['S_crit_E']:+.3f}$"
                  + f" & {row['admission_differs']} ({row['of_which_spoofed']}) \\\\")
(T / "tab_capacite.tex").write_text("\n".join(lignes) + "\n\\bottomrule%", encoding="utf-8")

P = pd.DataFrame(out["plans"])
gap = P.S_crit_D - P.S_crit_E
out["D_minus_E_S_crit"] = {"mean": float(gap.mean()), "min": float(gap.min()),
                           "max": float(gap.max()),
                           "n_positive": int((gap > 1e-9).sum()),
                           "n_zero": int((gap.abs() <= 1e-9).sum()),
                           "n_negative": int((gap < -1e-9).sum())}
gs = P.S_gen_D - P.S_gen_E
out["D_minus_E_S_gen"] = {"mean": float(gs.mean()), "n_positive": int((gs > 1e-9).sum()),
                          "n_zero": int((gs.abs() <= 1e-9).sum())}
out["means_S_crit"] = {p: float(P[f"S_crit_{p}"].mean()) for p in "ABCDE"}
out["means_S_gen"] = {p: float(P[f"S_gen_{p}"].mean()) for p in "ABCDE"}
out["admissions_differing_total"] = int(P.admission_differs.sum())
out["of_which_spoofed_total"] = int(P.of_which_spoofed.sum())
out["of_which_legit_total"] = int(P.of_which_legit.sum())
out["of_which_legit_critical_total"] = int(P.of_which_legit_critical.sum())
out["crit_on_time_D_not_E_total"] = int(P.on_time_D_not_E_crit.sum())
out["crit_on_time_E_not_D_total"] = int(P.on_time_E_not_D_crit.sum())
best_rule = P[["S_crit_B", "S_crit_C"]].max(axis=1)
out["D_vs_best_rule_S_crit"] = {
    "n_D_higher": int((P.S_crit_D > best_rule + 1e-9).sum()),
    "n_equal": int(((P.S_crit_D - best_rule).abs() <= 1e-9).sum()),
    "n_D_lower": int((P.S_crit_D < best_rule - 1e-9).sum())}
best_abc = P[["S_crit_A", "S_crit_B", "S_crit_C"]].max(axis=1)
out["D_vs_best_ABC_S_crit"] = {
    "n_D_higher": int((P.S_crit_D > best_abc + 1e-9).sum()),
    "n_equal": int(((P.S_crit_D - best_abc).abs() <= 1e-9).sum()),
    "n_D_lower": int((P.S_crit_D < best_abc - 1e-9).sum())}
out["E_lowest_on"] = int((P.S_crit_E <= P[[f"S_crit_{p}" for p in "ABCD"]].min(axis=1) + 1e-9).sum())
(T / "capacite_DE.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "plans"}, indent=2))
print(P.round(3).to_string(index=False))
