"""Stage-2 tables at the 300 x 120 budget, from the verified diagnostics.

Input : chantier_A_colab/resultats_wsl/etape2_300x120/   (pulled from WSL)
        chantier_A_colab/resultats_wsl/gen300_pop120_scrit0.70/reopt_stage2_merged.csv
Output: tableaux_etape2/  tab_non_collecte.tex, tab_croisement.tex,
        tab_plan_par_plan.tex, tab_etape2_plans.tex, resume_etape2.json
No number is retyped: every cell is written from the CSVs.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[1]
E = WS / "chantier_A_colab" / "resultats_wsl" / "etape2_300x120"
RUN = WS / "chantier_A_colab" / "resultats_wsl" / "gen300_pop120_scrit0.70"
ARCH = WS.parent / "03_donnees" / "reopt_corrected.csv"
T = WS / "tableaux_etape2"
T.mkdir(exist_ok=True)
NM = {"A_dqn": "A", "B_deterministic_local": "B", "C_adaptive_reauth": "C",
      "D_store_forward": "D", "E_reject_disconnected": "E"}
R = {}


def ecrire(nom, lignes):
    (T / nom).write_text("\n".join(lignes) + "\n\\bottomrule%", encoding="utf-8")


# ---- distinct plans: compare decision vectors, not outputs ----------------
sols = json.loads((E / "solutions.json").read_text())
X = {(s["scenario_seed"], NM[s["policy"]]): np.array(s["x"]) for s in sols}
ident = {s: bool(np.array_equal(X[(s, "B")], X[(s, "C")])) for s in (1000, 1001, 1002)}
R["B_C_identical_plans"] = {str(k): v for k, v in ident.items()}

# ---- crossing -------------------------------------------------------------
cr = pd.read_csv(E / "croisement" / "croisement.csv")
cr["o"] = cr.plan_origine.map(NM)
cr["p"] = cr.politique_executante.map(NM)
PLANS = [(s, o) for s in (1000, 1001, 1002) for o in "ABC"
         if not (o == "C" and ident[s])]
R["n_distinct_plans"] = len(PLANS)


def val(s, o, p, col):
    return float(cr[(cr.scenario_seed == s) & (cr.o == o) & (cr.p == p)][col].iloc[0])


def moy(p, col):
    return float(np.mean([val(s, o, p, col) for s, o in PLANS]))


RANG = [(r"$S_{\mathrm{crit}}$", "S_crit", "%.4f"),
        (r"$S_{\mathrm{gen}}$", "S_gen", "%.4f"),
        ("tactical authentication rounds", "n_reauth_tactical", "%.2f"),
        ("total authentication time (s)", "auth_total_s", "%.2f"),
        ("authentication, \\% of presence budget", "auth_pct_budget", "%.2f"),
        ("non-collections in $\\mathcal{L}$", "echec_L_non_collecte", "%.1f"),
        ("late deliveries in $\\mathcal{L}$", "echec_L_livre_en_retard", "%.2f"),
        ("admission refusals in $\\mathcal{L}$", "echec_L_refus_politique_reseau", "%.2f"),
        ("max per-drone energy (kJ)", "e_uav_max_J", None),
        ("mission duration (s)", "mission_time_s", "%.1f")]
lignes, means = [], {}
for lab, col, fmt in RANG:
    v = [moy(p, col) for p in "ABC"]
    means[col] = dict(zip("ABC", v))
    if col == "e_uav_max_J":
        v, fmt = [x / 1e3 for x in v], "%.1f"
    lignes.append(f"{lab} & " + " & ".join(f"${fmt % x}$" for x in v) + r" \\")
ecrire("tab_croisement.tex", lignes)
R["means_over_distinct_plans"] = means

# plan by plan, at fixed plan: winner on S_crit (ties allowed)
lignes, wins, rows = [], {"A": 0, "B": 0, "C": 0}, []
ties = 0
for s, o in PLANS:
    sc = {p: val(s, o, p, "S_crit") for p in "ABC"}
    sg = {p: val(s, o, p, "S_gen") for p in "ABC"}
    best = max(sc.values())
    w = [p for p in "ABC" if np.isclose(sc[p], best)]
    if len(w) == 1:
        wins[w[0]] += 1
    else:
        ties += 1
    et = "B/C" if (o in "BC" and ident[s]) else o
    rows.append({"scenario": s, "plan": et, **{f"S_crit_{p}": sc[p] for p in "ABC"},
                 **{f"S_gen_{p}": sg[p] for p in "ABC"}, "best": "/".join(w)})
    cells = ["$%.3f$" % sc[p] for p in "ABC"]   # best named in the last column, no bold
    lignes.append(f"{s} & {et} & " + " & ".join(cells) + " & "
                  + " & ".join("$%.3f$" % sg[p] for p in "ABC")
                  + f" & {'/'.join(w) if len(w) < 3 else 'tie'} \\\\")
ecrire("tab_plan_par_plan.tex", lignes)
R["fixed_plan_S_crit"] = {"wins": wins, "ties": ties, "plans": rows}

# own-plan (diagonal) comparison per scenario
diag = {}
for s in (1000, 1001, 1002):
    d = {o: val(s, o, o, "S_crit") for o in "ABC"}
    best = max(d.values())
    diag[str(s)] = {"S_crit": d, "best": [o for o in "ABC" if np.isclose(d[o], best)]}
R["own_plan_S_crit"] = diag

# effect of the policy at fixed plan: A minus best of B/C, per distinct plan
R["A_minus_best_rule_S_crit"] = {f"{s}_{o}": val(s, o, "A", "S_crit")
                                 - max(val(s, o, "B", "S_crit"), val(s, o, "C", "S_crit"))
                                 for s, o in PLANS}

# ---- non-collection partition (15 plans) ---------------------------------
dp = pd.read_csv(E / "diag_partition.csv")
lignes, part = [], {}
for pop, lab in (("L", r"all legitimate reports $\mathcal{L}$"),
                 ("LC", r"critical legitimate reports $\mathcal{L}\cap\mathcal{C}$")):
    s = dp[dp.population == pop]
    tot, npop = s.n_non_collecte.sum(), s.n_pop.sum()
    part[pop] = {"n_pop_total": int(npop), "n_pop_mean": float(s.n_pop.mean()),
                 "nc_mean": float(s.n_non_collecte.mean()),
                 "nc_pct_pop": 100 * tot / npop}
    lignes.append(r"\emph{%s} & & & \\" % lab)
    for c, l2 in (("relais_detruit", "assignment to a destroyed relay"),
                  ("lien_inexploitable", "assignment to an unusable link"),
                  ("budget_epuise", "exhausted presence budget")):
        part[pop][c] = {"mean": float(s[c].mean()), "pct_nc": 100 * s[c].sum() / tot,
                        "pct_pop": 100 * s[c].sum() / npop}
        lignes.append(r"\quad %s & %.2f & \SI{%.1f}{\percent} & \SI{%.1f}{\percent} \\"
                      % (l2, s[c].mean(), 100 * s[c].sum() / tot, 100 * s[c].sum() / npop))
    lignes.append(r"\quad total not collected & %.2f & "
                  r"\SI{100}{\percent} & \SI{%.1f}{\percent} \\"
                  % (s.n_non_collecte.mean(), 100 * tot / npop))
    if pop == "L":
        lignes.append(r"\midrule")
ecrire("tab_non_collecte.tex", lignes)
R["partition"] = part
R["LC_sizes"] = sorted(set(int(x) for x in dp[dp.population == "LC"].n_pop))
rc = pd.read_csv(E / "verification_couverture_radio.csv")
R["radio"] = {k: int(rc[k].sum()) for k in rc.columns[2:]}

# ---- the 15 plans: S_crit at both budgets ---------------------------------
mg = pd.read_csv(RUN / "reopt_stage2_merged.csv")
ar = pd.read_csv(ARCH).set_index(["scenario_seed", "policy"])
lignes, plans = [], []
for s in (1000, 1001, 1002):
    cells = []
    for pol in NM:
        new = float(mg[(mg.scenario_seed == s) & (mg.policy == pol)].sol_S_crit.iloc[0])
        old = float(ar.loc[(s, pol)].sol_S_crit)
        plans.append({"seed": s, "policy": NM[pol], "S_crit_40x80": old, "S_crit_300x120": new})
        cells.append(f"${new:.3f}$ $({old:.3f})$")
    lignes.append(f"{s} & " + " & ".join(cells) + r" \\")
ecrire("tab_etape2_plans.tex", lignes)
pl = pd.DataFrame(plans)
R["plans_both_budgets"] = {
    "admissible_any": bool((mg.feasible_found).any()),
    "S_crit_300x120_min_max": [float(pl.S_crit_300x120.min()), float(pl.S_crit_300x120.max())],
    "S_crit_40x80_min_max": [float(pl.S_crit_40x80.min()), float(pl.S_crit_40x80.max())],
    "mean_gain_pts": float(100 * (pl.S_crit_300x120 - pl.S_crit_40x80).mean()),
    "min_gain_pts": float(100 * (pl.S_crit_300x120 - pl.S_crit_40x80).min()),
    "max_gain_pts": float(100 * (pl.S_crit_300x120 - pl.S_crit_40x80).max()),
    "energy_margin_pct_min_max": [float(100 * (-mg.sol_g_energy).min() / 250e3),
                                  float(100 * (-mg.sol_g_energy).max() / 250e3)]}
(T / "resume_etape2.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
print(json.dumps({k: R[k] for k in R if k != "fixed_plan_S_crit"}, indent=1))
print(pd.DataFrame(rows).round(4).to_string(index=False))
print("wins", wins, "ties", ties)
