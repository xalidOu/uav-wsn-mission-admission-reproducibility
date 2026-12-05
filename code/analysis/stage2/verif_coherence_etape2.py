"""Check that every Stage-2 figure cited in article.tex equals the data.

Each expected string is computed from the verified outputs and rounded the
way the text states it; the check fails if the string is absent from the tex.
"""
import json
import sys
from pathlib import Path

import pandas as pd

WS = Path(__file__).resolve().parents[1]
# Default: the project manuscript; an optional argument checks another copy
# (e.g. the self-contained source).
TEX_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else WS.parent / "05_manuscrit" / "article.tex"
TEX = TEX_PATH.read_text(encoding="utf-8")
print(f"manuscript checked: {TEX_PATH}")
R = json.loads((WS / "tableaux_etape2" / "resume_etape2.json").read_text())
C = json.loads((WS / "tableaux_etape2" / "complements_croisement.json").read_text())
V = json.loads((WS / "chantier_A_colab" / "resultats_wsl" / "etape2_300x120"
                / "verification.json").read_text())
m, P, pl = R["means_over_distinct_plans"], R["partition"], R["plans_both_budgets"]
VR = json.loads((WS / "chantier_A_colab" / "resultats_wsl" / "etape2_300x120"
                 / "verification_reaffectation.json").read_text())
FR = VR["figures"]
CR = json.loads((WS / "tableaux_etape2" / "complements_reaffectation.json").read_text())
DE = json.loads((WS / "tableaux_etape2" / "capacite_DE.json").read_text())
VDE = json.loads((WS / "chantier_A_colab" / "resultats_wsl" / "etape2_300x120"
                  / "croisement_DE" / "verification_DE.json").read_text())
S168 = json.loads((WS / "tableaux_etape2" / "suivi_168.json").read_text())
W7 = json.loads((WS / "tableaux_etape2" / "pourquoi_7_sur_90.json").read_text())
# Text with line breaks and repeated spaces collapsed, for phrase checks.
TEXN = " ".join(TEX.split()).lower()

checks = [
    ("mean S_crit A", f"{m['S_crit']['A']:.4f}"),
    ("mean S_crit B/C", f"{m['S_crit']['B']:.4f}"),
    ("mean S_gen A", f"{m['S_gen']['A']:.4f}"),
    ("mean S_gen B/C", f"{m['S_gen']['B']:.4f}"),
    ("tactical rounds A", f"{m['n_reauth_tactical']['A']:.2f}"),
    ("tactical rounds B", f"{m['n_reauth_tactical']['B']:.2f}"),
    ("tactical rounds C", f"{m['n_reauth_tactical']['C']:.2f}"),
    ("auth time A", f"{m['auth_total_s']['A']:.2f}"),
    ("auth time B", f"{m['auth_total_s']['B']:.2f}"),
    ("strategic cost", f"{C['auth_strat_s_mean']:.2f}"),
    ("refusals A", f"{m['echec_L_refus_politique_reseau']['A']:.2f}"),
    ("refusals B", f"{m['echec_L_refus_politique_reseau']['B']:.2f}"),
    ("late A", f"{m['echec_L_livre_en_retard']['A']:.2f}"),
    ("late B", f"{m['echec_L_livre_en_retard']['B']:.2f}"),
    ("gap on A plans", f"{C['mean_gap_on_A_plans']:+.3f}"),
    ("gap on rule plans", f"{C['mean_gap_on_rule_plans']:.3f}"),
    ("non-collected per plan", f"{P['L']['nc_mean']:.1f}"),
    ("non-collected % of L", f"{P['L']['nc_pct_pop']:.1f}"),
    ("|L| total", str(P["L"]["n_pop_total"])),
    ("|LC| total", str(P["LC"]["n_pop_total"])),
    ("unusable link % nc", f"{P['L']['lien_inexploitable']['pct_nc']:.1f}"),
    ("destroyed % nc", f"{P['L']['relais_detruit']['pct_nc']:.1f}"),
    ("budget % nc", f"{P['L']['budget_epuise']['pct_nc']:.1f}"),
    ("LC non-collected %", f"{P['LC']['nc_pct_pop']:.1f}"),
    ("LC unusable % nc", f"{P['LC']['lien_inexploitable']['pct_nc']:.1f}"),
    ("LC budget % nc", f"{P['LC']['budget_epuise']['pct_nc']:.1f}"),
    ("assignment total %", f"{P['L']['lien_inexploitable']['pct_nc'] + P['L']['relais_detruit']['pct_nc']:.1f}"),
    ("LC radio losses", str(R["radio"]["LC_nc_no_usable_link"])),
    ("mean S_crit gain", f"{pl['mean_gain_pts']:.1f}"),
    ("max S_crit gain", f"{pl['max_gain_pts']:.1f}"),
    ("S_crit min", f"{pl['S_crit_300x120_min_max'][0]:.2f}"),
    ("S_crit max", f"{pl['S_crit_300x120_min_max'][1]:.2f}"),
    ("energy margin min", f"{pl['energy_margin_pct_min_max'][0]:.1f}"),
    ("energy margin max", f"{pl['energy_margin_pct_min_max'][1]:.1f}"),
    ("diagonal reports checked", str(V["R1_diagonal_reports_checked"])),
    ("repair: to repair per plan", f"{FR['a_reparer_par_plan']:.1f}"),
    ("repair: S_gen before", f"{FR['S_gen_avant']:.3f}"),
    ("repair: S_gen after", f"{FR['S_gen_apres']:.3f}"),
    ("repair: S_crit before", f"{FR['S_crit_avant']:.3f}"),
    ("repair: S_crit after", f"{FR['S_crit_apres']:.3f}"),
    ("repair: gross gain", f"{FR['reparation']['gain_brut']:.2f}"),
    ("repair: indirect losses/plan", f"{FR['reparation']['pertes_indirectes_par_plan']:.2f}"),
    ("repair: indirect losses total", str(FR["reparation"]["pertes_indirectes_total"])),
    ("repair: of which critical", str(FR["reparation"]["pertes_indirectes_critiques"])),
    ("repair: net L", f"{FR['reparation']['net']:.2f}"),
    ("repair: net LC", f"{CR['LC']['net']:.2f}"),
    ("repair: LC gained", f"{CR['LC']['reaff_gained']:.2f}"),
    ("repair: LC lost", f"{CR['LC']['nonreaff_lost']:.2f}"),
    ("repair: plans S_gen up", str(CR["plans_S_gen_up"])),
    ("repair: plans S_crit down", str(CR["plans_S_crit_down"])),
    ("repair: plans S_crit up", str(CR["plans_S_crit_up"])),
    ("repair: mean entrants ahead", f"{VR['indirect_nc_mean_entrants_ahead']:.1f}"),
    ("repair: airtime ahead", f"{VR['indirect_nc_mean_airtime_ahead_s']:.1f}"),
    ("V1: refusals %", f"{FR['v1']['rho4']['refus_pct']:.1f}"),
    ("V1: net", f"{FR['v1']['rho4']['net']:.2f}"),
    ("168: collected after", f"\\num{{{S168['collected_after']}}}"),
    ("168: on time after", f"\\num{{{S168['on_time_after']}}}"),
    ("168: still not collected", f"\\num{{{S168['outcomes_after']['non_collecte']}}}"),
    ("168: slot after deadline", f"\\num{{{W7['slot_after_deadline']}}}"),
    ("168: slot before deadline", f"\\num{{{W7['slot_before_deadline']}}}"),
    ("168: late, slot before", f"\\num{{{W7['late_slot_before']}}}"),
    ("168: refused, slot before", f"\\num{{{W7['refused_slot_before']}}}"),
    ("D-E: mean S_crit gap", f"{DE['D_minus_E_S_crit']['mean']:.3f}"),
    ("D-E: max S_crit gap", f"{DE['D_minus_E_S_crit']['max']:.3f}"),
    ("D-E: differing admissions", str(DE["admissions_differing_total"])),
    ("D-E: of which legit", str(DE["of_which_legit_total"])),
    ("D-E: of which critical", str(DE["of_which_legit_critical_total"])),
    ("D-E: forged", str(DE["of_which_spoofed_total"])),
    ("D-E: critical on time D not E", str(DE["crit_on_time_D_not_E_total"])),
]
logic = [
    ("no admissible plan", not pl["admissible_any"]),
    ("8 distinct plans", R["n_distinct_plans"] == 8),
    ("B=C plans only in 1000", R["B_C_identical_plans"] == {"1000": True, "1001": False, "1002": False}),
    ("A strictly better on 2", C["counts"]["A_better"] == 2),
    ("rules strictly better on 2", C["counts"]["rules_better"] == 2),
    ("ties on 4", C["counts"]["equal"] == 4),
    ("DQN best on own plan in 1 of 3",
     sum(d["best"] == ["A"] for d in R["own_plan_S_crit"].values()) == 1),
    ("B=C S_crit at fixed plan", C["B_equals_C_S_crit_every_plan"]),
    ("energy/duration identical", C["energy_duration_identical"]),
    ("fewer rounds 8/8", C["direction_A_vs_B"]["fewer_tact_rounds"] == "8/8"),
    ("more refusals 8/8", C["direction_A_vs_B"]["more_refusals"] == "8/8"),
    ("late fewer-or-equal 7/8", C["direction_A_vs_B"]["fewer_or_equal_late"] == "7/8"),
    ("radio: no LC without link", R["radio"]["LC_without_any_usable_link"] == 0),
    ("radio: all link losses had alternative",
     R["radio"]["LC_nc_no_usable_link"] == R["radio"]["of_which_had_usable_alternative"]),
    ("R1 0 mismatch", V["R1_diagonal_trace_mismatches"] == 0),
    ("R1 scores 9/9", V["R1_scores_reproduced"] == "9/9"),
    ("R2 counts 30/30", V["R2_counts_consistent"] == "30/30"),
    ("K1 before-replay vs run 0 mismatch", VR["K1_before_vs_run_mismatches"] == 0),
    ("K2 instrumented replays 0 mismatch", VR["K2_replay_mismatches"] == 0),
    ("V1 replay assert passed", VR["V1_original_replay_assert"] == "passed"),
    ("every sensor to repair had an alternative", FR["a_reparer_avec_alternative_pct"] == 100.0),
    ("all indirect losses are non-collection",
     FR["reparation"]["pertes_indirectes_non_collecte"] == FR["reparation"]["pertes_indirectes_total"]),
    ("no reverse transition", FR["reparation"]["non_reaffectes"]["gagnes"] == 0
     and FR["reparation"]["reaffectes"]["perdus"] == 0),
    ("all 28 served before / not after / entrant ahead",
     VR["indirect_nc_served_before_by_reconstruction"] == VR["indirect_nc_cases"]
     == VR["indirect_nc_not_served_after_by_reconstruction"]
     == VR["indirect_nc_with_reassigned_ahead"] == 28),
    ("V1 removes indirect losses", FR["v1"]["rho4"]["pertes_indirectes"] == 0),
    ("S_crit unchanged on 8 plans",
     15 - CR["plans_S_crit_down"] - CR["plans_S_crit_up"] == 8),
    ("168 identified exactly", S168["n_reports"] == 168 and S168["all_repaired"]),
    ("168 none collected before", S168["collected_before"] == 0),
    ("D/E own-plan replays 0 mismatch", all(v == 0 for v in VDE["C0_own_plan_mismatches"].values())),
    ("D/E identical except admission", VDE["C1_D_E_identical_except_admission"]),
    ("D>E on 6, = on 2, < on 0", DE["D_minus_E_S_crit"]["n_positive"] == 6
     and DE["D_minus_E_S_crit"]["n_zero"] == 2 and DE["D_minus_E_S_crit"]["n_negative"] == 0),
    ("critical on time E not D = 0", DE["crit_on_time_E_not_D_total"] == 0),
    ("D vs best ABC: 6 equal, 2 lower, 0 higher", DE["D_vs_best_ABC_S_crit"] ==
     {"n_D_higher": 0, "n_equal": 6, "n_D_lower": 2}),
    # The 168 critical reports: the two delays partition the 90 collected.
    ("168: 90 = slot after + slot before",
     W7["slot_after_deadline"] + W7["slot_before_deadline"] == W7["collected"]
     == S168["collected_after"]),
    ("168: slot before = on time + late + refused",
     W7["on_time_with_slot_before"] + W7["late_slot_before"] + W7["refused_slot_before"]
     == W7["slot_before_deadline"]),
    ("168: every on-time report had its slot before the deadline",
     W7["on_time_with_slot_before"] == W7["on_time"] == S168["on_time_after"]),
    ("168: late split sums to the outcome count",
     W7["late_slot_after"] + W7["late_slot_before"] == S168["outcomes_after"]["livre_en_retard"]),
    ("168: refused split sums to the outcome count",
     W7["refused_slot_after"] + W7["refused_slot_before"]
     == S168["outcomes_after"]["refus_politique_reseau"]),
    ("168: slot after deadline = late + refused only",
     W7["late_slot_after"] + W7["refused_slot_after"] == W7["slot_after_deadline"]),
    ("168: collected + not collected = 168",
     S168["collected_after"] + S168["outcomes_after"]["non_collecte"] == 168),
]

# Wording rules: required phrases (with the minimum number of occurrences)
# and phrases that must not appear.
phrases = [
    ("threshold sentence (abstract, results, discussion, conclusion)",
     "no admissible plan was found on the three scenarios at the two optimisation budgets tested", 4),
    ("D reaches best of A/B/C on six of eight (results, discussion, conclusion)",
     "on six of the eight fixed plans", 3),
    ("D/E isolates the admission right", "isolates the admission right", 1),
    ("abstract: learned vs rules tied to critical service on the eight plans",
     "replaying five policies on eight fixed plans separates plan from policy", 1),
    ("abstract: learned vs rules measured on critical service",
     "across these plans the learned policy shows no consistent advantage "
     "in critical service over the rule-based policies", 1),
]
forbidden = ["learning adds nothing", "archived campaign", "before any use",
             "early formulation", "published values", "published box",
             "published figures", "out of reach of this fleet",
             "shows no general advantage over hand-written rules"]
import re as _re
_abs = _re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", TEX, _re.S).group(1)
_abs = _re.sub(r"\\SI\{([^}]*)\}\{\\kilo\\metre\}", r"\1 km", _abs)
_abs = _re.sub(r"\\SI\{([^}]*)\}\{\\percent\}", r"\1%", _abs)
_abs = _re.sub(r"\\num\{([^}]*)\}", r"\1", _abs)
_abs = _re.sub(r"\\texttimes\\ ?", "x ", _abs).replace("~", " ")
_abs = _re.sub(r"[\\$]", "", _abs)
n_words = len([w for w in _abs.split() if _re.search(r"\w", w)])
logic.append((f"abstract length {n_words} <= 250 words", n_words <= 250))
for name, phrase, n in phrases:
    k = TEXN.count(phrase)
    logic.append((f"{name}: {k} >= {n}", k >= n))
for phrase in forbidden:
    logic.append((f"absent: '{phrase}'", phrase not in TEXN))
bad = 0
for name, s in checks:
    ok = s.lstrip("+") in TEX
    bad += not ok
    print(f"{'OK ' if ok else 'ABSENT'}  {name:28s} {s}")
for name, ok in logic:
    bad += not ok
    print(f"{'OK ' if ok else 'FAUX  '}  {name}")
print(f"\n{len(checks) + len(logic) - bad}/{len(checks) + len(logic)} controles conformes")
sys.exit(1 if bad else 0)
