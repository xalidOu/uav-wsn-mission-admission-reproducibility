#!/usr/bin/env python3
"""Check every number of the abstract, and the hypervolume figures of
Appendix B and the authentication shares of the conclusion, against the data.

    python check_key_numbers.py <root>

<root> is the authors' project folder, or build/workspace/ of the
reproducibility package (same layout). Each number is recomputed from the
saved results or from the outputs regenerated from them, formatted as the
article prints it, and looked for in the relevant part of article.tex.
Exits 1 if any number differs.
"""
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1]).resolve()
REV = root / "2026_11_15_revision_Q1"
tex = (root / "05_manuscrit" / "article.tex").read_text(encoding="utf-8")
flat = lambda s: " ".join(s.split())                       # noqa: E731
abstract = flat(re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1))
appendix_b = flat(re.search(r"\\paragraph\{Recomputing hypervolume\}(.*?)\\end\{table\}", tex, re.S).group(1))
conclusion = flat(re.search(r"\\section\{Conclusion\}(.*?)\\section\*\{Data availability\}", tex, re.S).group(1))

runs = pd.read_csv(root / "results_final" / "results.csv")
heldout = pd.read_csv(REV / "tableaux_statistiques" / "T5_exactitude_in_vs_held_out.csv").set_index("variant")
s2 = json.loads((REV / "tableaux_etape2" / "resume_etape2.json").read_text(encoding="utf-8"))
de = json.loads((REV / "tableaux_etape2" / "capacite_DE.json").read_text(encoding="utf-8"))
omn = pd.read_csv(REV / "chantier_B_omnetpp" / "fanet_validation_300x120" / "comparaison.csv")
hv = pd.read_csv(root / "03_donnees" / "verif_hypervolume.csv")
params = (root / "03_donnees" / "table_hyperparams.tex").read_text(encoding="utf-8")
M = int(re.search(r"Rendezvous points \$M\$ & (\d+)", params).group(1))
destroyed = int(re.search(r"RPs destroyed by quake & (\d+)", params).group(1)) / 100

hv_mean = runs.groupby("variant").hv.mean()
part = s2["partition"]["L"]
assignment = part["relais_detruit"]["pct_nc"] + part["lien_inexploitable"]["pct_nc"]
shift = 100 * (hv.hv_recalcule - hv.hv_historique) / hv.hv_historique
gap = hv.ecart_max_boite_campagne.max()
mant, expo = f"{gap:.1e}".split("e")
auth = s2["means_over_distinct_plans"]["auth_pct_budget"]

checks = [
    # (where, label, text expected in that part, condition on the data)
    ("abstract", "share of sampled instants with a route to the base",
     r"\SI{%.0f}{\percent} of the sampled instants" % (100 * runs.fanet_conn_frac.mean()), True),
    ("abstract", "rendezvous points served while disconnected",
     r"\num{%.0f} of the \num{%d} working rendezvous" % (runs.n_rp_disconnected.mean(),
                                                          M - math.floor(destroyed * M)), True),
    ("abstract", "matched scenarios", r"\num{%d} matched scenarios" % runs.seed.nunique(), True),
    ("abstract", "hypervolume, vanilla NSGA-III", "$%.3f$" % hv_mean["baseline_nsga3"], True),
    ("abstract", "hypervolume, full method", "$%.3f$" % hv_mean["enhanced"], True),
    ("abstract", "held-out accuracy, vanilla NSGA-III",
     r"\SI{%.1f}{\percent}" % (100 * heldout.loc["baseline_nsga3", "accuracy_held_out"]), True),
    ("abstract", "held-out accuracy, full method",
     r"\SI{%.1f}{\percent}" % (100 * heldout.loc["enhanced", "accuracy_held_out"]), True),
    ("abstract", "no admissible plan", "No admissible plan was found",
     not s2["plans_both_budgets"]["admissible_any"]),
    ("abstract", "legitimate reports never collected",
     r"\SI{%.0f}{\percent} of the expected legitimate" % part["nc_pct_pop"], True),
    ("abstract", "assignment share of the losses (three quarters)", "three quarters of them from sensors",
     70 <= assignment <= 80),
    ("abstract", "distinct fixed plans", "eight fixed plans", s2["n_distinct_plans"] == 8),
    ("abstract", "D - E, mean over the eight plans (percentage points)",
     r"\num{%.1f}~percentage points on average over the eight plans"
     % (100 * de["D_minus_E_S_crit"]["mean"]),
     de["D_minus_E_S_crit"]["n_negative"] == 0
     and sum(de["D_minus_E_S_crit"][k] for k in ("n_positive", "n_zero", "n_negative")) == 8),
    ("abstract", "packet-level plans", "On five Stage-2 plans", len(omn) == 5),
    ("abstract", "packet-level agreement, mean of the five plans",
     r"\SI{%.1f}{\percent} of probed instants" % (100 * omn.agreement.mean()), True),
    ("Appendix B", "runs", r"\num{%d} runs" % hv.n_graines.sum(), True),
    ("Appendix B", "released fronts", r"\num{%d} final fronts" % hv.n_fronts_presents.sum(), True),
    ("Appendix B", "runs without a front", r"other \num{%d}" % hv.n_sans_front.sum(),
     bool(hv.hv_sans_front_tous_nuls.all())),
    ("Appendix B", "largest gap in the campaign box", r"$%s\times10^{%d}$" % (mant, int(expo)), True),
    ("Appendix B", "shift with a final-front box",
     r"\SIrange{%.2f}{%.2f}{\percent}" % (shift.min(), shift.max()), True),
    ("Appendix B", "ordering unchanged", "ordering of the ten variants unchanged",
     bool((hv.rang_historique == hv.rang_recalcule).all())),
    ("conclusion", "authentication share of the presence budget, learned policy",
     r"\SI{%.1f}{\percent}" % auth["A"], True),
    ("conclusion", "authentication share of the presence budget, rule B",
     r"\SI{%.1f}{\percent}" % auth["B"], True),
    ("conclusion", "exhausted budgets, share of non-collections",
     r"\SI{%.1f}{\percent}" % part["budget_epuise"]["pct_nc"], True),
    ("conclusion", "assignment, share of non-collections", r"\SI{%.1f}{\percent}" % assignment, True),
]
where = {"abstract": abstract, "Appendix B": appendix_b, "conclusion": conclusion}
bad = 0
for part_name, label, text, cond in checks:
    ok = cond and flat(text) in where[part_name]
    bad += not ok
    print(f"{'OK    ' if ok else 'DIFFER'} {part_name:10s} {label:58s} {text}")
print(f"\n{len(checks) - bad}/{len(checks)} key numbers of the abstract, Appendix B and the "
      f"conclusion agree with the data")
sys.exit(1 if bad else 0)
