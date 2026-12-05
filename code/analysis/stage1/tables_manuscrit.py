"""Generate every LaTeX table of the manuscript from the verified recomputations.

No number in the manuscript tables is retyped: each is written here from
03_donnees/. Outputs go to 07_build/tables/.
"""
import os, json
import numpy as np, pandas as pd
from scipy import stats

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ICI, "03_donnees")
T = os.path.join(ICI, "07_build", "tables")
os.makedirs(T, exist_ok=True)

#: 2026-11-18 : les tables 5-7 (etape 2, plans 40 x 80) ne sont plus incluses
#: par l'article ; elles sont ecrites a part, pour memoire. Les tables de
#: l'etape 2 en vigueur (300 x 120) viennent de
#: 2026_11_15_revision_Q1/scripts/tables_etape2_300x120.py.
TA = os.path.join(ICI, "07_build", "tables_archive_40x80")
os.makedirs(TA, exist_ok=True)
ARCHIVE_40x80 = {"tab_non_collecte.tex", "tab_croisement.tex", "tab_plan_par_plan.tex"}


def ecrire(nom, lignes):
    with open(os.path.join(TA if nom in ARCHIVE_40x80 else T, nom), "w") as f:
        #: le \bottomrule est ECRIT ICI, et le fichier se termine par "%".
        #: Un \input dont le dernier token est "\\\\" fait echouer un
        #: \bottomrule place apres l'appel : la recherche de l'argument
        #: optionnel de "\\\\" franchit la fin de fichier.
        f.write("\n".join(lignes) + "\n\\bottomrule%")
    print("  ", nom, len(lignes), "lignes")

d = pd.read_csv(os.path.join(D, "results.csv"))
ETIQ = [("enhanced",          r"Proposed (full)"),
        ("nsga2_enh",         r"NSGA-II + our operators"),
        ("no_adaptive_ref",   r"\quad $-$ adaptive ref.\ points"),
        ("no_constraint_mut", r"\quad $-$ constraint mutation"),
        ("no_topology",       r"\quad $-$ topology crossover"),
        ("no_dqn",            r"\quad $-$ local policy layer"),
        ("no_security",       r"\quad $-$ trust genes"),
        ("baseline_nsga3",    r"NSGA-III (vanilla)"),
        ("nsga2",             r"NSGA-II (standard ops.)"),
        ("ctaea",             r"C-TAEA")]

# ---- Table 1 : performance sur 50 graines -------------------------------
st = pd.read_csv(os.path.join(D, "stats_vs_baseline.csv"))
pv = {}
for _, row in st.iterrows():
    if str(row.get("metric", "")).lower() in ("hv", "hypervolume"):
        pv[row["variant"]] = float(row["p_value"])
lignes = []
for v, lab in ETIQ:
    s = d[d.variant == v]
    acc = (-s.best_f3_neg_acc).mean()
    cin = (-s.best_f4_neg_cyber).mean()
    p = pv.get(v)
    if v == "baseline_nsga3":
        pc = "---"
    elif p is None:
        pc = "n/a"
    elif p < 1e-4:
        pc = r"$<$0.0001$^{\dagger}$"
    else:
        pc = f"{p:.4f}" + (r"$^{\dagger}$" if p < 0.0083 else "")
    lignes.append(f"{lab} & {s.feasible.mean():.2f} & {s.hv.mean():.3f} & "
                  f"{s.hv.std(ddof=1):.3f} & {acc:.3f} & {cin:.3f} & "
                  f"{s.holdout_cyber_mean.mean():.3f} & {pc} \\\\")
ecrire("tab_campagne.tex", lignes)

# ---- Table 2 : ablations contre la methode complete ----------------------
NOM = {"no_topology": "topology-aware crossover", "no_dqn": "local policy layer",
       "no_security": "trust genes", "no_adaptive_ref": "adaptive reference points",
       "no_constraint_mut": "constraint-guided mutation"}
lignes = []
for ab in ("no_topology", "no_dqn", "no_security",
           "no_adaptive_ref", "no_constraint_mut"):
    for met, col in (("HV", "hv"), ("accuracy", "best_f3_neg_acc")):
        a = d[d.variant == "enhanced"].set_index("seed")[col].sort_index()
        b = d[d.variant == ab].set_index("seed")[col].sort_index()
        if col == "best_f3_neg_acc":
            a, b = -a, -b
        q = pd.concat([a.rename("p"), b.rename("a")], axis=1).dropna()
        t, p = stats.ttest_rel(q.p, q.a)
        dz = (q.p - q.a).mean() / (q.p - q.a).std(ddof=1)
        if p < 1e-3:
            mant, expo = f"{p:.1e}".split("e")
            ps = r"$%s\times10^{%d}$" % (mant, int(expo))
        else:
            ps = r"$%.2f$" % p
        dag = r"$^\dagger$" if p < 0.005 else ""
        lignes.append(f"{NOM[ab]} & {met} & {len(q)} & {q.p.mean():.4f} & "
                      f"{q.a.mean():.4f} & {ps}{dag} & {dz:.2f} \\\\")
ecrire("tab_ablations.tex", lignes)

# ---- Table 3 : decomposition du score de securite ------------------------
a = d[(d.variant == "enhanced") & d.feasible].set_index("seed")
b = d[(d.variant == "no_dqn") & d.feasible].set_index("seed")
c = sorted(set(a.index) & set(b.index))
A, B = a.loc[c], b.loc[c]
S = [("composite: mean over draws of per-draw $\\min$", "holdout_cyber_mean"),
     ("mean $s_1$ detection", "holdout_s1_detection"),
     ("mean $s_2$ integrity", "holdout_s2_integrity"),
     ("mean $s_3$ admissibility", "holdout_s3_quorum")]
lignes = []
for lab, col in S:
    va, vb = A[col].mean(), B[col].mean()
    fa, fb = "%.4f" % va, "%.4f" % vb      # no bold in tables
    lignes.append(f"{lab} & ${fa}$ & ${fb}$ \\\\")
cols = [x[1] for x in S[1:]]
lignes.append(r"$\min$ of the three means & $%.4f$ & $%.4f$ \\"
              % (A[cols].mean().min(), B[cols].mean().min()))
lignes.append(r"\midrule")
ea = (A[cols].min(axis=1) - A.holdout_cyber_mean).abs()
eb = (B[cols].min(axis=1) - B.holdout_cyber_mean).abs()
lignes.append(r"$|\,\min$ of means $-$ composite$\,|$, mean & $%.4f$ & $%.4f$ \\"
              % (ea.mean(), eb.mean()))
ecrire("tab_securite.tex", lignes)

# ---- Table 4 : recalcul de l'hypervolume --------------------------------
#: rows in the order and with the labels of Table 3; per variant: runs with a
#: released front, reported mean, mean recomputed in the campaign's saved box,
#: largest per-run gap in that box (before rounding), and the mean in a box
#: rebuilt from the final fronts alone, with its relative shift.
h = pd.read_csv(os.path.join(D, "verif_hypervolume.csv")).set_index("variante")


def sci(x):
    if x == 0:
        return "$0$"
    m, e = f"{x:.1e}".split("e")
    return r"$%s\times10^{%d}$" % (m, int(e))


lignes = []
for v, lab in ETIQ:
    r_ = h.loc[v]
    lignes.append(r"%s & %d & $%.4f$ & $%.4f$ & %s & $%.4f$ & $+%.2f$ \\"
                  % (lab, int(r_.n_fronts_presents), r_.hv_historique,
                     r_.hv_boite_campagne, sci(r_.ecart_max_boite_campagne),
                     r_.hv_recalcule,
                     100 * (r_.hv_recalcule - r_.hv_historique) / r_.hv_historique))
ecrire("tab_hv_recalcul.tex", lignes)

# ---- Table 5 : decomposition de la non-collecte, 15 plans ---------------
dp = pd.read_csv(os.path.join(D, "diag_partition.csv"))
lignes = []
for pop, lab, nom in (("L", r"all legitimate reports $\mathcal{L}$", "L"),
                      ("LC", r"critical legitimate reports $\mathcal{L}\cap\mathcal{C}$", "LC")):
    s = dp[dp.population == pop]
    tot = s.n_non_collecte.sum()
    lignes.append(r"\emph{%s} & & & \\" % lab)
    for c, l2 in (("relais_detruit", "assignment to a destroyed relay"),
                  ("lien_inexploitable", "no usable radio link"),
                  ("budget_epuise", "exhausted presence budget")):
        lignes.append(r"\quad %s & %.2f & \SI{%.1f}{\percent} & \SI{%.1f}{\percent} \\"
                      % (l2, s[c].mean(), 100 * s[c].sum() / tot,
                         100 * s[c].sum() / s.n_pop.sum()))
    lignes.append(r"\quad total not collected & %.2f & "
                  r"\SI{100}{\percent} & \SI{%.1f}{\percent} \\"
                  % (s.n_non_collecte.mean(), 100 * tot / s.n_pop.sum()))
    if pop == "L":
        lignes.append(r"\midrule")
ecrire("tab_non_collecte.tex", lignes)

# ---- Table 6 : croisement plan x politique -------------------------------
cr = pd.read_csv(os.path.join(D, "croisement.csv"))
NM = {"A_dqn": "A", "B_deterministic_local": "B", "C_adaptive_reauth": "C"}
cr["plan_origine"] = cr.plan_origine.map(NM)
cr["politique_executante"] = cr.politique_executante.map(NM)
dbl = []
for s_ in sorted(cr.scenario_seed.unique()):
    bb = cr[(cr.scenario_seed == s_) & (cr.plan_origine == "B")].sort_values("politique_executante")
    cc = cr[(cr.scenario_seed == s_) & (cr.plan_origine == "C")].sort_values("politique_executante")
    k = ["S_gen", "S_crit", "auth_total_s", "e_uav_max_J", "mission_time_s"]
    if np.allclose(bb[k].values, cc[k].values):
        dbl.append(s_)
PLANS = [(s_, o) for s_ in sorted(cr.scenario_seed.unique()) for o in "ABC"
         if not (o == "C" and s_ in dbl)]
def moy(pol, col):
    return float(np.mean([cr[(cr.scenario_seed == s_) & (cr.plan_origine == o)
                             & (cr.politique_executante == pol)][col].iloc[0]
                          for s_, o in PLANS]))
RANG = [(r"$S_{\mathrm{gen}}$", "S_gen", "%.4f"),
        (r"$S_{\mathrm{crit}}$", "S_crit", "%.4f"),
        ("tactical authentication rounds", "n_reauth_tactical", "%.1f"),
        ("total authentication time (s)", "auth_total_s", "%.2f"),
        ("authentication, \\% of presence budget", "auth_pct_budget", "%.2f"),
        ("non-collections in $\\mathcal{L}$", "echec_L_non_collecte", "%.1f"),
        ("late deliveries in $\\mathcal{L}$", "echec_L_livre_en_retard", "%.1f"),
        ("admission refusals in $\\mathcal{L}$", "echec_L_refus_politique_reseau", "%.2f"),
        ("max per-drone energy (kJ)", "e_uav_max_J", None),
        ("mission duration (s)", "mission_time_s", "%.1f")]
lignes = []
for lab, col, fmt in RANG:
    va, vb, vc = moy("A", col), moy("B", col), moy("C", col)
    if col == "e_uav_max_J":
        va, vb, vc, fmt = va / 1e3, vb / 1e3, vc / 1e3, "%.1f"
    lignes.append(f"{lab} & ${fmt % va}$ & ${fmt % vb}$ & ${fmt % vc}$ \\\\")
ecrire("tab_croisement.tex", lignes)

# ---- Table 7 : plan par plan ---------------------------------------------
lignes = []
for s_, o in PLANS:
    va = float(cr[(cr.scenario_seed == s_) & (cr.plan_origine == o)
                  & (cr.politique_executante == "A")].S_gen.iloc[0])
    vb = float(cr[(cr.scenario_seed == s_) & (cr.plan_origine == o)
                  & (cr.politique_executante == "B")].S_gen.iloc[0])
    et = "B/C" if (o in "BC" and s_ in dbl) else o
    iss = "A" if va > vb else ("B/C" if va < vb else "tie")
    lignes.append(r"%d & %s & $%.4f$ & $%.4f$ & $%+.4f$ & %s \\"
                  % (s_, et, va, vb, va - vb, iss))
ecrire("tab_plan_par_plan.tex", lignes)
print("tables ecrites dans", T)
