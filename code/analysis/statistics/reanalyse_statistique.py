"""Statistical re-analysis of the archived Stage-1/Stage-2 data (no simulation).

Reads  <projet>/03_donnees/            (read only)
Writes <projet>/2026_11_15_revision_Q1/tableaux_statistiques/

Computes:
  1. paired t AND Wilcoxon signed-rank, Holm per family, rank-biserial r,
     seeded bootstrap CI, Shapiro test of the paired differences;
  2. Friedman test over the 10 variants + Nemenyi critical difference;
  3. TOST equivalence tests (NSGA-II+operators vs full, no_adaptive_ref vs full);
  4. minimum detectable effect at 80 % power for the null contrasts;
  5. in-sample vs held-out accuracy, and how the 0.660 -> 0.546 drop changes
     every accuracy claim of the article;
  6. trend tests (Spearman, Jonckheere-Terpstra, Holm) on the sensitivity sweeps;
  7. Stage-2 feasibility table.
Every path is resolved from this file: nothing outside the project is read.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve()
WS = HERE.parents[1]                      # 2026_11_15_revision_Q1/
ROOT = HERE.parents[2]                    # project root
DATA = ROOT / "03_donnees"
OUT = WS / "tableaux_statistiques"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261115)
N_BOOT = 10_000

r = pd.read_csv(DATA / "results.csv")
r["accuracy"] = -r["best_f3_neg_acc"]
VARIANTS = ["enhanced", "baseline_nsga3", "no_adaptive_ref", "no_topology",
            "no_constraint_mut", "no_dqn", "no_security", "nsga2",
            "nsga2_enh", "ctaea"]
summary: dict = {"source": str(DATA.relative_to(ROOT)), "n_runs": int(len(r))}


def wide(metric: str) -> pd.DataFrame:
    return r.pivot(index="seed", columns="variant", values=metric)[VARIANTS]


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, running, m = np.empty(len(p)), 0.0, len(p)
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def boot_ci(d: np.ndarray) -> tuple[float, float]:
    idx = RNG.integers(0, len(d), size=(N_BOOT, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def rank_biserial(d: np.ndarray) -> float:
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def paired_row(a: pd.Series, b: pd.Series, label: str, metric: str) -> dict:
    """Difference a - b on the seeds where both are defined."""
    m = a.notna() & b.notna()
    d = (a[m] - b[m]).to_numpy()
    sd = d.std(ddof=1)
    lo, hi = boot_ci(d)
    return {"contrast": label, "metric": metric, "n": int(m.sum()),
            "mean_a": float(a[m].mean()), "mean_b": float(b[m].mean()),
            "diff": float(d.mean()), "ci95_lo": lo, "ci95_hi": hi,
            "d_z": float(d.mean() / sd) if sd > 0 else np.nan,
            "r_rb": rank_biserial(d),
            "shapiro_p": float(stats.shapiro(d).pvalue),
            "p_t": float(stats.ttest_rel(a[m], b[m]).pvalue),
            "p_wilcoxon": float(stats.wilcoxon(d).pvalue)
            if np.any(d != 0) else 1.0}


# ---------------------------------------------------------------- 1. tests
METRICS = ("hv", "accuracy", "holdout_accuracy", "holdout_cyber_mean")
rows = []
for metric in METRICS:
    W = wide(metric)
    for v in VARIANTS[1:]:
        rows.append({**paired_row(W["enhanced"], W[v], f"enhanced - {v}",
                                  metric), "family": f"full_vs_other:{metric}"})
    for v in ("nsga2", "ctaea"):
        rows.append({**paired_row(W[v], W["baseline_nsga3"],
                                  f"{v} - baseline_nsga3", metric),
                     "family": f"external_vs_vanilla:{metric}"})
tests = pd.DataFrame(rows)
for fam, g in tests.groupby("family"):
    tests.loc[g.index, "p_wilcoxon_holm"] = holm(g["p_wilcoxon"])
    tests.loc[g.index, "p_t_holm"] = holm(g["p_t"])
tests["sig_wilcoxon_holm_0.05"] = tests["p_wilcoxon_holm"] < 0.05
# Holm over the whole union, the most conservative reading
tests["p_wilcoxon_holm_global"] = holm(tests["p_wilcoxon"])
tests.to_csv(OUT / "T1_tests_apparies_wilcoxon_holm.csv", index=False)
summary["T1"] = {
    "n_tests": int(len(tests)),
    "n_shapiro_p<0.05": int((tests["shapiro_p"] < 0.05).sum()),
    "verdict_changes_t_vs_wilcoxon": tests.loc[
        (tests["p_t_holm"] < 0.05) != (tests["p_wilcoxon_holm"] < 0.05),
        ["contrast", "metric", "p_t_holm", "p_wilcoxon_holm"]
    ].round(5).to_dict("records")}

# ------------------------------------------------------- 2. Friedman/Nemenyi
H = wide("hv")
fr = stats.friedmanchisquare(*[H[v] for v in VARIANTS])
ranks = H.rank(axis=1, ascending=False).mean().sort_values()
k, n = len(VARIANTS), len(H)
Q_ALPHA_K10 = 3.164      # Demsar (2006), Table 5, alpha = 0.05, k = 10
cd = Q_ALPHA_K10 * np.sqrt(k * (k + 1) / (6 * n))
pd.DataFrame({"mean_rank": ranks,
              "within_CD_of_best": (ranks - ranks.min()) < cd}
             ).to_csv(OUT / "T2_friedman_rangs_hv.csv")
summary["T2"] = {"friedman_chi2": float(fr.statistic),
                 "friedman_p": float(fr.pvalue), "nemenyi_CD": float(cd),
                 "mean_ranks": ranks.round(3).to_dict(),
                 "not_separable_from_enhanced": [
                     v for v in VARIANTS
                     if v != "enhanced"
                     and abs(ranks[v] - ranks["enhanced"]) < cd]}


# ------------------------------------------------------------------ 3. TOST
def tost(a: pd.Series, b: pd.Series, margin: float) -> dict:
    m = a.notna() & b.notna()
    d = (a[m] - b[m]).to_numpy()
    se, df = d.std(ddof=1) / np.sqrt(len(d)), len(d) - 1
    p_lo = 1 - stats.t.cdf((d.mean() + margin) / se, df)
    p_hi = stats.t.cdf((d.mean() - margin) / se, df)
    ci90 = d.mean() + np.array([-1, 1]) * stats.t.ppf(0.95, df) * se
    return {"n": int(len(d)), "diff": float(d.mean()), "margin": float(margin),
            "ci90": [float(x) for x in ci90], "p_tost": float(max(p_lo, p_hi)),
            "equivalent_at_0.05": bool(max(p_lo, p_hi) < 0.05)}


ref = float(H["enhanced"].mean())
A = wide("accuracy")
tost_rows = {}
for other in ("nsga2_enh", "no_adaptive_ref"):
    for frac in (0.05, 0.10):
        tost_rows[f"{other} vs enhanced | HV | +/-{int(frac*100)}% of HV"] = \
            tost(H[other], H["enhanced"], frac * ref)
    tost_rows[f"{other} vs enhanced | accuracy | +/-0.02"] = \
        tost(A[other], A["enhanced"], 0.02)
pd.DataFrame(tost_rows).T.to_csv(OUT / "T3_tost_equivalence.csv")
summary["T3"] = tost_rows


# ------------------------------------------- 4. minimum detectable effects
def mde_dz(n: int, alpha: float = 0.05, power: float = 0.80) -> float:
    df, tcrit = n - 1, stats.t.ppf(1 - alpha / 2, n - 1)
    lo, hi = 0.0, 1.5
    for _ in range(60):                                   # bisection
        dz = 0.5 * (lo + hi)
        nc = dz * np.sqrt(n)
        pw = stats.nct.sf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc)
        if not np.isfinite(pw):        # scipy returns nan deep in the tail
            pw = 1.0
        lo, hi = (lo, dz) if pw >= power else (dz, hi)
    return float(hi)


mde = {}
for v in ("nsga2", "ctaea"):
    d = (H[v] - H["baseline_nsga3"]).to_numpy()
    dz = mde_dz(len(d))
    mde[f"{v} vs baseline_nsga3 (HV)"] = {
        "n": int(len(d)), "observed_diff": float(d.mean()),
        "mde_dz": dz, "mde_hv_units": float(dz * d.std(ddof=1)),
        "baseline_mean_hv": float(H["baseline_nsga3"].mean()),
        "mde_pct_of_baseline": float(100 * dz * d.std(ddof=1)
                                     / H["baseline_nsga3"].mean())}
pd.DataFrame(mde).T.to_csv(OUT / "T4_effet_minimal_detectable.csv")
summary["T4"] = mde

# ------------------------------- 5. in-sample vs held-out accuracy and impact
gap = []
for v in VARIANTS:
    g = r[(r.variant == v) & r.accuracy.notna() & r.holdout_accuracy.notna()]
    d = (g.accuracy - g.holdout_accuracy).to_numpy()
    gap.append({"variant": v, "n": len(d),
                "accuracy_in_sample": g.accuracy.mean(),
                "accuracy_held_out": g.holdout_accuracy.mean(),
                "gap_points": 100 * d.mean(),
                "gap_rel_pct": 100 * d.mean() / g.accuracy.mean(),
                "p_wilcoxon": stats.wilcoxon(d).pvalue
                if np.any(d != 0) else 1.0})
gap = pd.DataFrame(gap)
gap["p_wilcoxon_holm"] = holm(gap["p_wilcoxon"])
gap.to_csv(OUT / "T5_exactitude_in_vs_held_out.csv", index=False)
g_e = gap.set_index("variant")
impact = {
    "enhanced_in": float(g_e.loc["enhanced", "accuracy_in_sample"]),
    "enhanced_held_out": float(g_e.loc["enhanced", "accuracy_held_out"]),
    "baseline_in": float(g_e.loc["baseline_nsga3", "accuracy_in_sample"]),
    "baseline_held_out": float(g_e.loc["baseline_nsga3", "accuracy_held_out"]),
}
impact["ratio_in"] = impact["enhanced_in"] / impact["baseline_in"]
impact["ratio_held_out"] = impact["enhanced_held_out"] / impact["baseline_held_out"]
ho = tests[(tests.metric == "holdout_accuracy")
           & tests.contrast.str.startswith("enhanced - ")]
impact["contrasts_still_significant_held_out"] = ho.loc[
    ho["sig_wilcoxon_holm_0.05"], "contrast"].tolist()
impact["contrasts_lost_held_out"] = ho.loc[
    ~ho["sig_wilcoxon_holm_0.05"], "contrast"].tolist()
summary["T5"] = impact


# -------------------------------------------------- 6. sensitivity trends
def jonckheere(groups) -> tuple[float, float]:
    """Jonckheere-Terpstra, ordered alternative, normal approximation."""
    J = 0.0
    for i, j in combinations(range(len(groups)), 2):
        a, b = groups[i][:, None], groups[j][None, :]
        J += (b > a).sum() + 0.5 * (b == a).sum()
    ns = np.array([len(g) for g in groups])
    N = ns.sum()
    mu = (N ** 2 - (ns ** 2).sum()) / 4
    var = (N ** 2 * (2 * N + 3) - (ns ** 2 * (2 * ns + 3)).sum()) / 72
    z = (J - mu) / np.sqrt(var)
    return float(z), float(2 * (1 - stats.norm.cdf(abs(z))))


trend = []
for f in sorted(DATA.glob("sensitivity_*.csv")):
    s = pd.read_csv(f)
    for v, g in s.groupby("variant"):
        for metric in ("accuracy", "cyber_out", "conn"):
            gg = g[g[metric].notna()].sort_values("value")
            if gg["value"].nunique() < 3 or gg[metric].nunique() < 2:
                continue
            rho = stats.spearmanr(gg["value"], gg[metric])
            z, pj = jonckheere([x[metric].to_numpy()
                                for _, x in gg.groupby("value")])
            trend.append({"sweep": f.stem.replace("sensitivity_", ""),
                          "variant": v, "metric": metric, "n": len(gg),
                          "spearman_rho": rho.statistic,
                          "p_spearman": rho.pvalue, "jt_z": z, "p_jt": pj})
trend = pd.DataFrame(trend)
trend["p_jt_holm"] = holm(trend["p_jt"])
trend["trend_significant"] = trend["p_jt_holm"] < 0.05
trend.to_csv(OUT / "T6_tendances_sensibilite.csv", index=False)
summary["T6"] = trend[["sweep", "variant", "metric", "spearman_rho",
                       "p_jt_holm", "trend_significant"]
                      ].round(5).to_dict("records")

# ------------------------------------------------- 7. Stage-2 feasibility
s2 = pd.read_csv(DATA / "reopt_corrected.csv")
s2[["scenario_seed", "policy", "n_gen", "pop", "feasible_found",
    "sol_S_crit", "sol_S_crit_min", "sol_g_scrit", "sol_S_gen",
    "sol_e_uav_max_J", "sol_g_energy"]
   ].to_csv(OUT / "T7_etape2_admissibilite.csv", index=False)
summary["T7"] = {
    "n_plans": int(len(s2)), "n_feasible": int(s2.feasible_found.sum()),
    "budget": f"{int(s2.n_gen.iloc[0])} gen x pop {int(s2['pop'].iloc[0])}",
    "S_crit_min_max": [float(s2.sol_S_crit.min()), float(s2.sol_S_crit.max())],
    "S_crit_required": float(s2.sol_S_crit_min.iloc[0]),
    "mean_violation": float(s2.sol_g_scrit.mean())}

(OUT / "resume.json").write_text(json.dumps(summary, indent=2, default=float),
                                 encoding="utf-8")


# ------------------------------------- LaTeX rows \input by article.tex
LABEL = {"enhanced": "Proposed (full)", "baseline_nsga3": "NSGA-III (vanilla)",
         "no_adaptive_ref": "\\quad w/o adaptive ref.\\ points",
         "no_topology": "\\quad w/o topology-aware crossover",
         "no_constraint_mut": "\\quad w/o constraint-guided mutation",
         "no_dqn": "\\quad w/o local policy layer",
         "no_security": "\\quad w/o trust genes", "nsga2": "NSGA-II",
         "nsga2_enh": "NSGA-II + our operators", "ctaea": "C-TAEA"}


def tex_p(p: float) -> str:
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"${p:.3f}$"


rows_tex = [f"{LABEL[v]} & {int(g.n)} & {g.accuracy_in_sample:.3f} & "
            f"{g.accuracy_held_out:.3f} & {g.gap_points:.1f} & "
            f"{tex_p(g.p_wilcoxon_holm)} \\\\"
            for v, g in gap.set_index("variant").iterrows()]
(OUT / "tab_exactitude_holdout.tex").write_text("\n".join(rows_tex) + "\n",
                                                encoding="utf-8")
rows_tex = []
for _, t in tests[tests.family == "full_vs_other:hv"].iterrows():
    v = t.contrast.replace("enhanced - ", "")
    rows_tex.append(f"{LABEL[v]} & {t['diff']:+.4f} & "
                    f"[{t.ci95_lo:+.3f}, {t.ci95_hi:+.3f}] & {t.r_rb:+.2f} & "
                    f"{tex_p(t.p_t_holm)} & {tex_p(t.p_wilcoxon_holm)} \\\\")
(OUT / "tab_robustesse_hv.tex").write_text("\n".join(rows_tex) + "\n",
                                           encoding="utf-8")

# ------------------------------------------------- human-readable report
def md_table(df: pd.DataFrame, cols: list[str], nd: int = 4) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df[cols].iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.{nd}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


hv_tab = tests[tests.family == "full_vs_other:hv"]
acc_tab = tests[tests.family.isin(["full_vs_other:accuracy",
                                   "full_vs_other:holdout_accuracy"])]
rep = [
    "# Résultats de la ré-analyse statistique",
    "",
    f"Source : `03_donnees/results.csv` ({len(r)} exécutions). Aucune "
    "simulation relancée. Généré par `scripts/reanalyse_statistique.py`.",
    "",
    "## T1 — Méthode complète contre chaque variante, hypervolume",
    "",
    "Wilcoxon signé apparié, Holm sur les 9 contrastes ; r_rb = corrélation "
    "rang-bisériale ; IC bootstrap 95 % sur la différence moyenne.",
    "",
    md_table(hv_tab, ["contrast", "n", "diff", "ci95_lo", "ci95_hi", "r_rb",
                      "shapiro_p", "p_t_holm", "p_wilcoxon_holm"]),
    "",
    f"Différences non normales (Shapiro p < 0,05) : "
    f"{summary['T1']['n_shapiro_p<0.05']} sur {summary['T1']['n_tests']} tests.",
    "",
    "## T1 bis — Exactitude, en échantillon et hors échantillon",
    "",
    md_table(acc_tab, ["contrast", "metric", "n", "diff", "ci95_lo", "ci95_hi",
                       "r_rb", "p_wilcoxon_holm"]),
    "",
    "## T2 — Friedman et Nemenyi (hypervolume, 10 variantes, 50 graines)",
    "",
    f"χ² = {summary['T2']['friedman_chi2']:.2f}, p = "
    f"{summary['T2']['friedman_p']:.2e}, distance critique = "
    f"{summary['T2']['nemenyi_CD']:.3f}.",
    "",
    "Rangs moyens (1 = meilleur) : " + ", ".join(
        f"{k} {v:.2f}" for k, v in summary["T2"]["mean_ranks"].items()),
    "",
    "Non séparables de la méthode complète : "
    + (", ".join(summary["T2"]["not_separable_from_enhanced"]) or "aucune"),
    "",
    "## T3 — Équivalence (TOST)",
    "",
    md_table(pd.DataFrame(tost_rows).T.reset_index().rename(
        columns={"index": "contrast"}),
        ["contrast", "n", "diff", "margin", "p_tost", "equivalent_at_0.05"]),
    "",
    "## T4 — Effet minimal détectable (80 % de puissance, α = 0,05)",
    "",
    md_table(pd.DataFrame(mde).T.reset_index().rename(
        columns={"index": "contrast"}),
        ["contrast", "n", "observed_diff", "mde_dz", "mde_hv_units",
         "mde_pct_of_baseline"]),
    "",
    "## T5 — Exactitude en échantillon contre hors échantillon",
    "",
    md_table(gap, ["variant", "n", "accuracy_in_sample", "accuracy_held_out",
                   "gap_points", "gap_rel_pct", "p_wilcoxon_holm"]),
    "",
    f"Méthode complète : {impact['enhanced_in']:.3f} → "
    f"{impact['enhanced_held_out']:.3f} ; NSGA-III vanilla : "
    f"{impact['baseline_in']:.3f} → {impact['baseline_held_out']:.3f}. "
    f"Rapport complète/vanilla : {impact['ratio_in']:.2f} en échantillon, "
    f"{impact['ratio_held_out']:.2f} hors échantillon.",
    "",
    "Contrastes encore significatifs hors échantillon (Wilcoxon-Holm) : "
    + (", ".join(impact["contrasts_still_significant_held_out"]) or "aucun"),
    "",
    "Contrastes perdus hors échantillon : "
    + (", ".join(impact["contrasts_lost_held_out"]) or "aucun"),
    "",
    "## T6 — Tendances sur les balayages (Jonckheere-Terpstra, Holm)",
    "",
    md_table(trend, ["sweep", "variant", "metric", "n", "spearman_rho",
                     "p_jt_holm", "trend_significant"], nd=3),
    "",
    "## T7 — Admissibilité de l'étape 2",
    "",
    f"{summary['T7']['n_feasible']} plan(s) admissible(s) sur "
    f"{summary['T7']['n_plans']} ; budget {summary['T7']['budget']} ; S_crit "
    f"entre {summary['T7']['S_crit_min_max'][0]:.3f} et "
    f"{summary['T7']['S_crit_min_max'][1]:.3f} pour un seuil de "
    f"{summary['T7']['S_crit_required']:.2f} ; violation moyenne "
    f"{summary['T7']['mean_violation']:.3f}.",
    "",
]
(OUT / "RESULTATS_STATISTIQUES.md").write_text("\n".join(rep), encoding="utf-8")
print(json.dumps(summary, indent=1, default=float))
print("\nOK - sorties dans", OUT)
