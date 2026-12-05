"""Recompute, from results.csv alone, every historical-campaign figure the
editorial draft states. Reads only the COPY in 03_donnees/; writes only in
07_build/. No original is touched."""
import os, json, itertools
import numpy as np, pandas as pd
from scipy import stats

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D   = os.path.join(ICI, "03_donnees")
OUT = os.path.join(ICI, "07_build")
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(os.path.join(D, "results.csv"))
r = {}

r["n_lignes"] = len(d)
r["n_variants"] = int(d.variant.nunique())
r["graines"] = [int(d.seed.min()), int(d.seed.max()), int(d.seed.nunique())]

# ---- 1. moyennes par variante -------------------------------------------
g = d.groupby("variant")
tab = pd.DataFrame({
    "n":            g.size(),
    "taux_faisable": g.feasible.mean(),
    "hv_moy":       g.hv.mean(),
    "hv_sd":        g.hv.std(ddof=1),
    "acc_moy":      g.best_f3_neg_acc.apply(lambda s: (-s).mean()),
    "acc_n":        g.best_f3_neg_acc.apply(lambda s: s.notna().sum()),
    "cyber_in":     g.apply(lambda x: (-x.best_f4_neg_cyber).mean(),
                            include_groups=False),
    "cyber_out":    g.holdout_cyber_mean.mean(),
})
tab.to_csv(os.path.join(OUT, "verif_moyennes_variantes.csv"))
r["moyennes"] = {k: {kk: (None if pd.isna(vv) else round(float(vv), 6))
                     for kk, vv in v.items()} for k, v in tab.T.to_dict().items()}

# ---- 2. tests apparies contre la METHODE COMPLETE (famille B) -----------
plein = "enhanced"
ablations = ["no_topology", "no_dqn", "no_security",
             "no_adaptive_ref", "no_constraint_mut"]
lignes = []
for ab in ablations:
    for met, col, nan_zero in (("HV", "hv", True),
                               ("accuracy", "best_f3_neg_acc", False)):
        a = d[d.variant == plein].set_index("seed")[col].sort_index()
        b = d[d.variant == ab].set_index("seed")[col].sort_index()
        if col == "best_f3_neg_acc":
            a, b = -a, -b
        pair = pd.concat([a.rename("plein"), b.rename("abl")], axis=1).dropna()
        t, p = stats.ttest_rel(pair.plein, pair.abl)
        dif = pair.plein - pair.abl
        lignes.append(dict(ablation=ab, metrique=met, n=len(pair),
                           plein=pair.plein.mean(), ablate=pair.abl.mean(),
                           p=p, d_z=dif.mean()/dif.std(ddof=1)))
fb = pd.DataFrame(lignes)
fb.to_csv(os.path.join(OUT, "verif_famille_B.csv"), index=False)
r["famille_B"] = fb.round(6).to_dict("records")

# ---- 3. decomposition du score de securite (plein vs no_dqn) ------------
a = d[d.variant == plein].set_index("seed")
b = d[d.variant == "no_dqn"].set_index("seed")
fa, fb_ = a[a.feasible], b[b.feasible]
communs = sorted(set(fa.index) & set(fb_.index))
r["securite"] = {
  "n_faisables_plein": int(a.feasible.sum()),
  "n_faisables_no_dqn": int(b.feasible.sum()),
  "n_graines_communes": len(communs),
  "graines_plein_seul": sorted(set(fa.index) - set(fb_.index)),
  "graines_no_dqn_seul": sorted(set(fb_.index) - set(fa.index)),
  "composite_plein": float(fa.loc[communs].holdout_cyber_mean.mean()),
  "composite_no_dqn": float(fb_.loc[communs].holdout_cyber_mean.mean()),
}
for nom, col in (("s1", "holdout_s1_detection"), ("s2", "holdout_s2_integrity"),
                 ("s3", "holdout_s3_quorum")):
    r["securite"][f"{nom}_plein"] = float(fa.loc[communs][col].mean())
    r["securite"][f"{nom}_no_dqn"] = float(fb_.loc[communs][col].mean())
for v, sub in (("plein", fa), ("no_dqn", fb_)):
    m = sub.loc[communs]
    mn = m[["holdout_s1_detection", "holdout_s2_integrity",
            "holdout_s3_quorum"]].mean().min()
    r["securite"][f"min_des_moyennes_{v}"] = float(mn)
    ecart = (m[["holdout_s1_detection", "holdout_s2_integrity",
                "holdout_s3_quorum"]].min(axis=1) - m.holdout_cyber_mean).abs()
    r["securite"][f"ecart_minmoy_vs_composite_{v}"] = float(ecart.mean())
    r["securite"][f"ecart_max_{v}"] = float(ecart.max())
    r["securite"][f"n_runs_ecart_non_nul_{v}"] = int((ecart > 1e-9).sum())

# ---- 4. correlation s3 / connectivite, sur les runs FAISABLES du plein ---
fa_all = a[a.feasible]
r["correlation_s3_connectivite"] = {
  "n": int(len(fa_all)),
  "r_holdout": float(np.corrcoef(fa_all.holdout_s3_quorum,
                                 fa_all.fanet_conn_frac)[0, 1]),
  "r_in_sample": float(np.corrcoef(fa_all.s3_quorum,
                                   fa_all.fanet_conn_frac)[0, 1]),
}

# ---- 5. fuite in-sample / hors-echantillon, campagne nominale ------------
p = d[d.variant == plein]
pf = p[p.feasible]
r["fuite"] = {
  "n_faisables": int(len(pf)),
  "composite_in": float((-pf.best_f4_neg_cyber).mean()),
  "composite_out": float(pf.holdout_cyber_mean.mean()),
  "ecart_composite_pts": float(((-pf.best_f4_neg_cyber).mean()
                                - pf.holdout_cyber_mean.mean()) * 100),
  "s1_in": float(pf.s1_detection.mean()),
  "s1_out": float(pf.holdout_s1_detection.mean()),
  "ecart_s1_pts": float((pf.s1_detection.mean()
                         - pf.holdout_s1_detection.mean()) * 100),
}

# ---- 6. connectivite et RP deconnectes -----------------------------------
r["connectivite"] = {
  "conn_moy_toutes_variantes": float(d.fanet_conn_frac.mean()),
  "conn_moy_plein": float(p.fanet_conn_frac.mean()),
  "conn_moy_plein_faisables": float(pf.fanet_conn_frac.mean()),
  "n_rp_deconnectes_moy_plein": float(p.n_rp_disconnected.mean()),
  "n_rp_deconnectes_moy_toutes": float(d.n_rp_disconnected.mean()),
}

# ---- 7. graines infaisables, methode complete et baseline ---------------
for v in (plein, "baseline_nsga3"):
    s = d[(d.variant == v) & (~d.feasible)].seed.tolist()
    r[f"graines_infaisables_{v}"] = sorted(int(x) for x in s)
inf_p = set(r[f"graines_infaisables_{plein}"])
inf_b = set(r["graines_infaisables_baseline_nsga3"])
r["appariement_accuracy_plein_vs_baseline"] = {
  "union_exclue": sorted(inf_p | inf_b), "n_union": len(inf_p | inf_b),
  "communes": sorted(inf_p & inf_b), "n_paires_restantes": 50 - len(inf_p | inf_b)}

json.dump(r, open(os.path.join(OUT, "verif_campagne.json"), "w"),
          ensure_ascii=False, indent=1)
print(json.dumps(r, ensure_ascii=False, indent=1))
