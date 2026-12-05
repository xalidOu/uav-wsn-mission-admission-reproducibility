"""Figures of the reassignment paragraph (section 6.5), from the outputs of
exp_reaffectation.py and exp_v1_budget.py.

Usage: python bilan_reaffectation.py <dir results_reaffectation> <dir results_v1_budget> [out.json]
Validated first on the archived 40 x 80 outputs, which must give
S_gen 0.1648 -> 0.1938, gross 5.40, indirect losses 2.27 (2.07 + 0.20),
totals 34 (31 + 3), net 3.13, V1 refusals 75.8 %, V1 net 2.20.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ETATS = ("livre_a_temps", "livre_en_retard", "refus_politique_reseau",
         "rejet_detecteur", "non_collecte", "file_saturee", "file_non_videe")


def etat(tr):
    cause = tr["non_delivery_cause"].to_numpy()
    on = tr["on_time"].to_numpy(bool)
    return np.where(cause == "livre", np.where(on, "livre_a_temps", "livre_en_retard"), cause)


def transitions(res):
    blocs = []
    for f in sorted(glob.glob(os.path.join(res, "traces_avant_*.csv"))):
        base = os.path.basename(f)[len("traces_avant_"):-len(".csv")]
        scen, pol = base.split("_", 1)
        av = pd.read_csv(f)
        ap = pd.read_csv(os.path.join(res, f"traces_apres_{base}.csv"))
        z = np.load(os.path.join(res, f"assign_{base}.npz"))
        assert (av.rp.to_numpy() == z["avant"]).all() and (ap.rp.to_numpy() == z["apres"]).all()
        blocs.append(pd.DataFrame({
            "scenario_seed": int(scen), "policy": pol,
            "reaffecte": z["avant"] != z["apres"],
            "legitime": ~av.is_spoofed.to_numpy(bool),
            "critique": av.is_critical.to_numpy(bool),
            "avant": etat(av), "apres": etat(ap)}))
    return pd.concat(blocs, ignore_index=True)


def bilan(df, n):
    """Per-plan on-time balance for legitimate reports, by group."""
    L = df[df.legitime]
    out = {}
    for g, m in (("reaffectes", L.reaffecte), ("non_reaffectes", ~L.reaffecte)):
        d = L[m]
        was, now = d.avant == "livre_a_temps", d.apres == "livre_a_temps"
        out[g] = {"gagnes": float((~was & now).sum() / n),
                  "perdus": float((was & ~now).sum() / n)}
    nr = L[~L.reaffecte]
    lost = nr[(nr.avant == "livre_a_temps") & (nr.apres != "livre_a_temps")]
    out["pertes_indirectes_total"] = int(len(lost))
    out["pertes_indirectes_non_collecte"] = int((lost.apres == "non_collecte").sum())
    out["pertes_indirectes_refus"] = int((lost.apres == "refus_politique_reseau").sum())
    out["pertes_indirectes_autres"] = int(len(lost) - out["pertes_indirectes_non_collecte"]
                                          - out["pertes_indirectes_refus"])
    out["pertes_indirectes_critiques"] = int(lost.critique.sum())
    out["gain_brut"] = out["reaffectes"]["gagnes"]
    out["net"] = (out["reaffectes"]["gagnes"] - out["reaffectes"]["perdus"]
                  + out["non_reaffectes"]["gagnes"] - out["non_reaffectes"]["perdus"])
    return out


def main(res, v1dir, out_json=None):
    aa = pd.read_csv(os.path.join(res, "avant_apres.csv"))
    n = aa[aa.phase == "avant"].shape[0]
    R = {"n_plans": int(n),
         "S_gen_avant": float(aa[aa.phase == "avant"].S_gen.mean()),
         "S_gen_apres": float(aa[aa.phase == "apres"].S_gen.mean()),
         "S_crit_avant": float(aa[aa.phase == "avant"].S_crit.mean()),
         "S_crit_apres": float(aa[aa.phase == "apres"].S_crit.mean())}
    po = pd.read_csv(os.path.join(res, "possibilites.csv"))
    R["a_reparer_par_plan"] = float(po.n_a_reparer.mean())
    R["a_reparer_avec_alternative_pct"] = float(100 * po.n_avec_alt.sum() / po.n_a_reparer.sum())
    df = transitions(res)
    R["reparation"] = bilan(df, n)
    R["reparation"]["pertes_indirectes_par_plan"] = R["reparation"]["non_reaffectes"]["perdus"]
    R["reparation"]["pertes_ind_non_collecte_par_plan"] = R["reparation"]["pertes_indirectes_non_collecte"] / n
    R["reparation"]["pertes_ind_refus_par_plan"] = R["reparation"]["pertes_indirectes_refus"] / n
    if v1dir and os.path.isdir(v1dir):
        v1 = pd.read_csv(os.path.join(v1dir, "v1_avant_apres.csv"))
        j = pd.read_csv(os.path.join(v1dir, "v1_journal_reservations.csv"))
        tr = pd.read_csv(os.path.join(v1dir, "v1_transitions.csv"))
        R["v1"] = {}
        for rho in sorted(v1.rho.unique(), reverse=True):
            jj = j[j.rho == rho]
            t = tr[tr.condition == f"v1rho{rho}"].rename(columns={})
            b = bilan(t.assign(reaffecte=t.reaffecte.astype(bool)), n)
            R["v1"][f"rho{rho}"] = {
                "refus_pct": float(100 * (~jj.accepte.astype(bool)).sum() / len(jj)),
                "acceptees_par_plan": float(jj.accepte.astype(bool).sum() / n),
                "S_gen": float(v1[v1.rho == rho].S_gen.mean()),
                "gain_brut": b["gain_brut"], "pertes_indirectes": b["non_reaffectes"]["perdus"],
                "net": b["net"]}
    if out_json:
        with open(out_json, "w") as f:
            json.dump(R, f, indent=2)
    print(json.dumps(R, indent=2))
    return R


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None,
         sys.argv[3] if len(sys.argv) > 3 else None)
