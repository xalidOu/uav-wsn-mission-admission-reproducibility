"""Comparaison croisee plan x politique, pour separer les deux effets.

9 plans ORIGINAUX sauvegardes : origines A, B, C x scenarios 1000-1002.
Chacune des 3 politiques locales est evaluee sur chacun des 9 plans, soit
27 combinaisons.

Ce qui reste INCHANGE pour un plan donne : affectations, tournees, `hover`,
`tau`, `k_reauth`. SEULE la politique locale change. Aucune reparation
d'affectation, aucun nouveau reglage, aucun reentrainement, aucune
reoptimisation, aucune campagne.

Les DQN sauvegardes sont recharges depuis `policy_seed{scenario}.pkl`. Ils
sont indexes par SCENARIO, pas par plan : executer A sur un plan d'origine
B utilise donc le DQN du meme scenario. C'est le seul disponible, et il
faut le dire : A n'a pas ete entraine sur le plan de B.

B et C conservent leurs parametres actuels, B(theta=0,3) et
C(theta=0,3 ; marge=0,3).

Les 9 evaluations DIAGONALES (origine du plan = politique executante) sont
deja disponibles dans `results_reaffectation/avant_apres.csv`, phase
`avant`. Elles sont recalculees ici et la correspondance est VERIFIEE
colonne par colonne avant toute exploitation.

Sorties : `results_croisement/` — `croisement.csv`, `verification_diagonale.csv`,
27 jeux de traces, `manifest.json`.
"""
import os, sys, json, pickle, hashlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import uav_wsn_moo_v3 as v3
from mission_sim import simulate_mission
from report_traces import report_traces
from metrics_corrected import corrected_metrics
import policies_v2 as P

CODE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(CODE, "..", "results_reopt_corrected")
REAFF = os.path.join(CODE, "..", "results_reaffectation")
OUT = os.path.join(CODE, "..", "results_croisement")
os.makedirs(OUT, exist_ok=True)
A_MAX = 900.0

TRIO = ("A_dqn", "B_deterministic_local", "C_adaptive_reauth")
COURT = {"A_dqn": "A", "B_deterministic_local": "B", "C_adaptive_reauth": "C"}

COLS_VERIF = ["collected", "k_eff", "verdict_pass", "admitted", "delivered",
              "on_time", "non_delivery_cause", "rp"]


def make_policy(name, scen, dqn_cache):
    """Politique locale. Parametres ACTUELS, aucun reglage nouveau."""
    if name == "A_dqn":
        if scen not in dqn_cache:
            with open(os.path.join(SRC, f"policy_seed{scen}.pkl"), "rb") as f:
                dqn_cache[scen] = pickle.load(f)["dqn"]
        return P.A_DQN(dqn_cache[scen])
    if name == "B_deterministic_local":
        return P.B_DeterministicLocal(0.3)
    if name == "C_adaptive_reauth":
        return P.C_AdaptiveReauth(0.3, 0.3)
    raise KeyError(name)


def cout_strategique(sc, tours, hov, kr):
    """Tours strategiques accordes. Depend du PLAN seul, pas de la politique."""
    alive = sc.rp_alive_mask()
    vis = [m for t in tours for m in t if alive[m]]
    k = sum(min(int(kr[m]), int(hov[m] // sc.t_auth_round)) for m in vis)
    return k, sc.t_auth_round * k


def run():
    t0 = time.time()
    sols = [s for s in json.load(open(os.path.join(SRC, "solutions.json")))
            if s["policy"] in TRIO]
    assert len(sols) == 9, len(sols)
    dqn_cache = {}
    rows, verifs = [], []
    for s in sols:
        scen, origine = s["scenario_seed"], s["policy"]
        sc = v3.QuakeScenario(seed=scen).realize()
        a, tours, hov, tau, kr, _ = v3.decode(np.array(s["x"]), sc, h_max=90.0)
        k_strat, c_strat = cout_strategique(sc, tours, hov, kr)
        for executante in TRIO:
            pol = make_policy(executante, scen, dqn_cache)
            rec = simulate_mission(sc, a, tours, hov, tau, kr, policy=pol,
                                   caps=pol.caps)
            rec["assign"] = a
            tr = report_traces(sc, rec, scen, -1, executante, a_max=A_MAX)
            tag = f"{scen}_plan{COURT[origine]}_exec{COURT[executante]}"
            tr.to_csv(os.path.join(OUT, f"traces_{tag}.csv"), index=False)
            m = corrected_metrics(tr, a_max=A_MAX)
            alive = sc.rp_alive_mask()
            tx = sc.tx_time[np.arange(sc.N), a]
            L = ~sc.is_spoofed
            nc = ~tr.collected.to_numpy(bool)
            m.update(
                scenario_seed=scen, plan_origine=origine,
                politique_executante=executante,
                diagonale=(origine == executante),
                nc_relais_detruit=int((nc & L & ~alive[a]).sum()),
                nc_lien_inexploitable=int((nc & L & alive[a]
                                           & ~np.isfinite(tx)).sum()),
                nc_budget=int((nc & L & alive[a] & np.isfinite(tx)).sum()),
                k_strat_total=k_strat, auth_strat_s=c_strat,
                auth_tact_s=sc.t_auth_round * rec["n_reauth_tactical"],
                auth_total_s=c_strat + sc.t_auth_round
                * rec["n_reauth_tactical"],
                budget_total_s=float(hov[[mm for t in tours for mm in t
                                          if alive[mm]]].sum()),
                e_uav_max_J=float(rec["e_per_uav"].max()),
                E_uav_max_J=float(sc.E_uav_max),
                g_energy=float(rec["e_per_uav"].max() - sc.E_uav_max),
                mission_time_s=rec["mission_time_s"],
                n_reauth_tactical=rec["n_reauth_tactical"],
                n_refused_budget=rec["n_refused_budget"],
                n_refused_kmax=rec["n_refused_kmax"])
            rows.append(m)

            # verification de la DIAGONALE contre l'evaluation sauvegardee
            if origine == executante:
                ref = pd.read_csv(os.path.join(
                    REAFF, f"traces_avant_{scen}_{origine}.csv"))
                ec = {c: int((tr[c].fillna("NA").to_numpy()
                              != ref[c].fillna("NA").to_numpy()).sum())
                      for c in COLS_VERIF}
                verifs.append(dict(scenario_seed=scen, plan_origine=origine,
                                   n_rapports=len(tr),
                                   **{f"ecarts_{c}": v for c, v in ec.items()},
                                   ecarts_total=sum(ec.values())))
        print(f"  [plan {COURT[origine]} scenario {scen}] 3 politiques "
              f"evaluees", flush=True)

    d = pd.DataFrame(rows)
    d["auth_pct_budget"] = 100 * d.auth_total_s / d.budget_total_s
    d.to_csv(os.path.join(OUT, "croisement.csv"), index=False)
    v = pd.DataFrame(verifs)
    v.to_csv(os.path.join(OUT, "verification_diagonale.csv"), index=False)
    json.dump({"source_plans": "results_reopt_corrected/solutions.json",
               "n_plans": 9, "n_combinaisons": 27, "A_max_s": A_MAX,
               "origines": list(TRIO), "executantes": list(TRIO),
               "inchange_par_plan": ["assign", "tours", "hover", "tau",
                                     "k_reauth"],
               "dqn_indexe_par": "scenario, non par plan",
               "parametres_B": {"theta": 0.3},
               "parametres_C": {"theta": 0.3, "margin": 0.3},
               "reparation_affectation": False, "reglage_nouveau": False,
               "reentrainement": False, "reoptimisation": False,
               "ecarts_diagonale_total": int(v.ecarts_total.sum()),
               "sha256_code": {f: hashlib.sha256(
                   open(os.path.join(CODE, f), "rb").read()).hexdigest()
                   for f in sorted(os.listdir(CODE))
                   if f.endswith(".py") and not f.startswith("test_")},
               "elapsed_s": time.time() - t0},
              open(os.path.join(OUT, "manifest.json"), "w"), indent=2)
    print(f"\n  VERIFICATION DIAGONALE : {int(v.ecarts_total.sum())} ecart(s) "
          f"sur {int(v.n_rapports.sum())} rapports x {len(COLS_VERIF)} colonnes")
    assert int(v.ecarts_total.sum()) == 0, v[v.ecarts_total > 0]
    print(f"[croisement] termine en {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    run()
