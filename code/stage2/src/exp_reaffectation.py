"""Expérience ciblée : réparation déterministe de l'affectation.

Aucune optimisation, aucun réentraînement. Les 15 plans sauvegardés sont
rejoués à l'identique, **seul le vecteur d'affectation change**, et toutes
les conséquences — décisions, transmissions, livraisons — sont recalculées
par le moteur.

Règle de réparation
-------------------
Un capteur est « à réparer » si son relais affecté est DÉTRUIT ou si sa
liaison est INEXPLOITABLE (`tx_time` infini, critère radio exact du
moteur).

Il est réaffecté au relais **admissible** le plus proche, un relais
admissible étant :
    vivant  ET  visité par la tournée du plan  ET  `tx_time` fini.

Départage reproductible : distance euclidienne croissante, puis **indice
de relais croissant** en cas d'égalité exacte.

Le statut compromis n'est **jamais** consulté : il est inconnu de la
politique comme du planificateur.

Ce qui reste inchangé : tournées, budgets de présence `hover`, seuils de
détection `tau`, budgets stratégiques `k_reauth`, politiques sauvegardées,
scénarios, `A_max`, `S_CRIT_MIN`.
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

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "results_reopt_corrected")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "results_reaffectation")
os.makedirs(OUT, exist_ok=True)
A_MAX = 900.0

POLICY_CLS = {"A_dqn": None,                      # instancié avec le DQN
              "B_deterministic_local": lambda: P.B_DeterministicLocal(0.3),
              "C_adaptive_reauth": lambda: P.C_AdaptiveReauth(0.3, 0.3),
              "D_store_forward": P.D_StoreAndForward,
              "E_reject_disconnected": P.E_RejectWhenDisconnected}


def admissible_rps(sc, visited, i):
    """Relais admissibles pour le capteur i : vivants, visités, lien fini."""
    alive = sc.rp_alive_mask()
    return [m for m in visited
            if alive[m] and np.isfinite(sc.tx_time[i, m])]


def repair(sc, a, visited):
    """Réaffectation déterministe. Renvoie (a_new, journal)."""
    alive = sc.rp_alive_mask()
    tx = sc.tx_time[np.arange(sc.N), a]
    besoin = (~alive[a]) | (~np.isfinite(tx))
    a_new = a.copy()
    jour = []
    for i in np.where(besoin)[0]:
        cand = admissible_rps(sc, visited, i)
        cause = "relais_detruit" if not alive[a[i]] else "lien_inexploitable"
        if cand:
            d = np.array([np.linalg.norm(sc.sensor_xy[i] - sc.rp_xy[m])
                          for m in cand])
            # départage : distance croissante, puis indice de relais croissant
            ordre = np.lexsort((np.array(cand), d))
            m_new = int(cand[ordre[0]])
            a_new[i] = m_new
            jour.append(dict(sensor=int(i), cause=cause, rp_avant=int(a[i]),
                             rp_apres=m_new, n_alternatives=len(cand),
                             distance_m=float(d[ordre[0]]), repare=True))
        else:
            jour.append(dict(sensor=int(i), cause=cause, rp_avant=int(a[i]),
                             rp_apres=int(a[i]), n_alternatives=0,
                             distance_m=float("nan"), repare=False))
    return a_new, pd.DataFrame(jour)


def _eval(sc, a, tours, hov, tau, kr, pol, tag, scen, polname):
    rec = simulate_mission(sc, a, tours, hov, tau, kr, policy=pol,
                           caps=pol.caps)
    rec["assign"] = a
    tr = report_traces(sc, rec, scen, -1, polname, a_max=A_MAX)
    tr.to_csv(os.path.join(OUT, f"traces_{tag}_{scen}_{polname}.csv"),
              index=False)
    m = corrected_metrics(tr, a_max=A_MAX)
    alive = sc.rp_alive_mask()
    tx = sc.tx_time[np.arange(sc.N), a]
    L = ~sc.is_spoofed
    nc = ~tr.collected.to_numpy(bool)
    m.update(
        phase=tag, scenario_seed=scen, policy=polname,
        nc_relais_detruit=int((nc & L & ~alive[a]).sum()),
        nc_lien_inexploitable=int((nc & L & alive[a]
                                   & ~np.isfinite(tx)).sum()),
        nc_budget=int((nc & L & alive[a] & np.isfinite(tx)).sum()),
        e_uav_max_J=float(rec["e_per_uav"].max()),
        g_energy=float(rec["e_per_uav"].max() - sc.E_uav_max),
        mission_time_s=rec["mission_time_s"],
        n_reauth_tactical=rec["n_reauth_tactical"],
        n_refused_budget=rec["n_refused_budget"],
        n_refused_kmax=rec["n_refused_kmax"])
    return m


def run():
    t0 = time.time()
    sols = json.load(open(os.path.join(SRC, "solutions.json")))
    dqn_cache = {}
    rows, possib, journaux = [], [], []
    for s in sols:
        scen, pname = s["scenario_seed"], s["policy"]
        sc = v3.QuakeScenario(seed=scen).realize()
        a, tours, hov, tau, kr, _ = v3.decode(np.array(s["x"]), sc, h_max=90.0)
        alive = sc.rp_alive_mask()
        visited = [m for t in tours for m in t if alive[m]]

        if pname == "A_dqn":
            if scen not in dqn_cache:
                with open(os.path.join(SRC, f"policy_seed{scen}.pkl"),
                          "rb") as f:
                    dqn_cache[scen] = pickle.load(f)["dqn"]
            pol = P.A_DQN(dqn_cache[scen])
        else:
            pol = POLICY_CLS[pname]()

        # --- P2 : possibilités de réaffectation, AVANT toute réparation ----
        tx = sc.tx_time[np.arange(sc.N), a]
        besoin = (~alive[a]) | (~np.isfinite(tx))
        L = ~sc.is_spoofed
        crit = sc.priority >= 4
        avec = np.zeros(sc.N, bool)
        for i in np.where(besoin)[0]:
            avec[i] = len(admissible_rps(sc, visited, i)) > 0
        possib.append(dict(
            scenario_seed=scen, policy=pname,
            n_a_reparer=int(besoin.sum()),
            n_avec_alt=int((besoin & avec).sum()),
            n_sans_alt=int((besoin & ~avec).sum()),
            n_a_reparer_L=int((besoin & L).sum()),
            n_avec_alt_L=int((besoin & avec & L).sum()),
            n_sans_alt_L=int((besoin & ~avec & L).sum()),
            n_a_reparer_LC=int((besoin & L & crit).sum()),
            n_avec_alt_LC=int((besoin & avec & L & crit).sum()),
            n_sans_alt_LC=int((besoin & ~avec & L & crit).sum())))

        # --- avant / après --------------------------------------------------
        rows.append(_eval(sc, a, tours, hov, tau, kr, pol, "avant",
                          scen, pname))
        a_new, jour = repair(sc, a, visited)
        jour.insert(0, "scenario_seed", scen); jour.insert(1, "policy", pname)
        journaux.append(jour)
        np.savez_compressed(os.path.join(OUT, f"assign_{scen}_{pname}.npz"),
                            avant=a, apres=a_new)
        rows.append(_eval(sc, a_new, tours, hov, tau, kr, pol, "apres",
                          scen, pname))
        print(f"  [{scen} {pname:24s}] {int(besoin.sum()):3d} a reparer, "
              f"{int((besoin & avec).sum()):3d} avec alternative", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "avant_apres.csv"),
                              index=False)
    pd.DataFrame(possib).to_csv(os.path.join(OUT, "possibilites.csv"),
                                index=False)
    pd.concat(journaux, ignore_index=True).to_csv(
        os.path.join(OUT, "journal_reaffectation.csv"), index=False)
    code = os.path.dirname(os.path.abspath(__file__))
    json.dump({"source_plans": "results_reopt_corrected/solutions.json",
               "n_plans": len(sols), "A_max_s": A_MAX,
               "regle": "relais admissible le plus proche ; departage par "
                        "distance croissante puis indice de relais croissant",
               "admissible": "vivant ET visite ET tx_time fini",
               "inchange": ["tours", "hover", "tau", "k_reauth", "politiques",
                            "scenarios", "seuils"],
               "statut_compromis_utilise": False,
               "reentrainement": False, "reoptimisation": False,
               "sha256_code": {f: hashlib.sha256(
                   open(os.path.join(code, f), "rb").read()).hexdigest()
                   for f in sorted(os.listdir(code))
                   if f.endswith(".py") and not f.startswith("test_")},
               "elapsed_s": time.time() - t0},
              open(os.path.join(OUT, "manifest.json"), "w"), indent=2)
    print(f"[reaffectation] termine en {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    run()
