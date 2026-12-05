"""V1 conservatrice — reparation d'affectation sous contrainte de budget.

Aucune optimisation, aucun reentrainement, aucune campagne. Les 15 plans
sauvegardes sont rejoues a l'identique ; seul le vecteur d'affectation
change. Tournees, `hover`, `tau`, `k_reauth`, politiques et seuils sont
inchanges.

CONTRAT
=======

C1. Budget disponible, depuis les seules informations connues AVANT
    execution. Au relais m :

        marge(m) = hover[m]
                 - t_auth_round * k_strat(m)          cout strategique
                 - somme des tx[j, m] des rapports deja affectes a m
                 - RHO * t_auth_round * (nombre de ces rapports)   reserve

    avec k_strat(m) = min(k_reauth[m], floor(hover[m] / t_auth_round)),
    exactement la troncature du moteur (mission_sim.py:310).

    N'UTILISE PAS : les `k_eff` des traces, les issues de livraison, le
    statut compromis, ni aucun resultat d'execution. Les `k_eff` sont des
    CONSEQUENCES des decisions ; s'en servir pour predire de NOUVELLES
    decisions serait circulaire.

    RESERVE TACTIQUE. Le nombre de tours tactiques depend de la politique
    et de l'etat au moment de la decision : il est INCONNU avant
    execution. On reserve donc RHO tours par rapport.
        RHO = K_MAX = 4  est le PIRE CAS, independant de la politique.
        C'est le reglage PRIMAIRE, fixe AVANT toute mesure.
    Il est volontairement CONSERVATEUR : aucune politique observee ne
    demande 4 tours pour chaque rapport, donc la marge est sous-estimee et
    des reparations en realite finançables seront refusees. RHO = 0, 1 et 2
    sont egalement executes et rapportes, en sensibilite declaree, NON pour
    choisir le meilleur resultat.

C2. Ordre de traitement des capteurs a reparer : priorite DECROISSANTE,
    puis indice de capteur CROISSANT. Departage entre relais candidats :
    distance EUCLIDIENNE croissante, puis indice de relais croissant. Le
    premier candidat dont la marge porte le cout est accepte.

    Les reservations sont MISES A JOUR apres chaque acceptation : la marge
    consommee n'est plus disponible pour l'entrant suivant.

C3. Si aucun candidat ne porte le cout, le capteur CONSERVE son
    affectation initiale et la reparation est marquee REFUSEE. Aucune
    valeur « non affecte » n'est introduite : le moteur n'en prend pas en
    charge.

Sorties : `results_v1_budget/` — `v1_avant_apres.csv`,
`v1_journal_reservations.csv`, `v1_comparaison.csv`,
`v1_transitions.csv`, 15 x 4 `assign_*.npz`, traces, `manifest.json`.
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
OUT = os.path.join(CODE, "..", "results_v1_budget")
os.makedirs(OUT, exist_ok=True)
A_MAX = 900.0
RHO_PRIMAIRE = 4          # = K_MAX, pire cas. Fixe AVANT toute mesure.
RHOS = (4, 2, 1, 0)       # sensibilite declaree sur la reserve

POLICY_CLS = {"B_deterministic_local": lambda: P.B_DeterministicLocal(0.3),
              "C_adaptive_reauth": lambda: P.C_AdaptiveReauth(0.3, 0.3),
              "D_store_forward": P.D_StoreAndForward,
              "E_reject_disconnected": P.E_RejectWhenDisconnected}

ETATS = ("livre_a_temps", "livre_en_retard", "refus_politique_reseau",
         "rejet_detecteur", "non_collecte", "file_saturee", "file_non_videe")


def etat(tr):
    cause = tr["non_delivery_cause"].to_numpy()
    on = tr["on_time"].to_numpy(bool)
    out = np.where(cause == "livre",
                   np.where(on, "livre_a_temps", "livre_en_retard"), cause)
    assert not set(np.unique(out)) - set(ETATS)
    return out


# ===========================================================================
# C1 — grand livre de budget, informations de PLAN seulement
# ===========================================================================
def marges_initiales(sc, a, visited, hov, kr, rho):
    """Marge disponible par relais. Aucune donnee d'execution utilisee."""
    tx = sc.tx_time[np.arange(sc.N), a]
    marges, detail = {}, {}
    for m in set(visited):
        att = np.where((a == m) & np.isfinite(tx))[0]
        k_strat = min(int(kr[m]), int(hov[m] // sc.t_auth_round))
        c_strat = sc.t_auth_round * k_strat
        c_antenne = float(tx[att].sum())
        c_reserve = rho * sc.t_auth_round * len(att)
        marges[m] = float(hov[m]) - c_strat - c_antenne - c_reserve
        detail[m] = dict(hover_s=float(hov[m]), k_strat=k_strat,
                         cout_strat_s=c_strat, n_deja_affectes=len(att),
                         cout_antenne_s=c_antenne, reserve_tact_s=c_reserve,
                         marge_initiale_s=marges[m])
    return marges, detail


def admissible_rps(sc, visited, i):
    """Identique a exp_reaffectation : vivant ET visite ET tx fini."""
    alive = sc.rp_alive_mask()
    return [m for m in set(visited)
            if alive[m] and np.isfinite(sc.tx_time[i, m])]


def repair_v1(sc, a, visited, hov, kr, rho):
    """V1 conservatrice. Renvoie (a_new, journal, detail_marges)."""
    alive = sc.rp_alive_mask()
    tx = sc.tx_time[np.arange(sc.N), a]
    besoin = (~alive[a]) | (~np.isfinite(tx))
    marges, detail = marges_initiales(sc, a, visited, hov, kr, rho)
    a_new = a.copy()
    jour = []
    # C2 : priorite decroissante, puis indice croissant. Le statut compromis
    # et les issues de livraison ne sont JAMAIS consultes.
    ordre = sorted(np.where(besoin)[0].tolist(),
                   key=lambda i: (-float(sc.priority[i]), int(i)))
    for i in ordre:
        cause = ("relais_detruit" if not alive[a[i]]
                 else "lien_inexploitable")
        cand = admissible_rps(sc, visited, i)
        cand.sort(key=lambda m: (float(np.linalg.norm(
            sc.sensor_xy[i] - sc.rp_xy[m])), int(m)))
        retenu, examines = None, []
        for m in cand:
            cout = float(sc.tx_time[i, m]) + rho * sc.t_auth_round
            examines.append(f"{m}:marge={marges[m]:.2f},cout={cout:.2f}")
            if marges[m] >= cout:
                retenu = (m, cout)
                break
        if retenu is None:
            # C3 : affectation initiale conservee, reparation REFUSEE
            jour.append(dict(
                sensor=int(i), priorite=float(sc.priority[i]), cause=cause,
                rp_avant=int(a[i]), rp_apres=int(a[i]), accepte=False,
                motif="aucun relais admissible ne porte le cout"
                      if cand else "aucun relais admissible",
                n_candidats=len(cand), cout_s=float("nan"),
                marge_avant_s=float("nan"), marge_apres_s=float("nan"),
                candidats_examines=";".join(examines)))
            continue
        m, cout = retenu
        mv = marges[m]
        marges[m] -= cout          # C2 : reservation mise a jour
        a_new[i] = m
        jour.append(dict(
            sensor=int(i), priorite=float(sc.priority[i]), cause=cause,
            rp_avant=int(a[i]), rp_apres=int(m), accepte=True,
            motif="marge suffisante au relais le plus proche finançable",
            n_candidats=len(cand), cout_s=cout,
            marge_avant_s=mv, marge_apres_s=marges[m],
            candidats_examines=";".join(examines)))
    return a_new, pd.DataFrame(jour), detail, marges


# ===========================================================================
def _eval(sc, a, tours, hov, tau, kr, pol, tag, scen, polname, save_tr):
    rec = simulate_mission(sc, a, tours, hov, tau, kr, policy=pol,
                           caps=pol.caps)
    rec["assign"] = a
    tr = report_traces(sc, rec, scen, -1, polname, a_max=A_MAX)
    if save_tr:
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
    return m, tr


def transitions(tr_ref, tr_new, a_ref, a_new, sc, scen, pol, cond):
    """Transitions appariees ORIGINAL -> condition, par groupe."""
    reaff = a_ref != a_new
    return pd.DataFrame({
        "scenario_seed": scen, "policy": pol, "condition": cond,
        "sensor": tr_ref.sensor.to_numpy(), "reaffecte": reaff,
        "legitime": ~tr_ref.is_spoofed.to_numpy(bool),
        "critique": tr_ref.is_critical.to_numpy(bool),
        "avant": etat(tr_ref), "apres": etat(tr_new)})


def run():
    t0 = time.time()
    sols = json.load(open(os.path.join(SRC, "solutions.json")))
    dqn_cache = {}
    rows, journaux, trans, detail_rows = [], [], [], []
    for s in sols:
        scen, pname = s["scenario_seed"], s["policy"]
        sc = v3.QuakeScenario(seed=scen).realize()
        a0, tours, hov, tau, kr, _ = v3.decode(np.array(s["x"]), sc,
                                               h_max=90.0)
        alive = sc.rp_alive_mask()
        visited = [m for t in tours for m in t if alive[m]]

        def make_pol():
            if pname == "A_dqn":
                if scen not in dqn_cache:
                    with open(os.path.join(SRC, f"policy_seed{scen}.pkl"),
                              "rb") as f:
                        dqn_cache[scen] = pickle.load(f)["dqn"]
                return P.A_DQN(dqn_cache[scen])
            return POLICY_CLS[pname]()

        # reference ORIGINALE, rejouee pour disposer des traces appariees
        m0, tr0 = _eval(sc, a0, tours, hov, tau, kr, make_pol(),
                        "original", scen, pname, save_tr=False)
        # controle : doit reproduire `traces_avant_*` de l'experience precedente
        ref = pd.read_csv(os.path.join(
            REAFF, f"traces_avant_{scen}_{pname}.csv"))
        for c in ("collected", "k_eff", "admitted", "delivered", "on_time",
                  "non_delivery_cause"):
            assert (tr0[c].fillna("NA").to_numpy()
                    == ref[c].fillna("NA").to_numpy()).all(), (scen, pname, c)

        for rho in RHOS:
            a1, jour, detail, marges_fin = repair_v1(sc, a0, visited, hov,
                                                     kr, rho)
            jour.insert(0, "rho", rho)
            jour.insert(0, "policy", pname)
            jour.insert(0, "scenario_seed", scen)
            journaux.append(jour)
            np.savez_compressed(
                os.path.join(OUT, f"assign_v1rho{rho}_{scen}_{pname}.npz"),
                original=a0, v1=a1)
            for m, d in detail.items():
                detail_rows.append(dict(scenario_seed=scen, policy=pname,
                                        rho=rho, relais=int(m), **d,
                                        marge_finale_s=marges_fin[m]))
            m1, tr1 = _eval(sc, a1, tours, hov, tau, kr, make_pol(),
                            f"v1rho{rho}", scen, pname,
                            save_tr=(rho == RHO_PRIMAIRE))
            m1.update(rho=rho,
                      n_reparations_acceptees=int(jour.accepte.sum()),
                      n_reparations_refusees=int((~jour.accepte).sum()),
                      n_a_reparer=len(jour))
            rows.append(m1)
            trans.append(transitions(tr0, tr1, a0, a1, sc, scen, pname,
                                     f"v1rho{rho}"))
        print(f"  [{scen} {pname:24s}] "
              + "  ".join(f"rho={r}:{int(j.accepte.sum())}/{len(j)}"
                          for r, j in zip(RHOS, [x for x in journaux[-4:]]))
              , flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "v1_avant_apres.csv"),
                              index=False)
    pd.concat(journaux, ignore_index=True).to_csv(
        os.path.join(OUT, "v1_journal_reservations.csv"), index=False)
    pd.DataFrame(detail_rows).to_csv(
        os.path.join(OUT, "v1_marges_relais.csv"), index=False)
    pd.concat(trans, ignore_index=True).to_csv(
        os.path.join(OUT, "v1_transitions.csv"), index=False)
    json.dump({"source_plans": "results_reopt_corrected/solutions.json",
               "n_plans": len(sols), "A_max_s": A_MAX,
               "regle": "V1 conservatrice : relais admissible le plus proche "
                        "DONT LA MARGE PORTE LE COUT ; sinon affectation "
                        "initiale conservee et reparation refusee",
               "marge": "hover - t_auth*k_strat - somme(tx) - RHO*t_auth*n",
               "rho_primaire": RHO_PRIMAIRE,
               "rho_sensibilite": list(RHOS),
               "ordre_capteurs": "priorite decroissante puis indice croissant",
               "departage_relais": "distance croissante puis indice croissant",
               "donnees_execution_utilisees": False,
               "statut_compromis_utilise": False,
               "issues_livraison_utilisees": False,
               "inchange": ["tours", "hover", "tau", "k_reauth", "politiques",
                            "scenarios", "seuils"],
               "reentrainement": False, "reoptimisation": False,
               "sha256_code": {f: hashlib.sha256(
                   open(os.path.join(CODE, f), "rb").read()).hexdigest()
                   for f in sorted(os.listdir(CODE))
                   if f.endswith(".py") and not f.startswith("test_")},
               "elapsed_s": time.time() - t0},
              open(os.path.join(OUT, "manifest.json"), "w"), indent=2)
    print(f"[v1] termine en {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    run()
