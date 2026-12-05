"""Diagnostic des 34 pertes indirectes de livraison legitime a temps.

Capteurs dont l'affectation est INCHANGEE par la reparation, qui etaient
livres a temps avant et ne le sont plus apres.

Trois etages, du moins intrusif au plus intrusif.

ETAGE A  traces existantes seules. Identifie les 34 cas.

ETAGE B  reconstruction deterministe de l'ordonnancement TDMA au relais
         concerne, avant et apres. N'execute PAS le moteur : rejoue sa
         comptabilite de budget depuis le vecteur d'affectation, le
         scenario, `hover`, `k_reauth` et les `k_eff` consignes dans les
         traces. Produit l'ordre, la position du capteur perdu, les temps
         de transmission, les tours d'authentification, le budget restant
         et le rapport qui declenche l'arret.

ETAGE C  rejeu INSTRUMENTE des 12 couples (scenario, politique) concernes.
         Le moteur n'est pas modifie : la politique est enveloppee dans un
         observateur transparent qui transmet `decide` a l'identique et
         journalise le contexte, l'action et l'instant. Le rejeu est
         d'abord verifie contre les traces sauvegardees, colonne par
         colonne, avant toute exploitation.

Aucun reentrainement, aucune reoptimisation, aucune campagne.

Usage : .venv/bin/python revision/code/diag_effets_indirects.py
"""
import os, sys, json, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import uav_wsn_moo_v3 as v3
from mission_sim import simulate_mission
from report_traces import report_traces
import policies_v2 as P

CODE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(CODE, "..", "results_reopt_corrected")
RES = os.path.join(CODE, "..", "results_reaffectation")
OUT = os.path.join(CODE, "..", "results_effets_indirects")
os.makedirs(OUT, exist_ok=True)
A_MAX = 900.0

POLICY_CLS = {"B_deterministic_local": lambda: P.B_DeterministicLocal(0.3),
              "C_adaptive_reauth": lambda: P.C_AdaptiveReauth(0.3, 0.3),
              "D_store_forward": P.D_StoreAndForward,
              "E_reject_disconnected": P.E_RejectWhenDisconnected}


class Observateur:
    """Enveloppe transparente : transmet `decide`, journalise, ne decide pas.

    Le moteur ne voit aucune difference de comportement. `caps` est relaye
    tel quel pour que l'environnement reste identique.
    """

    def __init__(self, pol):
        self._pol = pol
        self.journal = []

    @property
    def caps(self):
        return self._pol.caps

    def decide(self, sc, ctx):
        a = int(self._pol.decide(sc, ctx))
        self.journal.append({**{k: v for k, v in ctx.items()}, "action": a})
        return a


# ===========================================================================
# ETAGE A — identification depuis les traces existantes
# ===========================================================================
def etage_a():
    d = pd.read_csv(os.path.join(RES, "transitions_brutes.csv"))
    p = d[d.legitime & ~d.reaffecte
          & (d.avant == "livre_a_temps") & (d.apres != "livre_a_temps")].copy()
    assert len(p) == 34, len(p)
    assert int(p.critique.sum()) == 26, p.critique.sum()
    assert (p.apres == "non_collecte").sum() == 31
    assert (p.apres == "refus_politique_reseau").sum() == 3
    return p.reset_index(drop=True)


# ===========================================================================
# ETAGE B — reconstruction de l'ordonnancement TDMA
# ===========================================================================
def ordre_tdma(sc, a, m):
    """Ordre de service exact du moteur : priorite decroissante, puis tx."""
    tx = sc.tx_time[np.arange(sc.N), a]
    idx = np.where((a == m) & np.isfinite(tx))[0]
    if idx.size == 0:
        return np.array([], dtype=int)
    return idx[np.lexsort((tx[idx], -sc.priority[idx]))]


def derouler(sc, a, m, hov, kr, k_eff):
    """Rejoue la comptabilite de budget du moteur au relais m.

    Reproduit lignes 310-359 de mission_sim : `acc_air` part du cout
    strategique tronque, chaque creneau servi y ajoute `tx[i]`, chaque tour
    tactique `t_auth_round`. L'arret est GLOUTON au premier creneau qui ne
    tient pas.
    """
    tx = sc.tx_time[np.arange(sc.N), a]
    ordre = ordre_tdma(sc, a, m)
    k_strat = min(int(kr[m]), int(hov[m] // sc.t_auth_round))
    acc = sc.t_auth_round * k_strat
    lignes, servis, stop = [], [], None
    for rang, i in enumerate(ordre):
        tient = acc + tx[i] <= hov[m]
        reste_avant = hov[m] - acc
        if not tient:
            stop = dict(rang=rang, sensor=int(i), tx_s=float(tx[i]),
                        reste_s=float(reste_avant), manque_s=float(tx[i] - reste_avant))
            break
        acc += float(tx[i])
        tact = max(0, int(k_eff[i]) - k_strat)
        acc += sc.t_auth_round * tact
        servis.append(int(i))
        lignes.append(dict(rang=rang, sensor=int(i),
                           priorite=float(sc.priority[i]), tx_s=float(tx[i]),
                           k_eff=int(k_eff[i]), tours_tactiques=tact,
                           acc_apres_s=float(acc),
                           reste_apres_s=float(hov[m] - acc)))
    return dict(k_strat=k_strat, cout_strat_s=sc.t_auth_round * k_strat,
                hover_s=float(hov[m]), ordre=[int(x) for x in ordre],
                servis=servis, stop=stop, acc_final_s=float(acc),
                reste_final_s=float(hov[m] - acc), lignes=lignes)


def etage_b(cas):
    """Pour chaque cas, deroule le relais avant et apres."""
    sols = {(s["scenario_seed"], s["policy"]): s
            for s in json.load(open(os.path.join(SRC, "solutions.json")))}
    fiches, rangs = [], []
    for (scen, pol), g in cas.groupby(["scenario_seed", "policy"]):
        s = sols[(scen, pol)]
        sc = v3.QuakeScenario(seed=scen).realize()
        a_av, tours, hov, tau, kr, _ = v3.decode(np.array(s["x"]), sc,
                                                 h_max=90.0)
        z = np.load(os.path.join(RES, f"assign_{scen}_{pol}.npz"))
        assert (z["avant"] == a_av).all(), (scen, pol)
        a_ap = z["apres"]
        tr_av = pd.read_csv(os.path.join(RES, f"traces_avant_{scen}_{pol}.csv"))
        tr_ap = pd.read_csv(os.path.join(RES, f"traces_apres_{scen}_{pol}.csv"))
        ke_av = tr_av.k_eff.to_numpy(int)
        ke_ap = tr_ap.k_eff.to_numpy(int)

        for _, c in g.iterrows():
            i = int(c.sensor)
            m = int(a_av[i])
            assert a_ap[i] == m, "capteur non reaffecte : relais identique"
            dav = derouler(sc, a_av, m, hov, kr, ke_av)
            dap = derouler(sc, a_ap, m, hov, kr, ke_ap)
            r_av = dav["ordre"].index(i) if i in dav["ordre"] else None
            r_ap = dap["ordre"].index(i) if i in dap["ordre"] else None
            entrants = sorted(set(dap["ordre"]) - set(dav["ordre"]))
            tx_ap = sc.tx_time[np.arange(sc.N), a_ap]
            # entrants qui PASSENT DEVANT le capteur perdu dans l'ordre
            devant = [int(x) for x in dap["ordre"][:r_ap]
                      if x in entrants] if r_ap is not None else []
            fiches.append(dict(
                scenario_seed=scen, policy=pol, sensor=i, relais=m,
                critique=bool(c.critique), issue_apres=c.apres,
                priorite=float(sc.priority[i]),
                tx_s=float(sc.tx_time[i, m]),
                hover_s=dav["hover_s"], k_strat=dav["k_strat"],
                rang_avant=r_av, rang_apres=r_ap,
                n_ordre_avant=len(dav["ordre"]), n_ordre_apres=len(dap["ordre"]),
                n_entrants=len(entrants), n_entrants_devant=len(devant),
                entrants_devant=";".join(map(str, devant)),
                tx_entrants_devant_s=float(sum(tx_ap[x] for x in devant)),
                n_servis_avant=len(dav["servis"]),
                n_servis_apres=len(dap["servis"]),
                servi_avant=i in dav["servis"], servi_apres=i in dap["servis"],
                stop_rang_apres=(dap["stop"] or {}).get("rang"),
                stop_sensor_apres=(dap["stop"] or {}).get("sensor"),
                stop_reste_s=(dap["stop"] or {}).get("reste_s"),
                stop_manque_s=(dap["stop"] or {}).get("manque_s"),
                reste_final_avant_s=dav["reste_final_s"],
                reste_final_apres_s=dap["reste_final_s"],
                tours_tact_avant=sum(l["tours_tactiques"] for l in dav["lignes"]),
                tours_tact_apres=sum(l["tours_tactiques"] for l in dap["lignes"])))
            for ph, dd in (("avant", dav), ("apres", dap)):
                for l in dd["lignes"]:
                    rangs.append(dict(scenario_seed=scen, policy=pol,
                                      relais=m, cas_sensor=i, phase=ph, **l))
    return pd.DataFrame(fiches), pd.DataFrame(rangs)


# ===========================================================================
# ETAGE C — rejeu instrumente, verifie contre les traces sauvegardees
# ===========================================================================
COLS_VERIF = ["collected", "k_eff", "verdict_pass", "admitted", "delivered",
              "on_time", "non_delivery_cause", "rp"]


def etage_c(cas):
    sols = {(s["scenario_seed"], s["policy"]): s
            for s in json.load(open(os.path.join(SRC, "solutions.json")))}
    dqn_cache, verifs, decisions = {}, [], []
    for (scen, pol), _ in cas.groupby(["scenario_seed", "policy"]):
        s = sols[(scen, pol)]
        sc = v3.QuakeScenario(seed=scen).realize()
        a_av, tours, hov, tau, kr, _ = v3.decode(np.array(s["x"]), sc,
                                                 h_max=90.0)
        z = np.load(os.path.join(RES, f"assign_{scen}_{pol}.npz"))
        for ph, a in (("avant", a_av), ("apres", z["apres"])):
            if pol == "A_dqn":
                if scen not in dqn_cache:
                    with open(os.path.join(SRC, f"policy_seed{scen}.pkl"),
                              "rb") as f:
                        dqn_cache[scen] = pickle.load(f)["dqn"]
                base = P.A_DQN(dqn_cache[scen])
            else:
                base = POLICY_CLS[pol]()
            obs = Observateur(base)
            rec = simulate_mission(sc, a, tours, hov, tau, kr, policy=obs,
                                   caps=obs.caps)
            rec["assign"] = a
            tr = report_traces(sc, rec, scen, -1, pol, a_max=A_MAX)
            ref = pd.read_csv(os.path.join(RES, f"traces_{ph}_{scen}_{pol}.csv"))
            ecarts = {c: int((tr[c].fillna("NA").to_numpy()
                              != ref[c].fillna("NA").to_numpy()).sum())
                      for c in COLS_VERIF}
            verifs.append(dict(scenario_seed=scen, policy=pol, phase=ph,
                               n_rapports=len(tr),
                               **{f"ecarts_{c}": v for c, v in ecarts.items()},
                               ecarts_total=sum(ecarts.values())))
            j = pd.DataFrame(obs.journal)
            j.insert(0, "phase", ph)
            j.insert(0, "policy", pol)
            j.insert(0, "scenario_seed", scen)
            j["disc_at_admit"] = rec["disc_at_admit"][j.i.to_numpy()]
            decisions.append(j)
    return pd.DataFrame(verifs), pd.concat(decisions, ignore_index=True)


# ===========================================================================
if __name__ == "__main__":
    cas = etage_a()
    print("=" * 78)
    print("ETAGE A — 34 pertes indirectes de livraison legitime a temps")
    print("=" * 78)
    print(f"  34 cas, dont {int(cas.critique.sum())} critiques")
    print(f"  {int((cas.apres=='non_collecte').sum())} devenus NON COLLECTES")
    print(f"  {int((cas.apres=='refus_politique_reseau').sum())} devenus "
          f"REFUSES par la politique reseau")
    cas.to_csv(os.path.join(OUT, "cas_34.csv"), index=False)

    print("\n" + "=" * 78)
    print("ETAGE B — reconstruction de l'ordonnancement TDMA au relais")
    print("=" * 78)
    fiches, rangs = etage_b(cas)
    fiches.to_csv(os.path.join(OUT, "fiches_34.csv"), index=False)
    rangs.to_csv(os.path.join(OUT, "deroules_tdma.csv"), index=False)

    nc = fiches[fiches.issue_apres == "non_collecte"]
    print(f"\n  --- {len(nc)} pertes de COLLECTE ---")
    print(f"  servis avant selon la reconstruction : "
          f"{int(nc.servi_avant.sum())}/{len(nc)}")
    print(f"  servis apres selon la reconstruction : "
          f"{int(nc.servi_apres.sum())}/{len(nc)}")
    print(f"  rang moyen avant {nc.rang_avant.mean():.1f} -> "
          f"apres {nc.rang_apres.mean():.1f}  "
          f"(recul moyen {(nc.rang_apres-nc.rang_avant).mean():+.1f})")
    print(f"  entrants devant le capteur : moyenne "
          f"{nc.n_entrants_devant.mean():.2f}, temps d'antenne "
          f"{nc.tx_entrants_devant_s.mean():.2f} s")
    print(f"  cas sans aucun entrant devant : "
          f"{int((nc.n_entrants_devant==0).sum())}")

    rf = fiches[fiches.issue_apres == "refus_politique_reseau"]
    print(f"\n  --- {len(rf)} pertes par REFUS reseau ---")
    print(rf[["scenario_seed", "policy", "sensor", "relais", "rang_avant",
              "rang_apres", "servi_avant", "servi_apres"]].to_string(index=False))

    print("\n" + "=" * 78)
    print("ETAGE C — rejeu instrumente, verification contre les traces")
    print("=" * 78)
    verifs, decisions = etage_c(cas)
    verifs.to_csv(os.path.join(OUT, "verification_rejeu.csv"), index=False)
    decisions.to_csv(os.path.join(OUT, "decisions_instrumentees.csv"),
                     index=False)
    tot = int(verifs.ecarts_total.sum())
    print(f"  {len(verifs)} rejeux (12 couples x avant/apres), "
          f"{int(verifs.n_rapports.sum())} rapports compares "
          f"sur {len(COLS_VERIF)} colonnes")
    print(f"  ECARTS TOTAUX : {tot}")
    print("  " + ("OK  les rejeux reproduisent exactement les traces "
                  "sauvegardees" if tot == 0
                  else "*** ECHEC : les rejeux ne reproduisent pas les traces"))
    if tot:
        print(verifs[verifs.ecarts_total > 0].to_string(index=False))
        sys.exit(1)

    print("\n  --- decisions et connectivite pour les 3 cas de REFUS ---")
    for _, c in rf.iterrows():
        print(f"\n  capteur {int(c.sensor)} · scenario {int(c.scenario_seed)} "
              f"· {c.policy} · relais {int(c.relais)}")
        for ph in ("avant", "apres"):
            d = decisions[(decisions.scenario_seed == c.scenario_seed)
                          & (decisions.policy == c.policy)
                          & (decisions.phase == ph) & (decisions.i == c.sensor)]
            if d.empty:
                print(f"    {ph:5s} : aucune decision — creneau jamais ouvert")
                continue
            for _, r in d.iterrows():
                print(f"    {ph:5s} : t={r.t:8.2f} s  action={int(r.action)}  "
                      f"k={int(r.k)}  deconnecte={bool(r.disc_at_admit)}  "
                      f"budget_restant={r.budget_left_s:6.2f} s  "
                      f"susp={r.susp:.3f}  z={r.z:.3f}")
    print(f"\n[diag] sorties dans results_effets_indirects/")
