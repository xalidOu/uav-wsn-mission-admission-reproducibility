"""Décompositions du déficit de collecte, avec effectifs et dénominateurs.

Produit les cinq tableaux du diagnostic corrigé, depuis les 15 plans
sauvegardés (`solutions.json`) et leurs traces. Ne modifie ni le moteur,
ni les seuils, ni aucun résultat.

Usage : .venv/bin/python revision/code/diag_non_collecte.py
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import uav_wsn_moo_v3 as v3

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "results_reopt_corrected")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "analysis")
pd.set_option("display.width", 220)


def _load():
    sols = json.load(open(os.path.join(RES, "solutions.json")))
    for s in sols:
        sc = v3.QuakeScenario(seed=s["scenario_seed"]).realize()
        a, tours, hov, tau, kr, _ = v3.decode(np.array(s["x"]), sc, h_max=90.0)
        tr = pd.read_csv(os.path.join(
            RES, f"traces_{s['scenario_seed']}_{s['policy']}.csv"))
        yield s, sc, a, tours, hov, kr, tr


# ===========================================================================
def table1_partition():
    """P1 : radio vs budget. Trois mécanismes mutuellement exclusifs."""
    rows = []
    for s, sc, a, tours, hov, kr, tr in _load():
        alive = sc.rp_alive_mask()
        tx = sc.tx_time[np.arange(sc.N), a]
        L = ~tr.is_spoofed.to_numpy(bool)
        crit = tr.is_critical.to_numpy(bool)
        nc = ~tr.collected.to_numpy(bool)
        detruit = ~alive[a]                       # relais détruit
        radio = alive[a] & ~np.isfinite(tx)       # relais vivant, lien inexploitable
        budget = alive[a] & np.isfinite(tx)       # relais vivant, lien exploitable
        for pop, m in (("L", L), ("LC", L & crit)):
            rows.append(dict(
                scen=s["scenario_seed"], policy=s["policy"], population=pop,
                n_pop=int(m.sum()),
                n_non_collecte=int((nc & m).sum()),
                relais_detruit=int((nc & m & detruit).sum()),
                lien_inexploitable=int((nc & m & radio).sum()),
                budget_epuise=int((nc & m & budget).sum())))
    return pd.DataFrame(rows)


# ===========================================================================
def table2_budget():
    """P2 : bilan de budget, sur la POPULATION des liens exploitables."""
    rows = []
    for s, sc, a, tours, hov, kr, tr in _load():
        alive = sc.rp_alive_mask()
        tx = sc.tx_time[np.arange(sc.N), a]
        visited = [m for t in tours for m in t if alive[m]]
        k_eff = tr.k_eff.to_numpy(int)
        col = tr.collected.to_numpy(bool)
        deficit = excedent = 0.0
        n_sat = n_exc = 0
        for m in visited:
            att = (a == m) & np.isfinite(tx)       # LIENS EXPLOITABLES seuls
            k_strat = min(int(kr[m]), int(hov[m] // sc.t_auth_round))
            besoin = float(tx[att].sum()) + sc.t_auth_round * k_strat
            dispo = float(hov[m])
            if dispo > besoin:
                excedent += dispo - besoin; n_exc += 1
            else:
                deficit += besoin - dispo; n_sat += 1
        # P3 : coût d'authentification TOTAL, stratégique + tactique
        k_strat_tot = sum(min(int(kr[m]), int(hov[m] // sc.t_auth_round))
                          for m in visited)
        k_tact = int(sum(max(0, k_eff[i] - min(int(kr[a[i]]),
                                               int(hov[a[i]] // sc.t_auth_round)))
                         for i in np.where(col)[0]))
        rows.append(dict(
            scen=s["scenario_seed"], policy=s["policy"],
            n_rp_visites=len(visited),
            n_liens_exploitables=int((np.isfinite(tx) & alive[a]).sum()),
            n_liens_inexploitables=int((~np.isfinite(tx) & alive[a]).sum()),
            rp_satures=n_sat, rp_excedentaires=n_exc,
            deficit_s=deficit, excedent_s=excedent,
            budget_total_s=float(hov[visited].sum()),
            budget_max_rp_s=float(hov[visited].max()) if visited else 0.0,
            auth_strat_s=sc.t_auth_round * k_strat_tot,
            auth_tact_s=sc.t_auth_round * k_tact))
    d = pd.DataFrame(rows)
    d["auth_total_s"] = d.auth_strat_s + d.auth_tact_s
    d["auth_pct_budget"] = 100 * d.auth_total_s / d.budget_total_s
    return d


# ===========================================================================
def table3_ordonnancement():
    """P4 : un rapport ULTÉRIEUR aurait-il tenu dans le reste du budget ?

    Le moteur s'arrête au premier rapport qui ne tient pas. On rejoue
    l'ordre TDMA sans rien modifier et on compte les rapports qui, après
    l'arrêt, auraient tenu dans le temps restant.
    """
    rows = []
    for s, sc, a, tours, hov, kr, tr in _load():
        alive = sc.rp_alive_mask()
        tx = sc.tx_time[np.arange(sc.N), a]
        visited = [m for t in tours for m in t if alive[m]]
        crit = tr.is_critical.to_numpy(bool)
        L = ~tr.is_spoofed.to_numpy(bool)
        n_rp_arret = manques = manques_LC = 0
        reste_total = 0.0
        for m in visited:
            idx = np.where((a == m) & np.isfinite(tx))[0]
            if idx.size == 0:
                continue
            order = idx[np.lexsort((tx[idx], -sc.priority[idx]))]
            k_strat = min(int(kr[m]), int(hov[m] // sc.t_auth_round))
            acc = sc.t_auth_round * k_strat
            stop = None
            for r, i in enumerate(order):
                if acc + tx[i] > hov[m]:
                    stop = r; break
                acc += tx[i]
            if stop is None:
                continue
            n_rp_arret += 1
            reste = hov[m] - acc
            reste_total += reste
            suivants = order[stop:]
            tiendrait = suivants[tx[suivants] <= reste]
            manques += int(tiendrait.size)
            manques_LC += int((L[tiendrait] & crit[tiendrait]).sum())
        rows.append(dict(scen=s["scenario_seed"], policy=s["policy"],
                         rp_avec_arret=n_rp_arret,
                         reste_cumule_s=reste_total,
                         rapports_qui_auraient_tenu=manques,
                         dont_critiques_legitimes=manques_LC))
    return pd.DataFrame(rows)


# ===========================================================================
if __name__ == "__main__":
    t1 = table1_partition()
    t2 = table2_budget()
    t3 = table3_ordonnancement()
    for nm, t in (("partition", t1), ("budget", t2), ("ordonnancement", t3)):
        t.to_csv(os.path.join(RES, f"diag_{nm}.csv"), index=False)

    print("=" * 78)
    print("P1  PARTITION DE LA NON-COLLECTE — trois mecanismes exclusifs")
    print("=" * 78)
    for pop, lab in (("L", "rapports legitimes attendus"),
                     ("LC", "critiques legitimes")):
        g = t1[t1.population == pop]
        n = g.n_pop.mean(); nc = g.n_non_collecte.mean()
        print(f"\n  population {pop} ({lab}), |{pop}| = {n:.1f} en moyenne")
        print(f"  non collectes : {nc:.2f}  ({100*nc/n:.1f} % de |{pop}|)")
        for c, lb in (("relais_detruit", "relais DETRUIT"),
                      ("lien_inexploitable", "lien INEXPLOITABLE (tx=inf)"),
                      ("budget_epuise", "BUDGET epuise (lien exploitable)")):
            v = g[c].mean()
            print(f"    {lb:34s} {v:6.2f}  {100*v/nc:5.1f} % des non-collectes"
                  f"  {100*v/n:5.1f} % de |{pop}|")
        print(f"    {'controle somme':34s} "
              f"{g[['relais_detruit','lien_inexploitable','budget_epuise']].sum(axis=1).mean():6.2f}")

    print("\n  --- par politique, population L ---")
    gL = t1[t1.population == "L"]
    print(gL.groupby("policy")[["n_non_collecte", "relais_detruit",
                                "lien_inexploitable", "budget_epuise"]]
          .mean().round(2).to_string())
    print("\n  --- par scenario, population L ---")
    print(gL.groupby("scen")[["n_non_collecte", "relais_detruit",
                              "lien_inexploitable", "budget_epuise"]]
          .mean().round(2).to_string())

    print("\n" + "=" * 78)
    print("P2  BILAN DE BUDGET — population et couts omis explicites")
    print("=" * 78)
    m = t2.mean(numeric_only=True)
    print(f"  liens EXPLOITABLES (tx fini, relais vivant) : {m.n_liens_exploitables:.1f}")
    print(f"  liens INEXPLOITABLES, hors du calcul        : {m.n_liens_inexploitables:.1f}")
    print(f"  relais visites {m.n_rp_visites:.1f} : {m.rp_satures:.1f} satures, "
          f"{m.rp_excedentaires:.1f} excedentaires")
    print(f"  deficit  {m.deficit_s:7.1f} s   excedent {m.excedent_s:7.1f} s   "
          f"residuel {m.deficit_s-m.excedent_s:7.1f} s")
    print(f"  budget total alloue {m.budget_total_s:.1f} s   "
          f"budget MAX sur un relais {t2.budget_max_rp_s.max():.2f} s (plafond 90 s)")

    print("\n" + "=" * 78)
    print("P3  COUT D'AUTHENTIFICATION TOTAL (strategique + tactique)")
    print("=" * 78)
    print(t2.groupby("policy")[["auth_strat_s", "auth_tact_s", "auth_total_s",
                               "budget_total_s", "auth_pct_budget"]]
          .mean().round(2).to_string())

    print("\n" + "=" * 78)
    print("P4  ORDONNANCEMENT — un rapport ULTERIEUR aurait-il tenu ?")
    print("=" * 78)
    print(t3.groupby("policy")[["rp_avec_arret", "reste_cumule_s",
                               "rapports_qui_auraient_tenu",
                               "dont_critiques_legitimes"]]
          .mean().round(2).to_string())
    tot = t3.rapports_qui_auraient_tenu.mean()
    print(f"\n  moyenne toutes politiques : {tot:.2f} rapports auraient tenu "
          f"dans le temps restant")
