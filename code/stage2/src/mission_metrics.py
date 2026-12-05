"""Metriques du cycle de vie. Chaque grandeur nomme numerateur ET denominateur.

Trois dates, a ne pas confondre
-------------------------------
  t_gen[i]     date de GENERATION du rapport. Independante du plan de vol
               et de la politique. Defaut : 0 -- chaque capteur detient dès
               l'instant du seisme la mesure qui interesse le centre.
  t_slot[i]    ouverture du creneau TDMA, c'est-a-dire la COLLECTE a bord.
               Depend du plan.
  t_deliver[i] arrivee au centre d'operations.

Trois grandeurs distinctes
--------------------------
  delai de livraison  t_deliver - t_slot   temps de TRANSPORT, de la
                                           collecte a l'arrivee.
  age a reception     t_deliver - t_gen    age de l'INFORMATION au moment
                                           ou le centre la voit.
  AoI a destination   T - t_gen            age courant a l'instant T pour
                                           un rapport deja livre ; infini
                                           tant qu'il ne l'est pas.

Elles coincident seulement si la generation et la collecte sont
simultanees, ce qui n'est PAS le cas ici : `t_gen = 0` et la collecte a
lieu a la visite du relais.
"""
import numpy as np

#: exigence de service : part minimale des rapports legitimes qui doivent
#: parvenir au centre avant echeance. Valeur de diagnostic, pas une
#: contrainte d'optimisation : son niveau releve des auteurs.
SERVICE_MIN = 0.30


def _ratio(num, den):
    """Rapport avec denominateur nul explicite : NaN, jamais 0 ni 1."""
    den = int(den)
    return float(num) / den if den > 0 else float("nan")


def mission_metrics(sc, rec, a_max=None, service_min=SERVICE_MIN):
    a_max = sc.A_max if a_max is None else float(a_max)
    genuine = ~sc.is_spoofed
    crit = sc.priority >= 4

    obs = rec["observed"]
    adm = rec["admitted"]
    dlv = rec["delivered"]
    t_dlv = rec["t_deliver"]
    t_gen = rec["t_gen"]
    t_slot = rec["t_slot"]
    T_end = float(np.nanmax([rec["mission_time_s"],
                             np.max(t_dlv[np.isfinite(t_dlv)])
                             if np.isfinite(t_dlv).any() else 0.0]))

    # inf - inf sur les non livres : on calcule sous masque pour eviter un
    # NaN silencieux, puis on force l'infini la ou rien n'est arrive.
    def _delay(a, b):
        out = np.full_like(np.asarray(a, float), np.inf)
        np.subtract(a, b, out=out, where=dlv)
        return np.where(dlv, out, np.inf)
    transport_delay = _delay(t_dlv, t_slot)
    age_at_reception = _delay(t_dlv, t_gen)
    aoi_at_end = np.where(dlv, T_end - t_gen, np.inf)

    # HYPOTHESE A2 : un rapport jamais livre -- non collecte, rejete par le
    # detecteur, refuse par la politique reseau, ou perdu en file -- n'est
    # pas « en retard », il est NON LIVRE. Les deux comptages coexistent.
    on_time = dlv & (age_at_reception <= a_max)

    # --- METRIQUE DE SERVICE PRINCIPALE ------------------------------------
    # Denominateur : TOUS les capteurs legitimes du scenario. Il ne depend
    # ni du plan, ni de la politique, ni de ce qui a ete collecte. Une
    # politique qui rejette tout obtient donc 0, jamais NaN ni 1.
    n_genuine = int(genuine.sum())
    legit_on_time = _ratio(int((on_time & genuine).sum()), n_genuine)
    legit_delivered = _ratio(int((dlv & genuine).sum()), n_genuine)

    n_crit = int(crit.sum())
    n_crit_dlv = int((crit & dlv).sum())
    n_dlv = int(dlv.sum())
    n_obs_spoof = int((obs & sc.is_spoofed).sum())
    n_obs_genuine = int((obs & genuine).sum())

    return {
        # --- effectifs du cycle de vie ---------------------------------------
        "n_sensors": int(sc.N), "n_genuine": n_genuine,
        "n_spoofed": int(sc.is_spoofed.sum()),
        "n_collected": int(obs.sum()),
        "n_not_collected": int(sc.N - obs.sum()),
        "n_verdict_pass": int(rec["verdict_pass"].sum()),
        "n_admitted": int(adm.sum()),
        "n_lost_capacity": int(rec["lost_capacity"].sum()),
        "n_delivered": n_dlv,

        # --- EXIGENCE DE SERVICE (metrique principale) ------------------------
        "legit_on_time_ratio": legit_on_time,
        "legit_delivered_ratio": legit_delivered,
        "service_min": service_min,
        "service_ok": bool(legit_on_time >= service_min)
                      if np.isfinite(legit_on_time) else False,

        # --- trafic malveillant, mesure a l'arrivee ---------------------------
        # HYPOTHESE A3 : la contamination se mesure sur ce qui ATTEINT la
        # base. Un rapport usurpe admis a bord puis jamais livre n'a
        # contamine aucune decision.
        "malicious_admitted": int((adm & sc.is_spoofed).sum()),
        "malicious_delivered": int((dlv & sc.is_spoofed).sum()),
        "delivered_contamination": _ratio(int((dlv & sc.is_spoofed).sum()),
                                          n_dlv),

        # --- detecteur, sur les seules observations acquises -------------------
        # HYPOTHESE A4 : denominateurs restreints aux creneaux TDMA
        # effectivement ouverts. Une attaque jamais soumise au detecteur ne
        # prouve aucune detection : denominateur nul -> NaN, pas 1.
        "n_judged_attacks": n_obs_spoof,
        "fnr_detector": _ratio(int((rec["verdict_pass"] & obs
                                    & sc.is_spoofed).sum()), n_obs_spoof),
        "fpr_detector": _ratio(int((~rec["verdict_pass"] & obs
                                    & genuine).sum()), n_obs_genuine),

        # --- echeances, deux lectures ------------------------------------------
        "late_frac_all": _ratio(int((~on_time & crit).sum()), n_crit),
        "late_frac_delivered": _ratio(int(((~on_time) & crit & dlv).sum()),
                                      n_crit_dlv),
        "n_critical": n_crit, "n_critical_delivered": n_crit_dlv,

        # --- les trois grandeurs temporelles, distinctes ------------------------
        "transport_delay_mean_s": float(np.mean(transport_delay[dlv]))
                                  if n_dlv else float("nan"),
        "age_at_reception_mean_s": float(np.mean(age_at_reception[dlv]))
                                   if n_dlv else float("nan"),
        "aoi_at_end_mean_s": float(np.mean(aoi_at_end[dlv]))
                             if n_dlv else float("nan"),
        "T_end_s": T_end,
        "f1_weighted_age_s": float((sc.priority * np.where(
            np.isfinite(age_at_reception), age_at_reception,
            3.0 * a_max)).mean()),

        # --- ressources ----------------------------------------------------------
        "mission_time_s": rec["mission_time_s"],
        "drone_hours": rec["drone_hours"],
        "e_uav_total_J": float(rec["e_per_uav"].sum()),
        "e_uav_max_J": float(rec["e_per_uav"].max()),
        "n_reauth_tactical": rec["n_reauth_tactical"],
        "k_eff_total": int(rec["k_eff"].sum()),

        # --- contraintes -----------------------------------------------------------
        "g_energy_max": float(rec["e_per_uav"].max() - sc.E_uav_max),
        "g_late": (_ratio(int((~on_time & crit).sum()), n_crit)
                   - sc.late_frac_max),
        "feasible": bool(rec["e_per_uav"].max() <= sc.E_uav_max
                         and _ratio(int((~on_time & crit).sum()), n_crit)
                         <= sc.late_frac_max),
    }
