"""Traces PAR RAPPORT : une ligne par capteur, tout le cycle de vie.

Le pilote 02 n'a conserve que des agregations par (scenario, plan,
politique) : impossible d'y recalculer une metrique avec une autre
echeance, ni d'auditer une livraison particuliere. Ce module produit la
trace manquante, a sauvegarder systematiquement pour les prochains essais.

Colonnes : generation, collecte, decision, rejet eventuel, livraison, et
CAUSE de non-livraison lorsqu'il n'y a pas eu livraison.
"""
import numpy as np
import pandas as pd

#: causes de non-livraison, mutuellement exclusives et ordonnees par
#: position dans le cycle de vie : la premiere qui s'applique l'emporte.
CAUSES = ("livre",
          "non_collecte",          # le creneau TDMA ne s'est jamais ouvert
          "rejet_detecteur",       # verdict negatif du test statistique
          "refus_politique_reseau",  # verdict positif, admission refusee
          "file_saturee",          # admis mais capacite a bord depassee
          "file_non_videe")        # admis, jamais transmis avant la fin


def report_traces(sc, rec, scenario_seed=None, plan=None, policy=None,
                  a_max=None):
    """Une ligne par capteur. `rec` provient de `simulate_mission`."""
    a_max = sc.A_max if a_max is None else float(a_max)
    N = sc.N
    obs = rec["observed"]
    vp = rec["verdict_pass"]
    adm = rec["admitted"]
    dlv = rec["delivered"]
    lost = rec["lost_capacity"]

    cause = np.empty(N, dtype=object)
    cause[:] = CAUSES[0]
    cause[~dlv & ~obs] = CAUSES[1]
    cause[~dlv & obs & ~vp] = CAUSES[2]
    cause[~dlv & obs & vp & ~adm & ~lost] = CAUSES[3]
    cause[~dlv & lost] = CAUSES[4]
    cause[~dlv & adm] = CAUSES[5]

    def _sub(a, b):
        out = np.full(N, np.inf)
        np.subtract(a, b, out=out, where=dlv)
        return np.where(dlv, out, np.inf)
    age = _sub(rec["t_deliver"], rec["t_gen"])
    df = pd.DataFrame({
        "sensor": np.arange(N),
        "priority": sc.priority,
        "is_critical": sc.priority >= 4,
        "is_spoofed": sc.is_spoofed,
        "rp": rec.get("assign", np.full(N, -1)),
        # --- cycle de vie, dans l'ordre ---------------------------------
        "t_gen": rec["t_gen"],
        "t_slot": rec["t_slot"],
        "collected": obs,
        "susp_at_decision": rec["susp_used"],
        "k_eff": rec["k_eff"],
        "verdict_pass": vp,
        "admitted": adm,
        "t_admit": rec["t_admit"],
        "lost_capacity": lost,
        "delivered": dlv,
        "t_deliver": rec["t_deliver"],
        # --- grandeurs derivees -----------------------------------------
        "age_at_reception_s": age,
        "transport_delay_s": _sub(rec["t_deliver"], rec["t_slot"]),
        "on_time": dlv & (age <= a_max),
        "non_delivery_cause": cause,
    })
    if scenario_seed is not None:
        df.insert(0, "scenario_seed", scenario_seed)
    if plan is not None:
        df.insert(1, "plan", plan)
    if policy is not None:
        df.insert(2, "policy", policy)
    return df


def check_causes_partition(df):
    """Les causes reconstituent-elles le total ? Controle d'exhaustivite."""
    n = len(df)
    counts = df["non_delivery_cause"].value_counts().to_dict()
    total = sum(counts.values())
    n_dlv = int(df["delivered"].sum())
    ok_total = (total == n)
    ok_dlv = (counts.get("livre", 0) == n_dlv)
    ok_excl = all(c in CAUSES for c in counts)
    return {"n_rapports": n, "somme_causes": total, "partition_complete": ok_total,
            "livres_coherents": ok_dlv, "causes_connues": ok_excl,
            "detail": counts}
