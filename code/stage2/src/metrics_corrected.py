"""Formulation corrigee du service — S_gen, S_crit et pertes.

Populations, toutes definies par le SCENARIO et jamais par le plan ni par
la politique :

    X   = capteurs compromis (usurpes par l'adversaire)
    L   = rapports legitimes attendus, un par capteur NON compromis
    C   = capteurs critiques (priorite >= 4)
    LC  = L inter C, sous-ensemble critique des rapports legitimes

Services :

    S_gen  = |{ r in L  : livre et age_reception <= A_max }| / |L|
    S_crit = |{ r in LC : livre et age_reception <= A_max }| / |LC|

Taux d'echec avant echeance :

    E_gen  = 1 - S_gen      E_crit = 1 - S_crit

**Une livraison falsifiee n'ameliore AUCUN de ces services** : un rapport
de X n'appartient ni au numerateur ni au denominateur. C'est la correction
du defaut de `late_frac_all`, dont le denominateur (les 48 critiques)
contenait 5 capteurs compromis, de sorte que livrer une attaque a l'heure
ameliorait la contrainte.

Ce que S_gen NE dit PAS
-----------------------
S_gen porte sur les seuls capteurs non compromis. Ce n'est donc PAS une
couverture des besoins initiaux : les N capteurs du terrain portaient tous
une information attendue, et ceux qui ont ete compromis n'en delivreront
aucune de fiable. La perte correspondante est mesuree separement par
`lost_to_compromise` et doit etre rapportee A COTE de S_gen, jamais
absorbee dedans.
"""
import numpy as np
import pandas as pd

#: seuil historique de 30 % d'echecs, transpose aux critiques LEGITIMES.
#: HYPOTHESE EXPERIMENTALE : aucune justification operationnelle ne
#: l'etaye. Voir `revision/analysis/seuils.md`.
S_CRIT_MIN = 0.70

#: seuil de service general. EXPLORATOIRE, choisi par symetrie avec le
#: precedent. Ne constitue PAS une exigence validee.
S_GEN_MIN_EXPLORATOIRE = 0.30

CAUSES_ECHEC = ("non_collecte", "rejet_detecteur", "refus_politique_reseau",
                "file_saturee", "file_non_videe", "livre_en_retard")


def _ratio(num, den):
    den = int(den)
    return float(num) / den if den > 0 else float("nan")


def corrected_metrics(df, a_max=900.0):
    """Metriques corrigees, calculees DEPUIS LES TRACES par rapport.

    `df` : une ligne par rapport, colonnes de `report_traces.report_traces`.
    Aucune simulation n'est relancee.
    """
    spoofed = df["is_spoofed"].to_numpy(bool)
    crit = df["is_critical"].to_numpy(bool)
    dlv = df["delivered"].to_numpy(bool)
    age = df["age_at_reception_s"].to_numpy(float)
    cause = df["non_delivery_cause"].to_numpy()

    L = ~spoofed                      # rapports legitimes attendus
    LC = L & crit                     # leur sous-ensemble critique
    on_time = dlv & (age <= a_max)

    n_L, n_LC = int(L.sum()), int(LC.sum())
    s_gen = _ratio(int((on_time & L).sum()), n_L)
    s_crit = _ratio(int((on_time & LC).sum()), n_LC)

    # --- decomposition des echecs, sur L puis sur LC --------------------
    def _decompose(mask):
        ech = mask & ~on_time
        out = {}
        for c in CAUSES_ECHEC:
            if c == "livre_en_retard":
                out[c] = int((mask & dlv & ~on_time).sum())
            else:
                out[c] = int((mask & ~dlv & (cause == c)).sum())
        return out, int(ech.sum())

    dec_L, n_ech_L = _decompose(L)
    dec_LC, n_ech_LC = _decompose(LC)

    # --- information attendue perdue du fait des capteurs compromis -----
    # HYPOTHESE H-X : chaque capteur compromis aurait produit UN rapport
    # legitime de meme valeur que les autres s'il n'avait pas ete usurpe.
    # Cette perte est structurelle : aucune politique ne peut la combler.
    # Elle est rapportee A COTE de S_gen, jamais absorbee dedans.
    n_total = len(df)
    lost_to_compromise = _ratio(int(spoofed.sum()), n_total)
    # couverture des besoins INITIAUX : rapports legitimes livres a
    # l'heure, rapportes a TOUS les capteurs du terrain
    coverage_initial = _ratio(int((on_time & L).sum()), n_total)

    return {
        # --- populations -------------------------------------------------
        "n_reports": n_total,
        "n_L": n_L, "n_LC": n_LC,
        "n_X": int(spoofed.sum()), "n_C": int(crit.sum()),
        "n_C_compromis": int((crit & spoofed).sum()),
        # --- services et echecs ------------------------------------------
        "S_gen": s_gen, "E_gen": (1.0 - s_gen) if np.isfinite(s_gen) else np.nan,
        "S_crit": s_crit,
        "E_crit": (1.0 - s_crit) if np.isfinite(s_crit) else np.nan,
        "n_echecs_L": n_ech_L, "n_echecs_LC": n_ech_LC,
        **{f"echec_L_{c}": dec_L[c] for c in CAUSES_ECHEC},
        **{f"echec_LC_{c}": dec_LC[c] for c in CAUSES_ECHEC},
        # --- trafic falsifie ---------------------------------------------
        "n_falsifies_livres": int((dlv & spoofed).sum()),
        "contamination_livree": _ratio(int((dlv & spoofed).sum()),
                                       max(int(dlv.sum()), 1)),
        # --- perte structurelle, rapportee SEPAREMENT ---------------------
        "lost_to_compromise": lost_to_compromise,
        "coverage_initial": coverage_initial,
        # --- contrainte corrigee ------------------------------------------
        "S_crit_min": S_CRIT_MIN,
        "contrainte_S_crit_respectee": bool(s_crit >= S_CRIT_MIN)
                                       if np.isfinite(s_crit) else False,
    }


def check_complementarity(m):
    """S + E = 1, et la somme des causes reconstitue le nombre d'echecs."""
    out = {}
    for pop, s_key, e_key, n_key, n_pop in (
            ("L", "S_gen", "E_gen", "n_echecs_L", "n_L"),
            ("LC", "S_crit", "E_crit", "n_echecs_LC", "n_LC")):
        s, e = m[s_key], m[e_key]
        somme = sum(m[f"echec_{pop}_{c}"] for c in CAUSES_ECHEC)
        out[f"{pop}_S_plus_E"] = float(s + e)
        out[f"{pop}_somme_causes"] = somme
        out[f"{pop}_n_echecs"] = m[n_key]
        out[f"{pop}_causes_reconstituent"] = (somme == m[n_key])
        out[f"{pop}_E_coherent"] = abs(e - m[n_key] / m[n_pop]) < 1e-12
    return out
