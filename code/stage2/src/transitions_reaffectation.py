"""Matrices de transition avant/apres la reparation d'affectation.

AUCUNE SIMULATION. Tout est recalcule depuis les traces deja ecrites par
`exp_reaffectation.py` et les vecteurs d'affectation sauvegardes dans les
`assign_*.npz`.

Deux groupes disjoints de rapports :
  REAFFECTES      le relais affecte a change (a_avant != a_apres) ;
  NON REAFFECTES  l'affectation est identique. Ces rapports peuvent
                  neanmoins changer d'issue, par effet indirect : le
                  relais d'accueil des reaffectes est aussi le leur, et
                  son budget de presence est maintenant partage.

Sorties, dans `results_reaffectation/` :
  transitions_brutes.csv      une ligne par rapport et par plan
  transitions_matrices.csv    matrices moyennes, format long
  transitions_bilan.csv       bilan des livraisons a l'heure

Usage : .venv/bin/python revision/code/transitions_reaffectation.py
"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "results_reaffectation")

#: issues possibles d'un rapport, mutuellement exclusives et exhaustives
ETATS = ("livre_a_temps", "livre_en_retard", "refus_politique_reseau",
         "rejet_detecteur", "non_collecte", "file_saturee", "file_non_videe")

COURT = {"livre_a_temps": "a_temps", "livre_en_retard": "en_retard",
         "refus_politique_reseau": "refus_reseau", "rejet_detecteur": "rejet_det",
         "non_collecte": "non_collecte", "file_saturee": "file_sat",
         "file_non_videe": "file_non_vidagee"}


def etat(tr):
    """Issue de chaque rapport. La cause 'livre' est scindee par `on_time`."""
    cause = tr["non_delivery_cause"].to_numpy()
    on = tr["on_time"].to_numpy(bool)
    out = np.where(cause == "livre",
                   np.where(on, "livre_a_temps", "livre_en_retard"), cause)
    inconnu = set(np.unique(out)) - set(ETATS)
    assert not inconnu, f"issue non repertoriee : {inconnu}"
    return out


def charger():
    """Un enregistrement par rapport et par plan, avec son issue av./ap."""
    blocs = []
    for f in sorted(glob.glob(os.path.join(RES, "traces_avant_*.csv"))):
        base = os.path.basename(f)[len("traces_avant_"):-len(".csv")]
        scen, pname = base.split("_", 1)
        tr_av = pd.read_csv(f)
        tr_ap = pd.read_csv(os.path.join(RES, f"traces_apres_{base}.csv"))
        z = np.load(os.path.join(RES, f"assign_{base}.npz"))
        assert len(tr_av) == len(tr_ap) == len(z["avant"]) == len(z["apres"])
        # les deux traces doivent decrire les memes capteurs, dans l'ordre
        assert (tr_av.sensor.to_numpy() == tr_ap.sensor.to_numpy()).all()
        assert (tr_av.is_spoofed.to_numpy() == tr_ap.is_spoofed.to_numpy()).all()
        # le relais consigne dans la trace doit etre celui du vecteur
        assert (tr_av.rp.to_numpy() == z["avant"]).all(), base
        assert (tr_ap.rp.to_numpy() == z["apres"]).all(), base
        blocs.append(pd.DataFrame({
            "scenario_seed": int(scen), "policy": pname,
            "sensor": tr_av.sensor.to_numpy(),
            "reaffecte": z["avant"] != z["apres"],
            "legitime": ~tr_av.is_spoofed.to_numpy(bool),
            "critique": tr_av.is_critical.to_numpy(bool),
            "rp_avant": z["avant"], "rp_apres": z["apres"],
            "avant": etat(tr_av), "apres": etat(tr_ap)}))
    return pd.concat(blocs, ignore_index=True)


def matrice(df, n_plans):
    """Matrice de transition, effectif moyen par plan."""
    m = (df.groupby(["avant", "apres"]).size() / n_plans).unstack(fill_value=0.0)
    idx = [e for e in ETATS if e in m.index]
    col = [e for e in ETATS if e in m.columns]
    return m.reindex(index=idx, columns=col, fill_value=0.0)


def afficher(m, lab, n_plans):
    mm = m.rename(index=COURT, columns=COURT)
    mm["TOTAL av."] = mm.sum(axis=1)
    mm.loc["TOTAL ap."] = mm.sum(axis=0)
    print(f"\n--- {lab}  (effectif moyen par plan, {n_plans} plans) ---")
    print("    lignes = issue AVANT, colonnes = issue APRES")
    print(mm.round(2).to_string())


def bilan_a_temps(m, lab):
    """Entrees et sorties de l'etat 'livre a temps' dans cette matrice."""
    diag = m.loc["livre_a_temps", "livre_a_temps"] if (
        "livre_a_temps" in m.index and "livre_a_temps" in m.columns) else 0.0
    perdus = (m.loc["livre_a_temps"].sum() - diag
              if "livre_a_temps" in m.index else 0.0)
    gagnes = (m["livre_a_temps"].sum() - diag
              if "livre_a_temps" in m.columns else 0.0)
    print(f"      {lab:18s} conserves {diag:6.2f}   gagnes {gagnes:+6.2f}   "
          f"perdus {-perdus:+6.2f}   net {gagnes-perdus:+6.2f}")
    return dict(groupe=lab, conserves=diag, gagnes=gagnes, perdus=perdus,
                net=gagnes - perdus)


if __name__ == "__main__":
    df = charger()
    n = df.groupby(["scenario_seed", "policy"]).ngroups
    df.to_csv(os.path.join(RES, "transitions_brutes.csv"), index=False)

    longues, bilans = [], []
    for pop, pmask, plab in (
            ("L", df.legitime, "rapports legitimes"),
            ("LC", df.legitime & df.critique, "critiques legitimes")):
        print("\n" + "=" * 78)
        print(f"POPULATION {pop} — {plab}   "
              f"(|{pop}| = {pmask.sum()/n:.2f} par plan)")
        print("=" * 78)

        mats = {}
        for grp, gmask, glab in (("reaffectes", df.reaffecte, "REAFFECTES"),
                                 ("non_reaffectes", ~df.reaffecte,
                                  "NON REAFFECTES")):
            m = matrice(df[pmask & gmask], n)
            mats[grp] = m
            afficher(m, f"{pop} · {glab}", n)
            print(f"    effectif total {m.values.sum():.2f} rapports par plan")
            for a in m.index:
                for b in m.columns:
                    longues.append(dict(population=pop, groupe=grp, avant=a,
                                        apres=b, effectif_moyen=m.loc[a, b]))

        print(f"\n  >>> DESTINATIONS INDIVIDUELLES des REAFFECTES ({pop})")
        print("      (etat APRES reparation, somme en colonne)")
        dest = mats["reaffectes"].sum(axis=0)
        tot = dest.sum()
        for e in ETATS:
            if e in dest.index and dest[e] > 0:
                print(f"      {e:26s} {dest[e]:6.2f}   {100*dest[e]/tot:5.1f} %")
        print(f"      {'TOTAL':26s} {tot:6.2f}   100.0 %")

        print(f"\n  >>> ORIGINE des REAFFECTES ({pop})  (etat AVANT, en ligne)")
        orig = mats["reaffectes"].sum(axis=1)
        for e in ETATS:
            if e in orig.index and orig[e] > 0:
                print(f"      {e:26s} {orig[e]:6.2f}   {100*orig[e]/tot:5.1f} %")

        print(f"\n  >>> BILAN sur 'livre a temps' ({pop})")
        br = bilan_a_temps(mats["reaffectes"], "reaffectes")
        bn = bilan_a_temps(mats["non_reaffectes"], "non reaffectes")
        for b in (br, bn):
            b["population"] = pop
            bilans.append(b)
        net = br["net"] + bn["net"]
        print(f"      {'ENSEMBLE':18s} net {net:+6.2f} rapports livres a temps")

    pd.DataFrame(longues).to_csv(
        os.path.join(RES, "transitions_matrices.csv"), index=False)
    pd.DataFrame(bilans).to_csv(
        os.path.join(RES, "transitions_bilan.csv"), index=False)
    print("\n[transitions] ecrit transitions_brutes.csv, "
          "transitions_matrices.csv, transitions_bilan.csv")
