"""Recompute the four sensitivity sweeps. Reads 03_donnees/, writes 07_build/."""
import os, json
import numpy as np, pandas as pd

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ICI, "07_build")
r = {}
for nom, f in (("portee_air_air", "sensitivity_fanet_sens_dbm.csv"),
               ("taille_flotte", "sensitivity_K_uav.csv"),
               ("brouillage", "sensitivity_jamming_density.csv"),
               ("usurpation", "sensitivity_spoofing_intensity.csv")):
    d = pd.read_csv(os.path.join(ICI, "03_donnees", f))
    bloc = {"n_lignes": len(d), "variantes": sorted(d.variant.unique().tolist()),
            "n_graines_par_point": int(d.groupby(["value", "variant"]).size().max()),
            "niveaux": sorted(d.value.unique().tolist())}
    for v in bloc["variantes"]:
        s = d[d.variant == v].groupby("value")
        bloc[v] = {
            "taux_faisable": [round(x, 4) for x in s.feasible.mean().tolist()],
            "accuracy": [None if pd.isna(x) else round(x, 4)
                         for x in s.accuracy.mean().tolist()],
            "cyber_out": [None if pd.isna(x) else round(x, 4)
                          for x in s.cyber_out.mean().tolist()],
            "cyber_in": [None if pd.isna(x) else round(x, 4)
                         for x in s.cyber_in.mean().tolist()],
            "connectivite": [None if pd.isna(x) else round(x, 4)
                             for x in s.conn.mean().tolist()],
            "rp_deconnectes": [None if pd.isna(x) else round(x, 2)
                               for x in s.n_disc.mean().tolist()],
        }
        # ecart in-sample / hors-echantillon, par niveau
        g = (s.cyber_in.mean() - s.cyber_out.mean()).dropna()
        bloc[v]["ecart_fuite_par_niveau"] = [round(x, 4) for x in g.tolist()]
        bloc[v]["ecart_fuite_max"] = round(float(g.max()), 4) if len(g) else None
        bloc[v]["ecart_fuite_median"] = round(float(g.median()), 4) if len(g) else None
    r[nom] = bloc

json.dump(r, open(os.path.join(OUT, "verif_sensibilite.json"), "w"),
          ensure_ascii=False, indent=1)
for k, v in r.items():
    print("=====", k, "| niveaux", v["niveaux"], "| n/point", v["n_graines_par_point"])
    for var in v["variantes"]:
        b = v[var]
        print(f"  {var:10s} faisable {b['taux_faisable']}")
        print(f"  {' ':10s} accuracy {b['accuracy']}")
        print(f"  {' ':10s} cyber_out {b['cyber_out']}")
        print(f"  {' ':10s} conn     {b['connectivite']}")
        print(f"  {' ':10s} fuite max {b['ecart_fuite_max']} med {b['ecart_fuite_median']}")
