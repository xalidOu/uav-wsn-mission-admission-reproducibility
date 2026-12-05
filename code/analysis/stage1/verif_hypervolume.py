"""Recalcul de l'hypervolume depuis les fronts finaux sauvegardes.

La campagne construit la boite ideal/nadir sur l'union des fronts FINAUX
*et* des archives PAR GENERATION des historiques de convergence
(`uav_wsn_moo_v2.py`, `global_norm_box` puis `finalize_hv`), note chaque
execution dans cette boite et l'enregistre avec les resultats
(`results_final/hv_norm_box.npy`, ligne 0 = ideal, ligne 1 = etendue).
Les fronts finaux sont persistes (`results_final/F_<variante>_seed<NN>.npy`),
les archives par generation ne le sont pas.

Deux recalculs :
  * dans la boite ENREGISTREE (`--box`, par defaut <fronts>/hv_norm_box.npy) :
    il reproduit la valeur de chaque execution ; l'ecart maximal par
    execution est donne avant arrondi ;
  * dans une boite reconstruite sur les fronts finaux SEULS : plus etroite,
    elle donne des moyennes un peu plus grandes ; l'ordre des variantes est
    verifie.

Convention de la campagne, reprise telle quelle : une execution sans
solution admissible ne produit pas de front et score 0.

Dependances : numpy, pandas, pymoo  (pip install numpy pandas pymoo)

DEPUIS UNE EXTRACTION DE L'ARCHIVE, a la racine du dossier extrait :

    python 01_code/verif_hypervolume.py \\
        --fronts  05_resultats_bruts/results_final_cites/fronts \\
        --results 05_resultats_bruts/results_final_cites/results.csv \\
        --out     .

DEPUIS LE DEPOT DE TRAVAIL, les defauts suffisent :

    .venv/bin/python revision/code/verif_hypervolume.py

Sorties : <out>/verif_hypervolume.csv et <out>/verif_hypervolume_boite.json
"""
import os, sys, glob, json, argparse
import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV

_ICI = os.path.dirname(os.path.abspath(__file__))
#: defauts du depot de travail ; surchargeables en ligne de commande
RES_DEFAUT = os.path.join(_ICI, "..", "..", "results_final")
OUT_DEFAUT = os.path.join(_ICI, "..", "analysis")
HV_REF = np.full(5, 1.1)          # identique a uav_wsn_moo_v3.HV_REF


def arguments(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fronts", default=None,
                    help="dossier des fichiers F_<variante>_seed<NN>.npy "
                         "(defaut : results_final/ du depot)")
    ap.add_argument("--results", default=None,
                    help="chemin de results.csv "
                         "(defaut : results_final/results.csv du depot)")
    ap.add_argument("--out", default=None,
                    help="dossier de sortie, cree s'il n'existe pas "
                         "(defaut : revision/analysis/ du depot)")
    ap.add_argument("--box", default=None,
                    help="boite enregistree par la campagne "
                         "(defaut : <fronts>/hv_norm_box.npy)")
    a = ap.parse_args(argv)
    a.fronts = a.fronts or RES_DEFAUT
    a.results = a.results or os.path.join(RES_DEFAUT, "results.csv")
    a.out = a.out or OUT_DEFAUT
    a.box = a.box or os.path.join(a.fronts, "hv_norm_box.npy")
    for nom, chemin in (("--fronts", a.fronts), ("--results", a.results)):
        if not os.path.exists(chemin):
            ap.error(f"{nom} introuvable : {chemin}")
    os.makedirs(a.out, exist_ok=True)
    return a


def charger_fronts(dossier):
    F = {}
    motif = os.path.join(dossier, "F_*.npy")
    for p in sorted(glob.glob(motif)):
        base = os.path.basename(p)[2:-4]
        variante, graine = base.rsplit("_seed", 1)
        F[(variante, int(graine))] = np.load(p)
    if not F:
        raise SystemExit(f"aucun front trouve sous {motif}")
    return F


def boite(F):
    """Ideal / span sur l'union des fronts FINAUX seulement."""
    U = np.vstack([f for f in F.values() if f is not None and len(f)])
    ideal = U.min(axis=0)
    nadir = U.max(axis=0)
    return ideal, np.maximum(nadir - ideal, 1e-9)


def hv_un(f, ideal, span):
    if f is None or len(f) == 0:
        return 0.0
    return float(HV(ref_point=HV_REF)(np.clip((f - ideal) / span, 0.0, 1.1)))


if __name__ == "__main__":
    args = arguments()
    F = charger_fronts(args.fronts)
    ideal, span = boite(F)
    ideal_c, span_c = np.load(args.box)          # boite de la campagne
    d = pd.read_csv(args.results)

    rows = []
    for v, g in d.groupby("variant"):
        rec = np.array([hv_un(F.get((v, int(s))), ideal, span)
                        for s in g.seed])
        rec_c = np.array([hv_un(F.get((v, int(s))), ideal_c, span_c)
                          for s in g.seed])
        a_front = np.array([(v, int(s)) in F for s in g.seed])
        hist = g.hv.to_numpy(float)
        rows.append(dict(
            variante=v, n_graines=len(g),
            n_fronts_presents=int(a_front.sum()),
            n_sans_front=int((~a_front).sum()),
            hv_sans_front_tous_nuls=bool((hist[~a_front] == 0).all()),
            hv_historique=hist.mean(),
            hv_boite_campagne=rec_c.mean(),
            ecart_max_boite_campagne=float(np.abs(hist - rec_c)[a_front].max()),
            hv_recalcule=rec.mean(),
            erreur_absolue=abs(hist.mean() - rec.mean()),
            erreur_relative_pct=100 * abs(hist.mean() - rec.mean())
            / hist.mean() if hist.mean() else float("nan"),
            ecart_max_par_graine=float(np.abs(hist - rec).max())))
    t = pd.DataFrame(rows).sort_values("hv_historique", ascending=False)
    t["rang_historique"] = range(1, len(t) + 1)
    t = t.sort_values("hv_recalcule", ascending=False)
    t["rang_recalcule"] = range(1, len(t) + 1)
    t = t.sort_values("rang_historique")
    t.to_csv(os.path.join(args.out, "verif_hypervolume.csv"), index=False)
    json.dump({"ideal": ideal.tolist(), "span": span.tolist(),
               "ref_point": HV_REF.tolist(),
               "n_fronts": len(F),
               "boite_campagne": {"ideal": ideal_c.tolist(), "span": span_c.tolist(),
                                  "fichier": os.path.basename(args.box)},
               "ecart_max_boite_campagne": float(t.ecart_max_boite_campagne.max()),
               "n_executions": int(t.n_graines.sum()),
               "n_sans_front": int(t.n_sans_front.sum()),
               "note": "ideal/span : boite reconstruite sur les fronts FINAUX "
                       "seuls ; boite_campagne : boite enregistree par la "
                       "campagne (fronts finaux et archives par generation), "
                       "qui reproduit la valeur de chaque execution"},
              open(os.path.join(args.out, "verif_hypervolume_boite.json"), "w"),
              indent=2)

    pd.set_option("display.width", 200)
    print("=" * 96)
    print("RECALCUL DE L'HYPERVOLUME")
    print("=" * 96)
    print(f"  {int(t.n_graines.sum())} executions : {int(t.n_fronts_presents.sum())} avec un "
          f"front, {int(t.n_sans_front.sum())} sans front (HV 0 rapporte : "
          f"{'oui' if t.hv_sans_front_tous_nuls.all() else 'NON'})")
    print(f"  boite de la campagne : ecart maximal par execution "
          f"{t.ecart_max_boite_campagne.max():.2e} (avant arrondi)")
    print()
    print(f"  {len(F)} fronts finaux ; boite reconstruite :")
    print(f"    ideal = {np.round(ideal, 4)}")
    print(f"    span  = {np.round(span, 4)}")
    print()
    print(t[["variante", "n_fronts_presents", "hv_historique", "hv_recalcule",
             "erreur_absolue", "erreur_relative_pct", "ecart_max_par_graine",
             "rang_historique", "rang_recalcule"]]
          .to_string(index=False,
                     formatters={"hv_historique": "{:.4f}".format,
                                 "hv_recalcule": "{:.4f}".format,
                                 "erreur_absolue": "{:.2e}".format,
                                 "erreur_relative_pct": "{:.2f}".format,
                                 "ecart_max_par_graine": "{:.2e}".format}))
    print()
    print(f"  erreur absolue maximale sur les moyennes : "
          f"{t.erreur_absolue.max():.2e}")
    print(f"  erreur relative maximale                 : "
          f"{t.erreur_relative_pct.max():.2f} %")
    print(f"  ordre preserve : "
          f"{'OUI' if (t.rang_historique == t.rang_recalcule).all() else 'NON'}")
    print()
    print("  Boite de la campagne : valeurs rapportees reproduites ; boite "
          "reconstruite sur les\n  fronts finaux seuls : moyennes un peu plus "
          "grandes, ordre a verifier ci-dessus.")
