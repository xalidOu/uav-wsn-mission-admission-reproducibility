"""Check that every STAGE-1 number stated in the manuscript prose matches the
recomputed value. Reads 05_manuscrit/article.tex and 07_build/verif_*.json;
writes 07_build/concordance.txt. Nothing else is touched. Stage-2 figures
(300 x 120 plans) are checked by
2026_11_15_revision_Q1/scripts/verif_coherence_etape2.py."""
import os, re, json, sys

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: optional argument: another copy of the manuscript (e.g. the
#: self-contained source); its report goes to concordance_<name of its folder>.txt
TEX_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ICI, "05_manuscrit", "article.tex")
SORTIE = ("concordance.txt" if len(sys.argv) <= 1 else
          "concordance_" + os.path.basename(os.path.dirname(os.path.abspath(TEX_PATH))) + ".txt")
print("manuscrit controle :", TEX_PATH)
tex = open(TEX_PATH, encoding="utf-8").read()
camp = json.load(open(os.path.join(ICI, "07_build", "verif_campagne.json")))
sens = json.load(open(os.path.join(ICI, "07_build", "verif_sensibilite.json")))
m = camp["moyennes"]

#: (libelle, valeur recalculee, format attendu dans le texte)
C = [
 ("HV methode complete",      m["enhanced"]["hv_moy"],        "0.250"),
 ("HV NSGA-III nu",           m["baseline_nsga3"]["hv_moy"],  "0.051"),
 ("HV NSGA-II + operateurs",  m["nsga2_enh"]["hv_moy"],       "0.251"),
 ("HV sans genes de confiance", m["no_security"]["hv_moy"],   "0.084"),
 ("HV sans politique locale", m["no_dqn"]["hv_moy"],          "0.0859"),
 ("HV sans croisement topo",  m["no_topology"]["hv_moy"],     "0.0864"),
 ("HV sans genes, 4 dec.",    m["no_security"]["hv_moy"],     "0.0837"),
 ("exactitude complete",      m["enhanced"]["acc_moy"],       "66.0"),
 ("exactitude baseline",      m["baseline_nsga3"]["acc_moy"], "11.3"),
 ("exactitude sans politique", m["no_dqn"]["acc_moy"],        "0.144"),
 ("exactitude sans genes",    m["no_security"]["acc_moy"],    "0.177"),
 ("taux admissible complet",  m["enhanced"]["taux_faisable"], "0.94"),
 ("taux admissible baseline", m["baseline_nsga3"]["taux_faisable"], "0.80"),
 ("cyber hors ech. complete (46 app.)", camp["securite"]["composite_plein"], "0.216"),
 ("cyber hors ech. ablation (46 app.)", camp["securite"]["composite_no_dqn"], "0.258"),
 ("integrite complete",       camp["securite"]["s2_plein"],   "0.9638"),
 ("integrite ablation",       camp["securite"]["s2_no_dqn"],  "0.8262"),
 ("ecart min-moy vs composite", camp["securite"]["ecart_minmoy_vs_composite_plein"], "0.0230"),
 ("ecart max",                camp["securite"]["ecart_max_plein"], "0.155"),
 ("correlation s3 hors ech.", camp["correlation_s3_connectivite"]["r_holdout"], "0.914"),
 ("correlation s3 en ech.",   camp["correlation_s3_connectivite"]["r_in_sample"], "0.913"),
 ("ecart composite, points",  camp["fuite"]["ecart_composite_pts"], "2.5"),
 ("ecart s1, points",         camp["fuite"]["ecart_s1_pts"],  "13.1"),
 ("connectivite moyenne",     camp["connectivite"]["conn_moy_toutes_variantes"], "36"),
 ("RP deconnectes moyens",    camp["connectivite"]["n_rp_deconnectes_moy_toutes"], "20.0"),
 ("paires restantes exactitude", camp["appariement_accuracy_plein_vs_baseline"]["n_paires_restantes"], "39"),
 ("graines exclues",          camp["appariement_accuracy_plein_vs_baseline"]["n_union"], "11"),
 #: 2026-11-18 : les 23 valeurs de l'etape 2 (plans 40 x 80 archives) ont ete
 #: retirees ; l'article utilise desormais les plans 300 x 120, controles par
 #: 2026_11_15_revision_Q1/scripts/verif_coherence_etape2.py.
 ("fuite max portee",         sens["portee_air_air"]["enhanced"]["ecart_fuite_max"], "0.526"),
 ("fuite mediane portee",     sens["portee_air_air"]["enhanced"]["ecart_fuite_median"], "0.035"),
 ("fuite max flotte",         sens["taille_flotte"]["enhanced"]["ecart_fuite_max"], "0.085"),
 ("fuite max brouillage",     sens["brouillage"]["enhanced"]["ecart_fuite_max"], "0.020"),
 ("fuite max usurpation",     sens["usurpation"]["enhanced"]["ecart_fuite_max"], "0.021"),
]

lignes, ko = [], 0
for lab, val, attendu in C:
    present = attendu in tex
    #: la valeur recalculee doit elle-meme s'arrondir sur `attendu`
    try:
        dec = len(attendu.split(".")[1]) if "." in attendu else 0
        v = float(val)
        v = v * 100 if (dec <= 1 and abs(v) < 1 and float(attendu) > 1) else v
        coherent = abs(round(abs(v), dec) - abs(float(attendu))) < 10 ** (-dec)
    except Exception:
        coherent = str(val) == attendu
    ok = present and coherent
    ko += 0 if ok else 1
    lignes.append(f"{'OK   ' if ok else 'ECART'}  {lab:38s} recalcule={val!r:>22}"
                  f"  texte={attendu!r}"
                  f"{'' if present else '  [ABSENT DU TEXTE]'}"
                  f"{'' if coherent else '  [ARRONDI INCOHERENT]'}")

lignes.append("")
lignes.append(f"{len(C)} valeurs verifiees, {ko} ecart(s).")
txt = "\n".join(lignes)
open(os.path.join(ICI, "07_build", SORTIE), "w").write(txt + "\n")
print(txt)
