# Résultats de la ré-analyse statistique

Source : `03_donnees/results.csv` (500 exécutions). Aucune simulation relancée. Généré par `scripts/reanalyse_statistique.py`.

## T1 — Méthode complète contre chaque variante, hypervolume

Wilcoxon signé apparié, Holm sur les 9 contrastes ; r_rb = corrélation rang-bisériale ; IC bootstrap 95 % sur la différence moyenne.

| contrast | n | diff | ci95_lo | ci95_hi | r_rb | shapiro_p | p_t_holm | p_wilcoxon_holm |
|---|---|---|---|---|---|---|---|---|
| enhanced - baseline_nsga3 | 50 | 0.1997 | 0.1518 | 0.2518 | 0.9983 | 6.34e-05 | 3.53e-09 | 1.56e-08 |
| enhanced - no_adaptive_ref | 50 | -0.0023 | -0.0217 | 0.0181 | -0.1429 | 0.0182 | 1.0000 | 0.7682 |
| enhanced - no_topology | 50 | 0.1641 | 0.1242 | 0.2080 | 0.9949 | 4.31e-05 | 3.53e-09 | 1.58e-08 |
| enhanced - no_constraint_mut | 50 | 0.0205 | -4.04e-04 | 0.0427 | 0.2819 | 0.1648 | 0.2255 | 0.2774 |
| enhanced - no_dqn | 50 | 0.1646 | 0.1275 | 0.2072 | 0.9949 | 1.69e-04 | 8.69e-10 | 1.58e-08 |
| enhanced - no_security | 50 | 0.1668 | 0.1282 | 0.2092 | 1.0000 | 4.39e-05 | 2.42e-09 | 1.58e-08 |
| enhanced - nsga2 | 50 | 0.2033 | 0.1546 | 0.2576 | 1.0000 | 4.58e-06 | 3.53e-09 | 1.58e-08 |
| enhanced - nsga2_enh | 50 | -4.91e-04 | -0.0162 | 0.0155 | 0.0337 | 8.71e-04 | 1.0000 | 0.8407 |
| enhanced - ctaea | 50 | 0.1908 | 0.1500 | 0.2357 | 1.0000 | 5.62e-04 | 2.03e-10 | 1.58e-08 |

Différences non normales (Shapiro p < 0,05) : 17 sur 44 tests.

## T1 bis — Exactitude, en échantillon et hors échantillon

| contrast | metric | n | diff | ci95_lo | ci95_hi | r_rb | p_wilcoxon_holm |
|---|---|---|---|---|---|---|---|
| enhanced - baseline_nsga3 | accuracy | 39 | 0.5546 | 0.5230 | 0.5871 | 1.0000 | 2.62e-07 |
| enhanced - no_adaptive_ref | accuracy | 46 | 0.0012 | -0.0119 | 0.0147 | 0.0341 | 0.8506 |
| enhanced - no_topology | accuracy | 44 | 0.2441 | 0.2262 | 0.2616 | 1.0000 | 5.30e-08 |
| enhanced - no_constraint_mut | accuracy | 43 | 0.0293 | 0.0146 | 0.0437 | 0.6207 | 0.0018 |
| enhanced - no_dqn | accuracy | 46 | 0.5183 | 0.4940 | 0.5433 | 1.0000 | 3.14e-08 |
| enhanced - no_security | accuracy | 46 | 0.4861 | 0.4605 | 0.5133 | 1.0000 | 3.14e-08 |
| enhanced - nsga2 | accuracy | 38 | 0.5641 | 0.5395 | 0.5887 | 1.0000 | 3.08e-07 |
| enhanced - nsga2_enh | accuracy | 45 | 0.0039 | -0.0111 | 0.0183 | 0.1977 | 0.5166 |
| enhanced - ctaea | accuracy | 43 | 0.5517 | 0.5267 | 0.5767 | 1.0000 | 6.69e-08 |
| enhanced - baseline_nsga3 | holdout_accuracy | 39 | 0.4541 | 0.4212 | 0.4862 | 1.0000 | 2.55e-11 |
| enhanced - no_adaptive_ref | holdout_accuracy | 46 | 2.72e-04 | -0.0194 | 0.0196 | 0.0453 | 0.7890 |
| enhanced - no_topology | holdout_accuracy | 44 | 0.2172 | 0.1925 | 0.2414 | 1.0000 | 9.09e-13 |
| enhanced - no_constraint_mut | holdout_accuracy | 43 | -0.0191 | -0.0388 | 6.24e-04 | -0.3023 | 0.1707 |
| enhanced - no_dqn | holdout_accuracy | 46 | 0.4321 | 0.4087 | 0.4560 | 1.0000 | 2.56e-13 |
| enhanced - no_security | holdout_accuracy | 46 | 0.4235 | 0.3987 | 0.4478 | 1.0000 | 1.76e-08 |
| enhanced - nsga2 | holdout_accuracy | 38 | 0.4634 | 0.4381 | 0.4892 | 1.0000 | 4.37e-11 |
| enhanced - nsga2_enh | holdout_accuracy | 45 | 0.0401 | 0.0177 | 0.0623 | 0.5101 | 0.0086 |
| enhanced - ctaea | holdout_accuracy | 43 | 0.4481 | 0.4226 | 0.4742 | 1.0000 | 4.48e-08 |

## T2 — Friedman et Nemenyi (hypervolume, 10 variantes, 50 graines)

χ² = 297.90, p = 7.28e-59, distance critique = 1.916.

Rangs moyens (1 = meilleur) : no_adaptive_ref 2.45, enhanced 2.62, nsga2_enh 2.92, no_constraint_mut 3.38, no_topology 6.29, no_security 6.42, no_dqn 6.50, ctaea 8.08, baseline_nsga3 8.17, nsga2 8.17

Non séparables de la méthode complète : no_adaptive_ref, no_constraint_mut, nsga2_enh

## T3 — Équivalence (TOST)

| contrast | n | diff | margin | p_tost | equivalent_at_0.05 |
|---|---|---|---|---|---|
| nsga2_enh vs enhanced | HV | +/-5% of HV | 50 | 4.91e-04 | 0.0125 | 0.0720 | False |
| nsga2_enh vs enhanced | HV | +/-10% of HV | 50 | 4.91e-04 | 0.0250 | 0.0019 | True |
| nsga2_enh vs enhanced | accuracy | +/-0.02 | 45 | -0.0039 | 0.0200 | 0.0194 | True |
| no_adaptive_ref vs enhanced | HV | +/-5% of HV | 50 | 0.0023 | 0.0125 | 0.1591 | False |
| no_adaptive_ref vs enhanced | HV | +/-10% of HV | 50 | 0.0023 | 0.0250 | 0.0145 | True |
| no_adaptive_ref vs enhanced | accuracy | +/-0.02 | 46 | -0.0012 | 0.0200 | 0.0044 | True |

## T4 — Effet minimal détectable (80 % de puissance, α = 0,05)

| contrast | n | observed_diff | mde_dz | mde_hv_units | mde_pct_of_baseline |
|---|---|---|---|---|---|
| nsga2 vs baseline_nsga3 (HV) | 50.0000 | -0.0036 | 0.4042 | 0.0186 | 36.6326 |
| ctaea vs baseline_nsga3 (HV) | 50.0000 | 0.0090 | 0.4042 | 0.0171 | 33.7697 |

## T5 — Exactitude en échantillon contre hors échantillon

| variant | n | accuracy_in_sample | accuracy_held_out | gap_points | gap_rel_pct | p_wilcoxon_holm |
|---|---|---|---|---|---|---|
| enhanced | 47 | 0.6602 | 0.5461 | 11.4115 | 17.2859 | 1.42e-13 |
| baseline_nsga3 | 40 | 0.1127 | 0.1006 | 1.2095 | 10.7290 | 2.89e-04 |
| no_adaptive_ref | 48 | 0.6549 | 0.5434 | 11.1458 | 17.0191 | 9.78e-09 |
| no_topology | 45 | 0.4247 | 0.3347 | 8.9990 | 21.1894 | 2.59e-08 |
| no_constraint_mut | 43 | 0.6402 | 0.5722 | 6.7969 | 10.6172 | 1.59e-12 |
| no_dqn | 47 | 0.1440 | 0.1158 | 2.8162 | 19.5554 | 1.51e-07 |
| no_security | 46 | 0.1773 | 0.1259 | 5.1479 | 29.0295 | 5.12e-13 |
| nsga2 | 38 | 0.1043 | 0.0865 | 1.7739 | 17.0093 | 2.89e-04 |
| nsga2_enh | 45 | 0.6632 | 0.5121 | 15.1060 | 22.7785 | 5.12e-13 |
| ctaea | 43 | 0.1189 | 0.1077 | 1.1186 | 9.4112 | 2.89e-04 |

Méthode complète : 0.660 → 0.546 ; NSGA-III vanilla : 0.113 → 0.101. Rapport complète/vanilla : 5.86 en échantillon, 5.43 hors échantillon.

Contrastes encore significatifs hors échantillon (Wilcoxon-Holm) : enhanced - baseline_nsga3, enhanced - no_topology, enhanced - no_dqn, enhanced - no_security, enhanced - nsga2, enhanced - nsga2_enh, enhanced - ctaea

Contrastes perdus hors échantillon : enhanced - no_adaptive_ref, enhanced - no_constraint_mut

## T6 — Tendances sur les balayages (Jonckheere-Terpstra, Holm)

| sweep | variant | metric | n | spearman_rho | p_jt_holm | trend_significant |
|---|---|---|---|---|---|---|
| fanet_sens_dbm | enhanced | accuracy | 25 | 0.034 | 1.000 | False |
| fanet_sens_dbm | enhanced | cyber_out | 25 | -0.863 | 1.25e-04 | True |
| fanet_sens_dbm | enhanced | conn | 25 | -0.931 | 1.97e-06 | True |
| fanet_sens_dbm | no_dqn | accuracy | 25 | -0.938 | 1.80e-06 | True |
| fanet_sens_dbm | no_dqn | cyber_out | 25 | -0.857 | 1.96e-04 | True |
| fanet_sens_dbm | no_dqn | conn | 25 | -0.905 | 5.34e-06 | True |
| jamming_density | enhanced | accuracy | 27 | -0.830 | 4.70e-05 | True |
| jamming_density | enhanced | cyber_out | 27 | -0.209 | 1.000 | False |
| jamming_density | enhanced | conn | 27 | -0.365 | 0.743 | False |
| jamming_density | no_dqn | accuracy | 27 | -0.435 | 0.201 | False |
| jamming_density | no_dqn | cyber_out | 27 | -0.190 | 1.000 | False |
| jamming_density | no_dqn | conn | 27 | -0.153 | 1.000 | False |
| K_uav | enhanced | accuracy | 20 | 0.592 | 0.148 | False |
| K_uav | enhanced | cyber_out | 20 | 0.372 | 0.762 | False |
| K_uav | enhanced | conn | 20 | 0.907 | 1.25e-04 | True |
| K_uav | no_dqn | accuracy | 20 | 0.723 | 0.022 | True |
| K_uav | no_dqn | cyber_out | 20 | 0.664 | 0.051 | False |
| K_uav | no_dqn | conn | 20 | 0.853 | 9.18e-04 | True |
| spoofing_intensity | enhanced | accuracy | 30 | 0.049 | 1.000 | False |
| spoofing_intensity | enhanced | cyber_out | 30 | -0.103 | 1.000 | False |
| spoofing_intensity | enhanced | conn | 30 | -0.042 | 1.000 | False |
| spoofing_intensity | no_dqn | accuracy | 30 | 0.289 | 1.000 | False |
| spoofing_intensity | no_dqn | cyber_out | 30 | -0.126 | 1.000 | False |
| spoofing_intensity | no_dqn | conn | 30 | -0.012 | 1.000 | False |

## T7 — Admissibilité de l'étape 2

0 plan(s) admissible(s) sur 15 ; budget 40 gen x pop 80 ; S_crit entre 0.191 et 0.419 pour un seuil de 0.70 ; violation moyenne 0.375.
