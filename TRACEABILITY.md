# Traceability index

For every figure, table and main result of the article: the saved inputs, the
script that produces it, and the command. Paths are relative to the package
root. `W/` stands for `build/workspace/`, the authors' layout that
`regenerate.py` rebuilds from the package (see its `LAYOUT` table). After a
first `python regenerate.py`, any single step can be rerun alone from
`build/workspace/` with `python <script>`, as listed in `regenerate.py`
(`STEPS`). Path B (rerunning the experiments) is described in `README.md`.

Two kinds of identity are used, and kept apart:

- byte-for-byte identity: `code/historical_engines/` holds the two engines
  exactly as they produced the saved results. Their SHA-256 are the
  historical ones: the Stage-1 campaign engine, and the value that the saved
  Stage-2 run manifests (`manifest.json`, key `sha256_code`) record for
  `uav_wsn_moo_v3.py`. Every other Stage-2 source file in `code/stage2/src/`
  is byte-identical to its recorded value. These records are left as they
  were.
- equivalence of the executable code: in the engines in use
  (`code/stage1/uav_wsn_moo_v2.py`, `code/stage2/src/uav_wsn_moo_v3.py`), a
  few comments and one docstring line were corrected. Their bytes, hence
  their SHA-256, differ from the historical ones, but their compiled bytecode
  is byte-identical, line numbers included, and they compute the same values
  (`code/PATCHES.md`).

`code/ORIGINS.csv` gives the source and SHA-256 of every file. Elsewhere in
`code/`, one script had its input paths adapted and a few analysis and
figure scripts had comments or docstrings edited, their executable code
unchanged; two scripts written for this package follow the renamed
manuscript files (`code/PATCHES.md`). The manuscript is
`manuscript/source/uav_wsn_mission_admission.tex`; in `W/` it keeps the
authors' working name `05_manuscrit/article.tex`.

## Figures

| Figure | File | Inputs | Script | Path A (regenerate) | Path B (rerun) |
|---|---|---|---|---|---|
| 1 Scenario (schematic, not to scale) | `fig_scenario_schematic.png` | none: illustration composed by the authors in Canva and retouched with generative AI (stated in the caption and in the AI declaration), `manuscript/figures_supplied/` | none (not drawn from data) | copied as supplied to `W/04_figures/` | same |
| 2 Architecture (schematic) | `fig_architecture_schematic.pdf` (vector) | none (schematic): the layout of an illustration composed by the authors in Canva and retouched with generative AI (stated in the caption and in the AI declaration), the content of their earlier schematic `code/figures/make_fig_architecture_revise.py`, the notation of the text ($b_m$) | `code/figures/make_fig_architecture_schematic.py` | `python regenerate.py` → `W/04_figures/` | same |
| 3 Packet-level check | `fig_validation_omnetpp.pdf` | five 300 × 120 plans: `data/omnetpp_validation/fanet_validation_300x120/{reference_analytique,results}/` | `code/omnetpp/figure_validation.py fanet_validation_300x120` | → `W/2026_11_15_revision_Q1/chantier_B_omnetpp/fanet_validation_300x120/` | README §B5 |
| 4 Air-to-air range | `fig_sensitivity_fanet_sens_dbm.png` | `data/stage1/results_final/sensitivity_fanet_sens_dbm.csv` | `make_figures.py` → `plot_sensitivity()` | → `W/04_figures/` | README §B1 (sweep `fanet_sens_dbm`) |
| 5 Fleet size | `fig_sensitivity_K_uav.png` | `…/sensitivity_K_uav.csv` | same | same | sweep `K_uav` |
| 6 Jamming density | `fig_sensitivity_jamming_density.png` | `…/sensitivity_jamming_density.csv` | same | same | sweep `jamming_density` |
| 7 Spoofing intensity | `fig_sensitivity_spoofing_intensity.png` | `…/sensitivity_spoofing_intensity.csv` | same | same | sweep `spoofing_intensity` |

The values shown in Figures 1 and 2 and in their captions are those of the
configuration (Table C.14: N = 120, 12 spoofed, M = 30, 20 % destroyed, 15 %
of survivors jammed, K = 4, R_F = 3145.6 m ≈ 3.15 km). `make_figures.py` also
draws a reference view that the article does not use: the engine's map of the
realised scenario of seed 1000 (`fig_scenario_map_engine.png`).

## Tables

| Table | File (in `W/`) | Inputs | Script |
|---|---|---|---|
| 1 Notation | written in `article.tex` | — | — |
| 2 The two evaluation stages | written in `article.tex` | settings of the two engines | — |
| 3 Stage-1 performance | `07_build/tables/tab_campagne.tex` | `data/stage1/results_final/results.csv`, `stats_vs_baseline.csv` | `code/analysis/stage1/tables_manuscrit.py` |
| 4 Held-out accuracy | `2026_11_15_revision_Q1/tableaux_statistiques/tab_exactitude_holdout.tex` | `results.csv` | `code/analysis/statistics/reanalyse_statistique.py` |
| 5 Ablations | `07_build/tables/tab_ablations.tex` | `results.csv` | `tables_manuscrit.py` |
| 6 Held-out security | `07_build/tables/tab_securite.tex` | `results.csv` | `tables_manuscrit.py` |
| 7 S_crit at both budgets | `2026_11_15_revision_Q1/tableaux_etape2/tab_etape2_plans.tex` | `data/stage2_300x120/runs/gen300_pop120_scrit0.70/reopt_stage2_merged.csv`, `data/stage2_40x80/run/reopt_corrected.csv` | `code/analysis/stage2/tables_etape2_300x120.py` |
| 8 Non-collection mechanisms | `…/tableaux_etape2/tab_non_collecte.tex` | `data/stage2_300x120/diagnostics/etape2_300x120/diag_partition.csv` | `tables_etape2_300x120.py` |
| 9 Crossing means | `…/tableaux_etape2/tab_croisement.tex` | `…/etape2_300x120/croisement/croisement.csv` | `tables_etape2_300x120.py` |
| 10 Plan by plan | `…/tableaux_etape2/tab_plan_par_plan.tex` | same | `tables_etape2_300x120.py` |
| 11 D and E | `…/tableaux_etape2/tab_capacite.tex` | `…/etape2_300x120/croisement_DE/{croisement_DE,decisions_D_vs_E}.csv`, `…/croisement/croisement.csv` | `code/analysis/stage2/analyse_DE.py` |
| B.12 Hypervolume recomputation | `07_build/tables/tab_hv_recalcul.tex` | the 442 fronts `data/stage1/results_final/F_*.npy` and the campaign's box `hv_norm_box.npy` (written by `monte_carlo_parallel` with `results.csv`; SHA-256 in `code/ORIGINS.csv`) → `W/03_donnees/verif_hypervolume.csv` | `code/analysis/stage1/verif_hypervolume.py`, then `tables_manuscrit.py`; values checked by `check_key_numbers.py` |
| C.13 Robustness of the tests | `…/tableaux_statistiques/tab_robustesse_hv.tex` | `results.csv` | `reanalyse_statistique.py` |
| C.14 Hyperparameters | `manuscript/source/table_hyperparams.tex` | **written by hand, not generated by a script** (as stated in Appendix C.3 and in the Data availability section). The copy saved with the Stage-1 results (`data/stage1/results_final/`) gives R_F to one decimal (3.1 km); the article gives the engine's 3145.6 m to two decimals (3.15 km), as in the text and Figures 1–2 | `code/analysis/stage1/check_hyperparameters.py` checks the 40 values that the code holds as constants (40/40 agree); the other 20 rows (optimiser and agent settings of both stages, severe-damage radius, presence-budget ranges, Stage-2 threshold, hold-out draws) are not checked automatically. The stage-specific rows come from the code: presence budget 0–60 s (`uav_wsn_moo_v2.decode`, `h_max=60`) and 0–90 s (`reopt_corrected.py`, `h_max=90`); DQN 6 inputs, 4 actions, 600 episodes in Stage 1 (`AgenticDQN.STATE_DIM`, `N_ACTIONS`, `run_experiment_v2(dqn_episodes=600)`) and 7 inputs, 4 outputs of which 3 used, 500 episodes in Stage 2 (`uav_wsn_moo_v3.AgenticDQN.STATE_DIM`, `N_ACTIONS_USED`, `RC_EPISODES`/`run_stage2.py --episodes 500`); Stage-2 NSGA-II with pymoo's default operators (`NSGA2(pop_size=…, sampling=…)`) |
| D.15 Comparison with the works reviewed | inline in `article.tex` (Appendix D) | **written by hand** from the cited works (their full texts, or their abstracts where a cell reads n.v.) | none: not derived from the data |

All tables of Path A are compared byte for byte with `expected_outputs/`.

## Main results (abstract, highlights, conclusion)

Each number below is recomputed by Path A and checked against the text of
the manuscript by `check_key_numbers.py` (every number of the abstract, the
figures of Appendix B and the shares of the conclusion, 24 values),
`verif_04_concordance.py` (Stage 1, 32 values),
`verif_coherence_etape2.py` (Stage 2, 124 checks) or
`check_omnetpp_numbers.py` (Section 3.2.4, 8 checks).

| Result | Where it is computed | Saved inputs | Checked by |
|---|---|---|---|
| Fleet connected 36 % of the time; about 20 of 24 RPs served while disconnected | `verif_01_campagne.py` → `W/07_build/verif_campagne.json`: `connectivite.conn_moy_toutes_variantes`, `n_rp_deconnectes_moy_toutes` | `results.csv` (`fanet_conn_frac`, `n_rp_disconnected`) | `verif_04_concordance.py` |
| Hypervolume 0.051 → 0.250; ablations ≈ 0.085 (0.0864, 0.0859, 0.0837); admissible-run rate 0.80 → 0.94 | `verif_campagne.json`: `moyennes.<variant>.hv_moy`, `taux_faisable`; Tables 3 and 5 | `results.csv` | `verif_04_concordance.py` |
| Genuine reports accepted, held out, 10.1 % → 54.6 % (in sample 11.3 % → 66.0 %, factors 5.8 and 5.4) | `reanalyse_statistique.py` → `tableaux_statistiques/T5_exactitude_in_vs_held_out.csv`; Table 4 | `results.csv` (`holdout_accuracy`) | Table 4 compared with `expected_outputs/`; 66.0 and 11.3 by `verif_04_concordance.py` |
| Leakage: composite gap 2.5 points, detection gap 13.1 points | `verif_campagne.json`: `fuite.ecart_composite_pts`, `fuite.ecart_s1_pts` | `results.csv` | `verif_04_concordance.py` |
| NSGA-II with the same components: equivalent hypervolume (TOST) | `tableaux_statistiques/T3_tost_equivalence.csv` | `results.csv` | compared with `expected_outputs/` |
| No admissible plan on the three scenarios at the two budgets; S_crit 0.26–0.51 at 300 × 120; populations converged | `tables_etape2_300x120.py` → `tableaux_etape2/resume_etape2.json`: `plans_both_budgets.*`; Table 7; convergence (median = best) in `data/stage2_300x120/runs/gen300_pop120_scrit0.70/bilan_phase1.csv` | `reopt_stage2_merged.csv`, `run/reopt_corrected.csv`, `pop_*.npz` | `verif_coherence_etape2.py` |
| 70 % of expected legitimate reports never collected; three quarters assigned to destroyed or unreachable relays (47.1 % + 28.9 % = 76.0 %) | `resume_etape2.json`: `partition.L.nc_pct_pop`, `partition.L.{lien_inexploitable,relais_detruit}.pct_nc`; Table 8 | `diagnostics/etape2_300x120/diag_partition.csv` | `verif_coherence_etape2.py` |
| Repair of assignments: S_gen 0.200 → 0.230, S_crit 0.404 → 0.394; 168 critical reports → 90 collected, 7 on time | `diagnostics/etape2_300x120/verification_reaffectation.json` (`figures`); `complements_reaffectation.py`, `suivi_168_critiques.py`, `pourquoi_7_sur_90.py` → `tableaux_etape2/{complements_reaffectation,suivi_168,pourquoi_7_sur_90}.json` (`suivi_168_critiques.py` also writes `reaffectation/suivi_critiques_lien_inexploitable.csv`, which `pourquoi_7_sur_90.py` reads) | `diagnostics/etape2_300x120/reaffectation/` | `verif_coherence_etape2.py` |
| Learned policy vs rules on 8 fixed plans: better on 2, worse on 2, tied on 4; best on its own plan in 1 scenario of 3 | `complements_croisement.py` → `tableaux_etape2/complements_croisement.json` (`counts`); `resume_etape2.json` (`own_plan_S_crit`); Table 10 | `diagnostics/etape2_300x120/croisement/croisement.csv` | `verif_coherence_etape2.py` |
| Resource profile: 13.30 s vs 33.95 s of authentication, 13.25 vs 72.25 tactical rounds | `resume_etape2.json`: `means_over_distinct_plans`; Table 9 | same | `verif_coherence_etape2.py` |
| Withdrawing admission while disconnected lowers S_crit by 0.166 (0.17); 4 forged reports; 60 critical reports on time with D and not E | `analyse_DE.py` → `tableaux_etape2/capacite_DE.json`: `D_minus_E_S_crit`, `of_which_spoofed_total`, `crit_on_time_D_not_E_total`; Table 11 | `diagnostics/etape2_300x120/croisement_DE/` | `verif_coherence_etape2.py` |
| D reaches the best S_crit of A, B or C on 6 of 8 plans | `capacite_DE.json`: `D_vs_best_ABC_S_crit` | same | `verif_coherence_etape2.py` |
| Disc model and OMNeT++/INET agree at 99.4 % of probed instants: mean of the five per-plan rates (99.1–99.7 %), 43 200 probes, five 300 × 120 plans | `code/omnetpp/compare_resultats.py fanet_validation_300x120` → `fanet_validation_300x120/comparaison.csv` (mean of `agreement`, sum of `probes`); Figure 3; both budgets side by side in `comparaison_budgets.{csv,md}` (`comparer_budgets.py`) | `data/omnetpp_validation/fanet_validation_300x120/{reference_analytique,results}/`; reference: `fanet_validation_40x80/` (99.26 %, 43 004 probes) | `check_omnetpp_numbers.py` |
| Replay validation: every Stage-2 replay reproduces the optimisation traces (0 mismatches over 1 080 reports) | `diagnostics/etape2_300x120/verification.json` (`R1_*`), written by `code/stage2/diagnostics_300x120.py` | saved runs | `verif_coherence_etape2.py` |

## Seeds

| Experiment | Seeds | Where set |
|---|---|---|
| Stage-1 campaign | scenario seed 1000 + s, run seed s, s = 0…49 | `monte_carlo_parallel()` in `code/stage1/uav_wsn_moo_v2.py` |
| Stage-1 sensitivity | scenario seed 3000 + s, run seed s, s = 0…4 | `run_sensitivity()` |
| Stage-1 held-out attacks | 20 draws per run | engine (`holdout`) |
| Stage-2 scenarios | 1000, 1001, 1002 | `run_stage2.py --seeds` |
| DQN training (Stage 2) | `run_seed = scenario − 1000`, 500 episodes; retraining reproduces the saved policies bit for bit (`code/stage2/check_policy_retrain.py`) | `reopt_corrected.py` → `train_dqn.train_policy` |
| OMNeT++/INET | `seed-0-mt = 1` | `code/omnetpp/fanet_validation/omnetpp.ini` |
