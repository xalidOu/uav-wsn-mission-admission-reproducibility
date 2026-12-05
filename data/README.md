# Data

Every file here is an output of the runs reported in the article, kept as
written. File and column names partly follow the authors' French working
vocabulary; the main ones are translated below.

## `stage1/` — Stage 1 (five objectives, 50 matched seeds)

`results_final/` is the output folder of
`code/stage1/uav_wsn_moo_v2.py --mode final` and `--mode sensitivity`.

| File | Content |
|---|---|
| `results.csv` | one row per run (10 variants × 50 seeds = 500 rows): hypervolume, best objective values, held-out scores, connectivity, detector rates |
| `F_<variant>_seed<s>.npy` | final Pareto front of each admissible run (442 files) |
| `hv_<variant>_seed<s>.npy` | per-generation hypervolume of each run |
| `hv_norm_box.npy` | normalisation box of the campaign (row 0: ideal point, row 1: span), built over the final fronts and the per-generation archives and saved with `results.csv`; every reported hypervolume is reproduced in it (Appendix B) |
| `summary_mean_std.csv`, `stats_vs_baseline.csv` | summaries written by the engine |
| `sensitivity_<param>.csv` | sensitivity sweeps (Figures 4–7): scenario seeds 3000–3004 |
| `table_hyperparams.tex` | Table C.14 as saved with the results (R_F to one decimal; the article's version, with 3.15 km, is `manuscript/source/table_hyperparams.tex`) |
| `fig_*.png` | figures drawn by the engine at the end of the campaign (not used in the article) |

`logs/` holds the console logs of the campaign (`final.log`) and of the four
sweeps (`sens_a.log` … `sens_d.log`).

Variant names: `enhanced` full method; `baseline_nsga3` vanilla NSGA-III;
`no_adaptive_ref`, `no_topology`, `no_constraint_mut`, `no_dqn` (no local
policy layer), `no_security` (frozen trust genes) are ablations; `nsga2`,
`nsga2_enh` (NSGA-II with our operators), `ctaea` are external baselines.

## `stage2_40x80/` and `stage2_300x120/` — Stage 2 (three objectives)

Scenario seeds 1000, 1001 and 1002; five local policies: `A_dqn` (learned),
`B_deterministic_local`, `C_adaptive_reauth`, `D_store_forward` (deferred
validation), `E_reject_disconnected` (no local capability).

| Folder or file | Content |
|---|---|
| `run/` (40 × 80), `runs/gen300_pop120_scrit0.70/seed_<s>/` (300 × 120) | `pop_<s>_<policy>.npz`: final population (X, F, G); `solutions.json`: chromosome of the selected plan; `traces_<s>_<policy>.csv`: one row per report of the selected plan; `reopt_corrected.csv`: one row per plan; `manifest.json`: settings and code hashes |
| `runs/.../reopt_stage2_merged.csv`, `bilan_phase1.*` | the 15 plans at 300 × 120, merged; comparison with 40 × 80 |
| `diagnostics/etape2_300x120/` | replays at fixed plan: `croisement/` (crossing of A, B, C), `croisement_DE/` (D and E), `reaffectation/` (repair of assignments), `v1_budget/` (budget-aware repair), `effets_indirects/`, `diag_*.csv` (non-collection), `verification*.json` (replay checks) |
| `diagnostics/` (40 × 80) | the same diagnostics on the 40 × 80 plans (not used in the article's results) |
| `logs/` | console logs of the runs |

Trace columns (one row per expected report): `scenario_seed`, `plan`,
`policy`, `sensor`, `priority`, `is_critical`, `is_spoofed`, `rp` (assigned
relay), `t_gen`, `t_slot`, `collected`, `susp_at_decision`, `k_eff`
(authentication rounds), `verdict_pass` (detector), `admitted`, `t_admit`,
`lost_capacity`, `delivered`, `t_deliver`, `age_at_reception_s`,
`transport_delay_s`, `on_time`, `non_delivery_cause` (`livre` delivered,
`non_collecte` not collected, `refus_politique_reseau` refused at admission,
`rejet_detecteur` rejected by the detector). Diagnostic labels: `lien_inexploitable` unusable link,
`relais_detruit` destroyed relay, `budget_epuise` exhausted presence budget,
`avant`/`apres` before/after the repair.

## `dqn_policies/`

`policy_seed<s>.pkl`: the learned policy A of scenario `<s>` (pickle of a dict
with the network under `"dqn"`), trained with `code/stage2/src/train_dqn.py`
(500 episodes) and reused unchanged at both budgets. The same files are kept
in `stage2_40x80/run/`, where the run wrote them (identical SHA-256).

## `omnetpp_validation/`

`fanet_validation_300x120/` holds the packet-level check reported in the
article (Section 3.2.4, Figure 3): five plans of the final campaign.
`fanet_validation_40x80/` holds the same check on the corresponding five
plans of the 40 × 80 budget, run earlier and kept as a reference. Both have
the same structure:

| Folder or file | Content |
|---|---|
| `traces/<plan>.movements` | UAV trajectories (BonnMotion), written by `exporter_plans.py` |
| `plans.ini` | one OMNeT++ configuration per plan (trace file, sim-time-limit) |
| `reference_analytique/<plan>.csv` | the disc model's reachability, per UAV and per second |
| `results/<plan>_vectors.csv` | OMNeT++/INET result vectors exported with `opp_scavetool` |
| `logs/`, `export_report.json` | simulation logs; trajectory rebuild report |
