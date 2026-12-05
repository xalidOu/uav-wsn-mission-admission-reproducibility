"""Stage-2 diagnostics on the 15 plans optimised at 300 x 120.

Runs the ARCHIVED scripts unmodified (src/exp_croisement_politiques.py and
src/diag_non_collecte.py); only their module-level input/output folders are
redirected to the new plans. No NSGA-II run, no retraining.

Checks performed before any result is used:
  R1  each plan replayed with its own policy reproduces, report by report, the
      traces saved by the optimisation run (8 columns), and its S_crit / S_gen
      equal the values logged for the selected candidate;
  R2  the non-collection partition counts equal the counts in the traces and
      in the run's CSV (|L|, |L∩C|, non-collected), and the three mechanisms
      sum to the total on every plan;
  R3  radio coverage: for every critical legitimate sensor, does at least one
      operational relay offer a usable link? and, for the non-collected ones
      classed "no usable link", did the plan assign them to an unusable link
      while a usable one existed?
Outputs: etape2_300x120/ (croisement.csv, verification_*.csv, diag_*.csv,
console logs) and a summary verification.json.
"""
import contextlib
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
RUN = HERE / "results" / "gen300_pop120_scrit0.70"
OUT = HERE / "etape2_300x120"
REAFF = OUT / "reference_traces"
sys.path.insert(0, str(SRC))

import uav_wsn_moo_v3 as v3                       # noqa: E402

OUT.mkdir(exist_ok=True)
REAFF.mkdir(exist_ok=True)

# ---- 1. assemble the 15 plans exactly as the archived scripts expect -----
sols = []
for d in sorted(RUN.glob("seed_*")):
    sols += json.loads((d / "solutions.json").read_text())
    for f in d.glob("traces_*.csv"):
        shutil.copy2(f, OUT / f.name)                              # diag input
        seed, pol = f.stem.split("_", 2)[1:]
        shutil.copy2(f, REAFF / f"traces_avant_{seed}_{pol}.csv")  # R1 reference
assert len(sols) == 15, len(sols)
(OUT / "solutions.json").write_text(json.dumps(sols))
for pkl in (HERE / "archived_policies").glob("policy_seed*.pkl"):
    shutil.copy2(pkl, OUT / pkl.name)                              # same DQN as the run
merged = pd.read_csv(RUN / "reopt_stage2_merged.csv").set_index(
    ["scenario_seed", "policy"])

# ---- 2. crossing (archived script, redirected) ---------------------------
import exp_croisement_politiques as X              # noqa: E402
X.SRC, X.REAFF, X.OUT = str(OUT), str(REAFF), str(OUT / "croisement")
Path(X.OUT).mkdir(exist_ok=True)
log = io.StringIO()
with contextlib.redirect_stdout(log):
    X.run()                                        # asserts 0 diagonal mismatch
(OUT / "croisement_console.txt").write_text(log.getvalue())
cr = pd.read_csv(Path(X.OUT) / "croisement.csv")
vd = pd.read_csv(Path(X.OUT) / "verification_diagonale.csv")

# R1b: S_crit / S_gen of the diagonal == values logged by the optimisation run
diag = cr[cr.diagonale]
r1 = []
for _, r in diag.iterrows():
    ref = merged.loc[(r.scenario_seed, r.plan_origine)]
    r1.append({"scenario_seed": r.scenario_seed, "plan": r.plan_origine,
               "S_crit_replay": r.S_crit, "S_crit_run": ref.sol_S_crit,
               "S_gen_replay": r.S_gen, "S_gen_run": ref.sol_S_gen,
               "ok": bool(np.isclose(r.S_crit, ref.sol_S_crit)
                          and np.isclose(r.S_gen, ref.sol_S_gen))})
r1 = pd.DataFrame(r1)
r1.to_csv(OUT / "verification_diagonale_scores.csv", index=False)

# ---- 3. non-collection diagnosis (archived script, redirected) -----------
import diag_non_collecte as D                     # noqa: E402
D.RES = str(OUT)
log = io.StringIO()
with contextlib.redirect_stdout(log):
    t1, t2, t3 = D.table1_partition(), D.table2_budget(), D.table3_ordonnancement()
    for nm, t in (("partition", t1), ("budget", t2), ("ordonnancement", t3)):
        t.to_csv(OUT / f"diag_{nm}.csv", index=False)
    sys.argv = ["diag_non_collecte.py"]
    exec(compile(Path(D.__file__).read_text(encoding="utf-8").split(
        'if __name__ == "__main__":', 1)[1].replace("\n    ", "\n"),
        D.__file__, "exec"), D.__dict__)           # the archived printout
(OUT / "diag_non_collecte_console.txt").write_text(log.getvalue())

# R2: counts vs traces and vs the run's CSV
r2 = []
for _, r in t1.iterrows():
    tr = pd.read_csv(OUT / f"traces_{r.scen}_{r.policy}.csv")
    L = ~tr.is_spoofed
    m = L & tr.is_critical if r.population == "LC" else L
    ref = merged.loc[(r.scen, r.policy)]
    run_n = ref.sol_n_LC if r.population == "LC" else ref.sol_n_L
    run_nc = (ref.sol_echec_LC_non_collecte if r.population == "LC"
              else ref.sol_echec_L_non_collecte)
    r2.append({"scen": r.scen, "policy": r.policy, "population": r.population,
               "n_pop_diag": r.n_pop, "n_pop_traces": int(m.sum()), "n_pop_run": int(run_n),
               "nc_diag": r.n_non_collecte, "nc_traces": int((m & ~tr.collected).sum()),
               "nc_run": int(run_nc),
               "partition_sums": int(r.relais_detruit + r.lien_inexploitable
                                     + r.budget_epuise) == int(r.n_non_collecte)})
r2 = pd.DataFrame(r2)
r2["ok"] = ((r2.n_pop_diag == r2.n_pop_traces) & (r2.nc_diag == r2.nc_traces)
            & (r2.n_pop_traces == r2.n_pop_run) & (r2.nc_traces == r2.nc_run)
            & r2.partition_sums)
r2.to_csv(OUT / "verification_effectifs.csv", index=False)

# ---- 4. R3 radio coverage ------------------------------------------------
r3 = []
for s in sols:
    sc = v3.QuakeScenario(seed=s["scenario_seed"]).realize()
    a = v3.decode(np.array(s["x"]), sc, h_max=90.0)[0]
    tr = pd.read_csv(OUT / f"traces_{s['scenario_seed']}_{s['policy']}.csv")
    alive = sc.rp_alive_mask()
    LC = (~tr.is_spoofed & tr.is_critical).to_numpy()
    any_link = np.isfinite(sc.tx_time[:, alive]).any(axis=1)
    own_link = np.isfinite(sc.tx_time[np.arange(sc.N), a]) & alive[a]
    nc = ~tr.collected.to_numpy(bool)
    radio_nc = nc & LC & alive[a] & ~np.isfinite(sc.tx_time[np.arange(sc.N), a])
    r3.append({"scen": s["scenario_seed"], "policy": s["policy"],
               "LC": int(LC.sum()),
               "LC_without_any_usable_link": int((LC & ~any_link).sum()),
               "LC_assigned_to_unusable_link": int((LC & ~own_link).sum()),
               "LC_nc_no_usable_link": int(radio_nc.sum()),
               "of_which_had_usable_alternative": int((radio_nc & any_link).sum())})
r3 = pd.DataFrame(r3)
r3.to_csv(OUT / "verification_couverture_radio.csv", index=False)

summary = {
    "R1_diagonal_trace_mismatches": int(vd.ecarts_total.sum()),
    "R1_diagonal_reports_checked": int(vd.n_rapports.sum()),
    "R1_scores_reproduced": f"{int(r1.ok.sum())}/{len(r1)}",
    "R2_counts_consistent": f"{int(r2.ok.sum())}/{len(r2)}",
    "R3_LC_without_any_usable_link": int(r3.LC_without_any_usable_link.sum()),
    "R3_LC_nc_no_usable_link_total": int(r3.LC_nc_no_usable_link.sum()),
    "R3_of_which_had_usable_alternative": int(r3.of_which_had_usable_alternative.sum()),
}
(OUT / "verification.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print(r1.to_string(index=False))
