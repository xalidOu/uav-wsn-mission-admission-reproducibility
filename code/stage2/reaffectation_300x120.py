"""Reassignment diagnostic (section 6.5) on the 15 plans at 300 x 120.

Runs the ARCHIVED scripts unmodified; only their folders are redirected:
  exp_reaffectation.py   nearest-admissible repair, before/after replay
  exp_v1_budget.py       budget-aware repair (rho = 4, 2, 1, 0); it ASSERTS
                         that its own replay of each plan matches the
                         "before" traces of exp_reaffectation
  diag_effets_indirects  stages B and C only (stage A hard-codes the 34
                         archived cases): TDMA reconstruction of every
                         indirect loss, and instrumented replay checked
                         against the saved traces
Checks added here:
  K1  the "before" replay of exp_reaffectation reproduces, report by report,
      the traces of the optimisation run (8 columns, 15 plans)
  K2  stage C replays reproduce the before/after traces (0 mismatch)
Prerequisite: diagnostics_300x120.py has built etape2_300x120/.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E = HERE / "etape2_300x120"
sys.path.insert(0, str(SRC := HERE / "src"))
sys.path.insert(0, str(HERE))
COLS = ["collected", "k_eff", "verdict_pass", "admitted", "delivered",
        "on_time", "non_delivery_cause", "rp"]
OUTR, OUTV, OUTI = E / "reaffectation", E / "v1_budget", E / "effets_indirects"
for d in (OUTR, OUTV, OUTI):
    d.mkdir(exist_ok=True)
S = {}

# ---- 1. nearest-admissible repair -----------------------------------------
import exp_reaffectation as RA                     # noqa: E402
RA.SRC, RA.OUT = str(E), str(OUTR)
log = io.StringIO()
with contextlib.redirect_stdout(log):
    RA.run()
(E / "reaffectation_console.txt").write_text(log.getvalue())

# K1: "before" replay == optimisation-run traces
k1 = 0
for f in sorted(E.glob("traces_*_*.csv")):
    if f.name.startswith(("traces_avant", "traces_apres")):
        continue
    base = f.stem[len("traces_"):]
    ref = pd.read_csv(f)
    av = pd.read_csv(OUTR / f"traces_avant_{base}.csv")
    k1 += sum(int((av[c].fillna("NA").to_numpy() != ref[c].fillna("NA").to_numpy()).sum())
              for c in COLS)
S["K1_before_vs_run_mismatches"] = k1

# ---- 2. budget-aware repair ------------------------------------------------
import exp_v1_budget as V1                         # noqa: E402
V1.SRC, V1.REAFF, V1.OUT = str(E), str(OUTR), str(OUTV)
log = io.StringIO()
with contextlib.redirect_stdout(log):
    V1.run()                                       # asserts replay == before
(E / "v1_budget_console.txt").write_text(log.getvalue())
S["V1_original_replay_assert"] = "passed"

# ---- 3. indirect effects: TDMA reconstruction + checked replay -------------
import diag_effets_indirects as DI                 # noqa: E402
DI.SRC, DI.RES, DI.OUT = str(E), str(OUTR), str(OUTI)
rows = []
for f in sorted(OUTR.glob("traces_avant_*.csv")):
    base = f.stem[len("traces_avant_"):]
    scen, pol = base.split("_", 1)
    av, ap = pd.read_csv(f), pd.read_csv(OUTR / f"traces_apres_{base}.csv")
    z = np.load(OUTR / f"assign_{base}.npz")
    st = lambda t: np.where(t.non_delivery_cause == "livre",
                            np.where(t.on_time, "livre_a_temps", "livre_en_retard"),
                            t.non_delivery_cause)
    rows.append(pd.DataFrame({"scenario_seed": int(scen), "policy": pol,
                              "sensor": av.sensor, "reaffecte": z["avant"] != z["apres"],
                              "legitime": ~av.is_spoofed, "critique": av.is_critical,
                              "avant": st(av), "apres": st(ap)}))
tb = pd.concat(rows, ignore_index=True)
tb.to_csv(OUTR / "transitions_brutes.csv", index=False)
cas = tb[tb.legitime & ~tb.reaffecte & (tb.avant == "livre_a_temps")
         & (tb.apres != "livre_a_temps")].reset_index(drop=True)
cas.to_csv(OUTI / "cas_pertes_indirectes.csv", index=False)
if len(cas):
    fiches, deroules = DI.etage_b(cas)
    fiches.to_csv(OUTI / "fiches.csv", index=False)
    verifs, decisions = DI.etage_c(cas)
    verifs.to_csv(OUTI / "verification_rejeu.csv", index=False)
    S["K2_replay_mismatches"] = int(verifs.ecarts_total.sum())
    S["K2_replays"] = int(len(verifs))
    nc = fiches[fiches.issue_apres == "non_collecte"]
    S["indirect_nc_cases"] = int(len(nc))
    S["indirect_nc_served_before_by_reconstruction"] = int(nc.servi_avant.sum())
    S["indirect_nc_not_served_after_by_reconstruction"] = int((~nc.servi_apres).sum())
    S["indirect_nc_with_reassigned_ahead"] = int((nc.n_entrants_devant > 0).sum())
    S["indirect_nc_mean_entrants_ahead"] = float(nc.n_entrants_devant.mean())
    S["indirect_nc_mean_airtime_ahead_s"] = float(nc.tx_entrants_devant_s.mean())
else:
    S["K2_replay_mismatches"] = 0
    S["indirect_nc_cases"] = 0

# ---- 4. figures ------------------------------------------------------------
import bilan_reaffectation as B                    # noqa: E402
with contextlib.redirect_stdout(io.StringIO()):
    R = B.main(str(OUTR), str(OUTV), str(E / "bilan_reaffectation.json"))
S["figures"] = R
(E / "verification_reaffectation.json").write_text(json.dumps(S, indent=2))
print(json.dumps(S, indent=2))
