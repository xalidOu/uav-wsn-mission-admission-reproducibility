#!/usr/bin/env python3
"""Prepare code/stage2/ to rerun the Stage-2 experiments or their diagnostics.

The Stage-2 scripts were run from a single working directory laid out as
    src/                         engine and archived experiment scripts
    archived_policies/           the three trained DQN policies
    results/<tag>/seed_<s>/      one folder per scenario seed, written by run_stage2.py
    archived_reopt_corrected.csv the 40 x 80 run, used by bilan_phase1.py
    etape2_300x120/              written by the diagnostic scripts
This script recreates the parts that come from data/:

    python prepare_workspace.py              # policies + 40x80 reference CSV
    python prepare_workspace.py --archived   # also the saved 300x120 runs, so
                                             # the diagnostics replay the exact
                                             # plans of the article

It never overwrites an existing results folder.
"""
import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
TAG = "gen300_pop120_scrit0.70"

ap = argparse.ArgumentParser()
ap.add_argument("--archived", action="store_true",
                help="copy the saved 300 x 120 runs into results/" + TAG)
a = ap.parse_args()

pol = HERE / "archived_policies"
pol.mkdir(exist_ok=True)
for f in sorted((PKG / "data" / "dqn_policies").glob("policy_seed*.pkl")):
    shutil.copy2(f, pol / f.name)
    print(f"policy      {f.name}")
shutil.copy2(PKG / "data" / "stage2_40x80" / "run" / "reopt_corrected.csv",
             HERE / "archived_reopt_corrected.csv")
print("40 x 80     archived_reopt_corrected.csv")

if a.archived:
    dst = HERE / "results" / TAG
    if dst.exists():
        raise SystemExit(f"{dst} exists already: remove it or use another --tag in run_stage2.py")
    shutil.copytree(PKG / "data" / "stage2_300x120" / "runs" / TAG, dst)
    print(f"300 x 120   results/{TAG} ({sum(1 for p in dst.rglob('*') if p.is_file())} files)")
