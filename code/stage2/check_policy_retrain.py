#!/usr/bin/env python3
"""Retrain the Stage-2 DQN policies and compare them with the saved ones.

    python check_policy_retrain.py              # scenarios 1000, 1001, 1002
    python check_policy_retrain.py 1000         # one scenario

Uses the call of src/reopt_corrected.py when no saved policy is present:
train_policy(QuakeScenario(seed=s).realize(), run_seed=s - 1000, episodes=500).
Reports, for each scenario, whether every weight and bias of the retrained
network equals the saved one (data/dqn_policies/policy_seed<s>.pkl), and the
largest absolute difference otherwise. Run with the pinned environment
(environment/requirements-simulation.txt): floating-point results may depend
on the platform and library versions.
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
sys.path.insert(0, str(HERE / "src"))
import uav_wsn_moo_v3 as v3  # noqa: E402
from train_dqn import train_policy  # noqa: E402

seeds = [int(s) for s in sys.argv[1:]] or [1000, 1001, 1002]
bad = 0
for s in seeds:
    with open(PKG / "data" / "dqn_policies" / f"policy_seed{s}.pkl", "rb") as f:
        saved = pickle.load(f)
    t0 = time.time()
    new = train_policy(v3.QuakeScenario(seed=s).realize(), run_seed=s - 1000,
                       episodes=int(saved.get("episodes", 500)))
    pa, pb = saved["dqn"]._params(), new._params()      # W1, b1, W2, b2, W3, b3
    same = all(np.array_equal(a, b) for a, b in zip(pa, pb))
    gap = max(float(np.max(np.abs(a - b))) for a, b in zip(pa, pb))
    bad += not same
    print(f"scenario {s}: {saved.get('episodes')} episodes, {time.time() - t0:.0f} s -> "
          f"{'IDENTICAL to the saved policy' if same else f'DIFFERENT (max |dw| = {gap:.3g})'}",
          flush=True)
sys.exit(1 if bad else 0)
