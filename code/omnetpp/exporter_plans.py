"""Export 5 Stage-2 plans to OMNeT++/INET (packet-level check).

For each plan this script
  1. decodes the archived chromosome (solutions.json) with the archived
     engine, replays the mission with the plan's own policy, and rebuilds
     each UAV's piecewise-linear trajectory (arrive, dwell, depart);
  2. checks the rebuild against the engine's own landing times; a plan whose
     rebuild drifts more than 1 s is flagged in export_report.json;
  3. writes a BonnMotion trace (INET BonnMotionMobility, 3-D) per plan;
  4. writes the ANALYTIC reference used by the article: for every second,
     whether each UAV has a multi-hop path to the base within R_fanet, and
     its hop count. compare_resultats.py compares this to OMNeT++.

Reads only project paths; writes to chantier_B_omnetpp/fanet_validation/.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENGINE = next(p for p in (ROOT / "code/stage2/src", ROOT / "02_scripts/moteur/etape2", ROOT / "revision/code")
              if p.is_dir())
RES = next(p for p in (ROOT / "data/stage2_40x80/run", ROOT / "03_donnees/disqueE/revision/results_reopt_corrected",
                       ROOT / "revision/results_reopt_corrected") if p.is_dir())
OUT = HERE / "fanet_validation"
# Optional: export the same five (scenario, policy) plans from another run,
# e.g. the 300 x 120 plans:  --res <folder with solutions.json and
# policy_seed<s>.pkl> --out <new folder>. The OMNeT++ protocol (omnetpp.ini,
# FanetValidation.ned) is copied unchanged from fanet_validation/.
import argparse                                   # noqa: E402
_ap = argparse.ArgumentParser()
_ap.add_argument("--res", default=None)
_ap.add_argument("--out", default=None)
_a = _ap.parse_args()
if _a.res:
    RES = Path(_a.res).resolve()
if _a.out:
    import shutil                                 # noqa: E402
    OUT = Path(_a.out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    for _n in ("omnetpp.ini", "FanetValidation.ned"):
        shutil.copy2(HERE / "fanet_validation" / _n, OUT / _n)
(OUT / "traces").mkdir(parents=True, exist_ok=True)
(OUT / "reference_analytique").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ENGINE))

import uav_wsn_moo_v3 as v3                      # noqa: E402
import policies_v2 as P                          # noqa: E402
from mission_sim import simulate_mission         # noqa: E402

# five distinct plans: every scenario, both plan origins (learned / rule)
PLANS = [(1000, "A_dqn"), (1001, "A_dqn"), (1002, "A_dqn"),
         (1000, "B_deterministic_local"), (1001, "C_adaptive_reauth")]
ALT = None                                        # set from the scenario


def make_policy(name: str, seed: int):
    if name == "A_dqn":
        with open(RES / f"policy_seed{seed}.pkl", "rb") as f:
            return P.A_DQN(pickle.load(f)["dqn"])
    return {"B_deterministic_local": lambda: P.B_DeterministicLocal(0.3),
            "C_adaptive_reauth": lambda: P.C_AdaptiveReauth(0.3, 0.3)}[name]()


def rebuild_waypoints(sc, tours, hover, rec):
    """(t, x, y) waypoints per UAV, following mission_sim's event rules:
    fly at v_uav, depart at max(end of service, arrival + hover[m])."""
    op = sc.rp_operational_mask()
    wps, drift = [], []
    for k in range(sc.K_uav):
        tour = [m for m in tours[k] if op[m]]
        t, pos = 0.0, sc.base_xy.astype(float)
        wp = [(0.0, *pos)]
        for m in tour:
            t += float(np.linalg.norm(sc.rp_xy[m] - pos)) / sc.v_uav
            wp.append((t, *sc.rp_xy[m]))
            t += float(hover[m])                  # departure deadline
            wp.append((t, *sc.rp_xy[m]))
            pos = sc.rp_xy[m].astype(float)
        if tour:
            t += float(np.linalg.norm(sc.base_xy - pos)) / sc.v_uav
            wp.append((t, *sc.base_xy))
        wps.append(wp)
        drift.append(abs(t - float(rec["t_per_uav"][k])) if tour else 0.0)
    return wps, drift


def position_at(wp, t):
    ts = np.array([w[0] for w in wp])
    xy = np.array([[w[1], w[2]] for w in wp])
    if t >= ts[-1]:
        return xy[-1]
    j = int(np.searchsorted(ts, t, side="right"))
    t0, t1 = ts[j - 1], ts[j]
    f = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
    return xy[j - 1] + f * (xy[j] - xy[j - 1])


def analytic_reach(sc, wps, t_end):
    rows = []
    K = sc.K_uav
    for t in np.arange(0.0, np.ceil(t_end) + 1.0, 1.0):
        nodes = np.vstack([sc.base_xy] + [position_at(w, t) for w in wps])
        d = np.linalg.norm(nodes[:, None] - nodes[None], axis=2)
        adj = (d <= sc.R_fanet) & ~np.eye(K + 1, dtype=bool)
        hops = np.full(K + 1, np.inf)
        hops[0], frontier, h = 0, {0}, 0
        while frontier:
            h += 1
            nxt = {j for i in frontier for j in np.where(adj[i])[0]
                   if not np.isfinite(hops[j])}
            for j in nxt:
                hops[j] = h
            frontier = nxt
        for k in range(K):
            rows.append({"t": t, "uav": k, "x": nodes[k + 1, 0],
                         "y": nodes[k + 1, 1],
                         "reachable": bool(np.isfinite(hops[k + 1])),
                         "hops": hops[k + 1] if np.isfinite(hops[k + 1]) else -1})
    return pd.DataFrame(rows)


sols = {(s["scenario_seed"], s["policy"]): s
        for s in json.loads((RES / "solutions.json").read_text())}
report, ini_sections = [], []
for seed, pol_name in PLANS:
    sc = v3.QuakeScenario(seed=seed).realize()
    ALT = float(sc.h_uav)
    x = np.asarray(sols[(seed, pol_name)]["x"], float)
    assign, tours, hover, tau, kr, _ = v3.decode(x, sc, h_max=90.0)
    pol = make_policy(pol_name, seed)
    rec = simulate_mission(sc, assign, tours, hover, tau, kr,
                           policy=pol, caps=pol.caps)
    wps, drift = rebuild_waypoints(sc, tours, hover, rec)
    t_end = max(w[-1][0] for w in wps)
    plan_id = f"s{seed}_{pol_name.split('_')[0]}"

    # BonnMotion: one line per node, "t x y z" repeated (is3D = true)
    with (OUT / "traces" / f"{plan_id}.movements").open("w") as f:
        for w in wps:
            f.write(" ".join(f"{t:.3f} {xx:.2f} {yy:.2f} {ALT:.1f}"
                             for t, xx, yy in w) + "\n")
    ref = analytic_reach(sc, wps, t_end)
    ref.to_csv(OUT / "reference_analytique" / f"{plan_id}.csv", index=False)

    report.append({"plan": plan_id, "scenario_seed": seed, "policy": pol_name,
                   "R_fanet_m": float(sc.R_fanet), "v_uav": float(sc.v_uav),
                   "altitude_m": ALT, "K": int(sc.K_uav),
                   "mission_time_s": float(rec["mission_time_s"]),
                   "t_end_rebuild_s": float(t_end),
                   "max_landing_drift_s": float(max(drift)),
                   "rebuild_exact_1s": bool(max(drift) <= 1.0),
                   "analytic_conn_frac": float(ref.reachable.mean())})
    ini_sections.append(
        f"[Config {plan_id}]\nextends = Base\n"
        f"sim-time-limit = {int(np.ceil(t_end)) + 30}s\n"
        f"**.uav[*].mobility.traceFile = \"traces/{plan_id}.movements\"\n")
    print(report[-1], flush=True)

(OUT / "plans.ini").write_text(
    "# generated by exporter_plans.py, included by omnetpp.ini\n\n"
    + "\n".join(ini_sections), encoding="utf-8")
(OUT / "export_report.json").write_text(json.dumps(report, indent=2),
                                        encoding="utf-8")
print("OK ->", OUT)
