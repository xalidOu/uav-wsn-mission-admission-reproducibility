"""Capability ablations D and E replayed at fixed plan on the 8 distinct
A/B/C plans (300 x 120). No optimisation, no retraining.

D (deferred validation) and E (no local capability) both always TRANSMIT.
They differ in one rule only (mission_sim.py l.435-440): a report that
passes the detector while its drone is DISCONNECTED is admitted by D and
refused by E. Everything else -- collection, rounds, detector verdict --
should be identical at fixed plan. This is checked report by report BEFORE
any outcome is compared.

Checks:
  C0  D and E replayed on THEIR OWN plans reproduce the optimisation-run
      traces (8 columns)
  C1  on each of the 8 plans, D and E have identical collected / k_eff /
      verdict_pass / rp, and their admitted flags differ exactly on
      collected & verdict_pass & disc_at_admit reports
Outputs: etape2_300x120/croisement_DE/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E = HERE / "etape2_300x120"
OUT = E / "croisement_DE"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE / "src"))
import uav_wsn_moo_v3 as v3                       # noqa: E402
from mission_sim import simulate_mission           # noqa: E402
from report_traces import report_traces            # noqa: E402
from metrics_corrected import corrected_metrics    # noqa: E402
import policies_v2 as P                            # noqa: E402

A_MAX = 900.0
COLS = ["collected", "k_eff", "verdict_pass", "admitted", "delivered",
        "on_time", "non_delivery_cause", "rp"]
NM = {"A_dqn": "A", "B_deterministic_local": "B", "C_adaptive_reauth": "C",
      "D_store_forward": "D", "E_reject_disconnected": "E"}
sols = {(s["scenario_seed"], s["policy"]): s
        for s in json.loads((E / "solutions.json").read_text())}


def replay(scen, x, pol):
    sc = v3.QuakeScenario(seed=scen).realize()
    a, tours, hov, tau, kr, _ = v3.decode(np.array(x), sc, h_max=90.0)
    rec = simulate_mission(sc, a, tours, hov, tau, kr, policy=pol, caps=pol.caps)
    rec["assign"] = a
    tr = report_traces(sc, rec, scen, -1, pol.name, a_max=A_MAX)
    tr["disc_at_admit"] = rec["disc_at_admit"]
    return sc, rec, tr


def mismatch(a, b, cols):
    return sum(int((a[c].fillna("NA").to_numpy() != b[c].fillna("NA").to_numpy()).sum())
               for c in cols)


S = {"C0_own_plan_mismatches": {}}
# ---- C0: D and E on their own plans ---------------------------------------
for scen in (1000, 1001, 1002):
    for pname, mk in (("D_store_forward", P.D_StoreAndForward),
                      ("E_reject_disconnected", P.E_RejectWhenDisconnected)):
        _, _, tr = replay(scen, sols[(scen, pname)]["x"], mk())
        ref = pd.read_csv(E / f"traces_{scen}_{pname}.csv")
        S["C0_own_plan_mismatches"][f"{scen}_{NM[pname]}"] = mismatch(tr, ref, COLS)

# ---- the 8 distinct A/B/C plans -------------------------------------------
X = {(s, NM[p]): np.array(v["x"]) for (s, p), v in sols.items()}
ident = {s: bool(np.array_equal(X[(s, "B")], X[(s, "C")])) for s in (1000, 1001, 1002)}
PLANS = [(s, o) for s in (1000, 1001, 1002) for o in "ABC" if not (o == "C" and ident[s])]
ORIG = {"A": "A_dqn", "B": "B_deterministic_local", "C": "C_adaptive_reauth"}
rows, dec = [], []
for scen, o in PLANS:
    x = sols[(scen, ORIG[o])]["x"]
    tr = {}
    for pname, mk in (("D_store_forward", P.D_StoreAndForward),
                      ("E_reject_disconnected", P.E_RejectWhenDisconnected)):
        sc, rec, t = replay(scen, x, mk())
        tr[NM[pname]] = t
        t.to_csv(OUT / f"traces_{scen}_plan{o}_exec{NM[pname]}.csv", index=False)
        m = corrected_metrics(t.drop(columns=["disc_at_admit"]), a_max=A_MAX)
        m.update(scenario_seed=scen, plan_origine=ORIG[o], politique_executante=pname,
                 n_reauth_tactical=rec["n_reauth_tactical"],
                 e_uav_max_J=float(rec["e_per_uav"].max()),
                 mission_time_s=rec["mission_time_s"])
        rows.append(m)
    d, e = tr["D"], tr["E"]
    same = {c: int((d[c].fillna("NA").to_numpy() != e[c].fillna("NA").to_numpy()).sum())
            for c in ("collected", "k_eff", "verdict_pass", "rp")}
    expected = (d.collected & d.verdict_pass & d.disc_at_admit).to_numpy()
    adm_diff = (d.admitted != e.admitted).to_numpy()
    L = ~d.is_spoofed.to_numpy(bool)
    C = d.is_critical.to_numpy(bool)
    dec.append({
        "scenario_seed": scen, "plan": o,
        **{f"diff_{c}": v for c, v in same.items()},
        "admission_differs": int(adm_diff.sum()),
        "admission_differs_as_predicted": bool((adm_diff == expected).all()),
        "D_admits_E_refuses": int((d.admitted & ~e.admitted).sum()),
        "E_admits_D_refuses": int((~d.admitted & e.admitted).sum()),
        "of_which_legit": int((adm_diff & L).sum()),
        "of_which_legit_critical": int((adm_diff & L & C).sum()),
        "of_which_spoofed": int((adm_diff & ~L).sum()),
        "on_time_D_not_E_legit": int((d.on_time & ~e.on_time & L).sum()),
        "on_time_E_not_D_legit": int((~d.on_time & e.on_time & L).sum()),
        "on_time_D_not_E_crit": int((d.on_time & ~e.on_time & L & C).sum()),
        "on_time_E_not_D_crit": int((~d.on_time & e.on_time & L & C).sum()),
    })
cr = pd.DataFrame(rows)
cr.to_csv(OUT / "croisement_DE.csv", index=False)
dd = pd.DataFrame(dec)
dd.to_csv(OUT / "decisions_D_vs_E.csv", index=False)
S["C1_D_E_identical_except_admission"] = bool(
    (dd[["diff_collected", "diff_k_eff", "diff_verdict_pass", "diff_rp"]] == 0).all().all()
    and dd.admission_differs_as_predicted.all() and (dd.E_admits_D_refuses == 0).all())
S["n_plans"] = len(PLANS)
(OUT / "verification_DE.json").write_text(json.dumps(S, indent=2))
print(json.dumps(S, indent=2))
print(dd.to_string(index=False))
print(cr[["scenario_seed", "plan_origine", "politique_executante", "S_crit", "S_gen",
          "n_reauth_tactical"]].to_string(index=False))
