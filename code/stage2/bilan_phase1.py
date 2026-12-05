"""Phase-1 report: Stage 2 at the Stage-1 budget (300 x 120) vs archived (40 x 80).

Per plan (seed x policy), from the saved final populations and the traces of
the candidate selected by the archived rule (best S_crit among energy-feasible):
  best S_crit, best S_gen, convergence (median S_crit of the population),
  energy margin of the selected plan, causes of failure on critical legitimate
  reports, and the archived values for comparison.
Writes results/<tag>/bilan_phase1.csv and bilan_phase1.md.
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TAG = "gen300_pop120_scrit0.70"
R = HERE / "results" / TAG
ARCH = HERE / "archived_reopt_corrected.csv"
E_MAX = 250e3
S_MIN = 0.70
SHORT = {"A_dqn": "A", "B_deterministic_local": "B", "C_adaptive_reauth": "C",
         "D_store_forward": "D", "E_reject_disconnected": "E"}

arch = pd.read_csv(ARCH).set_index(["scenario_seed", "policy"]) if ARCH.exists() else None
rows = []
for npz in sorted(R.glob("seed_*/pop_*.npz")):
    seed = int(npz.parent.name.split("_")[1])
    pol = npz.stem.split("_", 2)[2]
    z = np.load(npz)
    F, G = z["F"], z["G"]
    ok = G[:, 0] <= 0
    s_crit = S_MIN - G[:, 1]
    j = np.where(ok)[0][np.argmin(G[ok, 1])]
    row = {"seed": seed, "policy": SHORT.get(pol, pol), "admissible": bool((G <= 0).all(axis=1).any()),
           "S_crit": s_crit[j], "S_crit_median_pop": float(np.median(s_crit[ok])),
           "S_gen_best": float(-F[ok, 1].min()), "S_gen_selected": float(-F[j, 1]),
           "E_margin_kJ": float(-G[j, 0]) / 1e3,
           "E_margin_pct": 100 * float(-G[j, 0]) / E_MAX}
    tr = npz.parent / f"traces_{seed}_{pol}.csv"
    if tr.exists():
        t = pd.read_csv(tr)
        c = t[t.is_critical & ~t.is_spoofed]
        n = len(c)
        row.update({"n_crit": n,
                    "crit_non_collecte_pct": 100 * (c.non_delivery_cause == "non_collecte").mean(),
                    "crit_late_pct": 100 * (c.delivered & ~c.on_time).sum() / n,
                    "crit_refus_pct": 100 * c.non_delivery_cause.isin(
                        ["refus_politique_reseau", "rejet_detecteur"]).mean()})
    if arch is not None and (seed, pol) in arch.index:
        a = arch.loc[(seed, pol)]
        row.update({"S_crit_archive": float(a.sol_S_crit),
                    "S_gen_archive": float(a.sol_S_gen),
                    "gain_S_crit_pts": 100 * (s_crit[j] - float(a.sol_S_crit))})
    rows.append(row)

df = pd.DataFrame(rows).sort_values(["seed", "policy"])
df.to_csv(R / "bilan_phase1.csv", index=False)

cols = ["seed", "policy", "admissible", "S_crit_archive", "S_crit", "gain_S_crit_pts",
        "S_crit_median_pop", "S_gen_archive", "S_gen_selected", "E_margin_pct",
        "crit_non_collecte_pct", "crit_late_pct"]
cols = [c for c in cols if c in df.columns]
lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
for _, r in df[cols].iterrows():
    lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v)
                                   for v in r) + " |")
summary = [
    "", f"Plans: {len(df)} ; admissibles: {int(df.admissible.sum())}",
    f"S_crit range: {df.S_crit.min():.3f} - {df.S_crit.max():.3f}",
    f"Converged (median == best): {int((abs(df.S_crit - df.S_crit_median_pop) < 1e-9).sum())}/{len(df)}",
    f"Best policy per seed: " + ", ".join(
        f"{s}: {g.loc[g.S_crit.idxmax(), 'policy']} ({g.S_crit.max():.3f})"
        for s, g in df.groupby('seed')),
]
if "gain_S_crit_pts" in df:
    summary.append(f"Mean S_crit gain vs archived: {df.gain_S_crit_pts.mean():+.1f} pts "
                   f"(min {df.gain_S_crit_pts.min():+.1f}, max {df.gain_S_crit_pts.max():+.1f})")
(R / "bilan_phase1.md").write_text("\n".join(lines + summary) + "\n", encoding="utf-8")
print("\n".join(lines + summary))
