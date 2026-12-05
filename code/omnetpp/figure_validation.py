"""Validation figure: analytic FANET reachability vs OMNeT++/INET delivery.

Top: per plan, timeline of the share of UAVs reachable (model) and the share
whose 1-s probe reached the base (simulator). Bottom: agreement and PDR
conditional on the model's verdict, per plan.
Writes fanet_validation/fig_validation_omnetpp.png and .pdf.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import re


def parse_csv_r(path: Path) -> pd.DataFrame:
    """Same parser as compare_resultats.py (kept local: importing that
    script would rerun the whole comparison)."""
    df = pd.read_csv(path)
    df = df[(df["type"] == "vector") & df["name"].str.startswith("endToEndDelay")]
    rows = []
    for _, r in df.iterrows():
        m = re.search(r"base\.app\[(\d+)\]", r["module"])
        if m:
            t = np.array(str(r["vectime"]).split(), float)
            d = np.array(str(r["vecvalue"]).split(), float)
            rows.append(pd.DataFrame({"uav": int(m.group(1)),
                                      "t_send": t - d, "delay_s": d}))
    return pd.concat(rows, ignore_index=True)

import sys  # noqa: E402
# optional argument: the folder to draw (default fanet_validation, the
# 40 x 80 plans; fanet_validation_300x120 for the plans of the final campaign)
HERE = Path(__file__).resolve().parent / (sys.argv[1] if len(sys.argv) > 1 else "fanet_validation")
plans = sorted(p.stem for p in (HERE / "reference_analytique").glob("*.csv")
               if (HERE / "results" / f"{p.stem}_vectors.csv").exists())
if not plans:
    raise SystemExit("aucun resultat OMNeT++ : lancer lancer_omnetpp.ps1")

# Drawn 7.2 in wide; the article prints it height-limited at about 73 %, so
# 9 pt here is about 6.6 pt on paper.
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9.5,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9})
n = len(plans)
fig = plt.figure(figsize=(7.2, 1.45 * n + 2.35), constrained_layout=True)
gs = fig.add_gridspec(n + 1, 5, height_ratios=[1] * n + [1.45])
axes = [fig.add_subplot(gs[i, :]) for i in range(n)]
summary = []
for ax, plan in zip(axes, plans):
    ref = pd.read_csv(HERE / "reference_analytique" / f"{plan}.csv")
    got = parse_csv_r(HERE / "results" / f"{plan}_vectors.csv")
    got["t"] = np.round(got["t_send"]).astype(int)
    d = set(zip(got.uav, got.t))
    ref = ref[ref.t >= 1].copy()
    ref["t"] = ref.t.astype(int)
    ref["delivered"] = [(u, t) in d for u, t in zip(ref.uav, ref.t)]
    ts = ref.groupby("t")[["reachable", "delivered"]].mean()
    roll = ts.rolling(30, min_periods=1, center=True).mean()
    ax.fill_between(roll.index, roll.reachable, step="mid", alpha=0.25,
                    color="#4C72B0", label="model: reachable")
    ax.plot(roll.index, roll.delivered, color="#C44E52", lw=1.2,
            label="INET: probe delivered")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(plan, rotation=0, ha="right", va="center")
    ax.grid(alpha=0.3)
    r = ref.reachable.astype(bool)
    summary.append({"plan": plan,
                    "agreement": (r == ref.delivered).mean(),
                    "PDR | reachable": ref.delivered[r].mean(),
                    "PDR | unreachable": ref.delivered[~r].mean()})
axes[0].legend(loc="upper right", ncol=2)
axes[n - 1].set_xlabel("mission time (s), 30-s moving average over the 4 UAVs")

s = pd.DataFrame(summary).set_index("plan")
x = np.arange(len(s))
# Bottom left: agreement and PDR when the model predicts a path, in percent.
bl = fig.add_subplot(gs[n, :3])
w = 0.38
for i, (col, lab, c) in enumerate([("agreement", "agreement", "#55A868"),
                                   ("PDR | reachable", "PDR, path predicted", "#4C72B0")]):
    bars = bl.bar(x + (i - 0.5) * w, 100 * s[col], w, label=lab, color=c)
    bl.bar_label(bars, fmt="%.1f", fontsize=8.5, label_type="center", rotation=90,
                 color="white", fontweight="bold")
bl.set_xticks(x, s.index)
bl.set_ylim(0, 100)
bl.set_ylabel("%")
bl.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
bl.set_title("Agreement and PDR, path predicted")
# Bottom right: PDR when the model predicts no path, on its own scale: the
# values (0.1 to 0.6 %) would be invisible on the scale of the left panel.
br = fig.add_subplot(gs[n, 3:])
bars = br.bar(x, 100 * s["PDR | unreachable"], 0.6, color="#C44E52")
br.bar_label(bars, fmt="%.2f", fontsize=8.5, padding=1)
br.set_xticks(x, s.index, rotation=35, ha="right")
br.set_ylim(0, 1.0)
br.set_ylabel("%")
br.set_title("PDR, no path predicted")
for a in (bl, br):
    a.grid(axis="y", alpha=0.3)
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig_validation_omnetpp.{ext}", dpi=200)
s.round(4).to_csv(HERE / "fig_validation_resume.csv")
print(s.round(4).to_string())
