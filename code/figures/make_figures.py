#!/usr/bin/env python3
"""Redraw Figures 4-7 of the article from the package, and a reference view
related to Figure 1.

    python code/figures/make_figures.py --out <folder>

Figures 4-7 (fig_sensitivity_*.png): the Stage-1 engine's plot_sensitivity()
  on the saved sweep results data/stage1/results_final/sensitivity_<param>.csv;
  no optimisation is rerun.
Figure 1 of the article is a schematic illustration supplied by the authors
  (manuscript/figures_supplied/); it is not drawn from data and no script
  produces it. For reference, this script also draws
  fig_scenario_map_engine.png: the engine's plot_scenario_map() on the
  realised scenario of campaign seed 0, QuakeScenario(seed=1000), i.e. the
  data view the article used before the schematic (its annotation rounds the
  3145.6 m range to one decimal).
Figure 2 is drawn by code/figures/make_fig_architecture_schematic.py, and
Figure 3 by code/omnetpp/figure_validation.py.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / "code" / "stage1"))
import uav_wsn_moo_v2 as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
out = Path(ap.parse_args().out).resolve()
out.mkdir(parents=True, exist_ok=True)

for param in ("fanet_sens_dbm", "K_uav", "jamming_density", "spoofing_intensity"):
    df = pd.read_csv(PKG / "data" / "stage1" / "results_final" / f"sensitivity_{param}.csv")
    M.plot_sensitivity(df, outdir=str(out))

# reference view (not used by the article)
M.plot_scenario_map(M.QuakeScenario(seed=1000).realize(), outdir=str(out),
                    fname="fig_scenario_map_engine.png")
print(f"figures written to {out}")
