# Software used, and how to install it

| Component | Version used | Used for | Where |
|---|---|---|---|
| Python | 3.10.12 (Stage 1), 3.10.22 (Stage 2) | simulation, optimisation, DQN, diagnostics | Linux / WSL 2 |
| pymoo, numpy, scipy, pandas, matplotlib | see `requirements-simulation.txt` | same | same |
| Python | 3.13.9 | regeneration of the article (Path A) | Windows 10 |
| numpy, pandas, scipy, matplotlib, pymoo | see `requirements-analysis.txt` | same | same |
| OMNeT++ | 6.4.0 | packet-level check (Section 3.2.4) | WSL 2, Ubuntu 26.04 |
| INET | 4.7.0 (requires OMNeT++ 6.4.0 exactly) | same | same |
| opp_env | installed with `uv` | builds OMNeT++ and INET | same |
| TeX Live | 2017 (W32TeX), pdfTeX 1.40.18, BibTeX 0.99d | compiling the manuscript | Windows 10 |
| LaTeX packages | elsarticle, amsmath, amssymb, booktabs, array, enumitem, longtable, graphicx, fontenc, textcomp, siunitx (v2 or v3), hyperref | same | standard TeX Live |

## Python environment for the simulations (Linux or WSL)

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r environment/requirements-simulation.txt
```

The authors used `uv venv --python 3.10 .venv` then
`uv pip install --python .venv/bin/python -r requirements.txt`, which gives the
same versions.

## OMNeT++ 6.4.0 and INET 4.7.0 with opp_env

```bash
pip install opp_env                     # or: uv tool install opp_env
mkdir -p ~/default_workspace && cd ~/default_workspace
opp_env init
opp_env install --no-isolated --build-modes=release inet-4.7.0   # also builds omnetpp-6.4.0
```

Building both takes a long time (of the order of an hour on four cores).
`code/omnetpp/run_plan.sh` expects the workspace in `$HOME/default_workspace`,
or in `$OPP_WORKSPACE`, and `opp_env` and `nix` on the `PATH` (with the
authors' installation: `export PATH=$HOME/.venv/bin:$HOME/.nix-profile/bin:$PATH`).
Each `opp_env run` first enters the nix environment of INET, which takes
about a minute before the simulation starts.

## Hardware of the runs

Stage 2 and the packet-level check ran in WSL 2 (4 logical cores, 12 GB of
memory). Stage 1 ran on a Linux machine with 2 worker processes.
