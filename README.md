# Reproducibility package

**Mission planning and local report admission for post-earthquake UAV–WSN
systems under intermittent connectivity** — K. Oubaha, J. Laassiri,
A. Jakimi, R. Saadane.

This package lets anyone check the numbers of the article, regenerate its
tables and figures, and rerun its simulations.

> **Licences**: code under MIT (`LICENSE`); data and documentation under
> CC BY 4.0 (`LICENSE-DATA`); manuscript © the authors (`LICENSES.md`).
>
> **Archive**: <https://doi.org/10.5281/zenodo.24868714> (concept DOI: it
> resolves to the latest version; this is version v1.0.1);
> source repository: <https://github.com/xalidOu/uav-wsn-mission-admission-reproducibility>.
>
> **Version v1.0.1** (9 December 2026) changes only the wording of the
> manuscript: the scope of the 70 % result is stated in the abstract, the
> conclusion and the highlights, and the archive is cited by its concept
> DOI. Code, data, results and checks are those of v1.0.

## What is inside

```
README.md               this guide
TRACEABILITY.md         figure / table / result -> inputs, script, command
LICENSE                 MIT licence of the code
LICENSE-DATA            CC BY 4.0 licence of the data and documentation
LICENSES.md             licence of each part, third-party software
MANIFEST.sha256         SHA-256 of every file
.gitattributes          no line-ending conversion in git (hashes stay valid)
regenerate.py           Path A: regenerate the article from saved results
manuscript/
  uav_wsn_mission_admission.pdf   the article
  highlights.txt
  submission_source/    self-contained LaTeX source (tables inlined, figures alongside)
  source/               uav_wsn_mission_admission.tex and references.bib, as compiled by Path A
  figures_supplied/     Figure 1: schematic illustration, not drawn from data
code/
  stage1/               Stage-1 engine: simulator, NSGA-III variants, DQN (uav_wsn_moo_v2.py)
  stage2/               Stage-2 engine (src/), drivers of the runs and diagnostics
  analysis/             scripts that turn saved results into tables and checks
  figures/              scripts that draw the figures
  omnetpp/              packet-level check: export, OMNeT++/INET configuration, comparison
  historical_engines/   the two engines byte for byte as they produced the saved runs
  ORIGINS.csv           source and SHA-256 of every file of code/ in the authors' project
  PATCHES.md            adapted and edited files (SHA-256 before and after), files written for this package
data/                   saved inputs and outputs of every experiment (see data/README.md)
  stage1/               50-seed campaign and sensitivity sweeps
  stage2_40x80/         Stage 2 at 40 generations x population 80, and its diagnostics
  stage2_300x120/       Stage 2 at 300 generations x population 120, and its diagnostics
  dqn_policies/         the three trained policies of Stage 2
  omnetpp_validation/   trajectories, analytic reference and OMNeT++/INET results
environment/            versions and requirement files
expected_outputs/       the tables and summaries as produced for the article (Path A compares to them)
```

## Integrity

```bash
sha256sum -c MANIFEST.sha256                       # Linux, macOS (shasum -a 256 -c)
```
```bash
python -c "import hashlib,pathlib;b=[l.split('  ',1) for l in open('MANIFEST.sha256',encoding='utf-8').read().splitlines()];bad=[f for h,f in b if hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()!=h];print(len(b)-len(bad),'OK,',len(bad),'different:',bad[:5])"
```

## Path A — regenerate the article from the saved results

No simulation is run. Every table and figure is rebuilt from `data/`, the
manuscript is recompiled, every number quoted in the text is checked, and
the outputs are compared with `expected_outputs/` and
`manuscript/uav_wsn_mission_admission.pdf`.

Prerequisites: Python 3.10 or later with the packages of
`environment/requirements-analysis.txt`; `pdflatex` and `bibtex` (any TeX
Live from 2017, with the `elsarticle` class).

```bash
pip install -r environment/requirements-analysis.txt
python regenerate.py
```

On Windows without long-path support, extract the package into a short
folder (its full path at most about 70 characters, e.g. `C:\repro\`):
`build/workspace/` rebuilds the authors' folder layout, whose deepest file is
183 characters below the package folder. `regenerate.py` checks this first.

Duration: about 3 minutes on a 4-core laptop. Result:
`build/uav_wsn_mission_admission.pdf` and `build/REPORT.md`; the exit code is 0 only if every step and every
comparison succeeds. What it does, in order (the authors' pipeline):

1. recompute the hypervolume of every Stage-1 run from the 442 saved fronts,
   in the campaign's saved box (and, for comparison, in a box rebuilt from
   the fronts alone): Appendix B, Table B.12;
2. recompute the Stage-1 means, tests and sensitivity summaries, and write
   Tables 3, 5, 6 and B.12;
3. run the statistical re-analysis (Tables 4 and C.13);
4. write the Stage-2 tables (7 to 11) and summaries from the saved diagnostics;
5. recompute the packet-level comparison and draw Figures 2 to 7 (Figure 1
   is a schematic illustration, used as supplied);
6. check Table C.14 (written by hand) against the engine;
7. compile the manuscript (pdflatex, bibtex, pdflatex ×2);
8. check the numbers quoted in the text against the recomputed values:
   every number of the abstract, the figures of Appendix B and the shares
   given in the conclusion (24 values, `check_key_numbers.py`); Stage 1
   (32 values); Stage 2 (124 numbers and wording rules); Section 3.2.4
   (8 numbers);
9. compare the generated tables and summaries with `expected_outputs/`, the
   figures with those of the manuscript, and the text of the PDF page by page
   with `manuscript/uav_wsn_mission_admission.pdf`.

`python regenerate.py --no-latex` stops before the PDF. To compile the
self-contained LaTeX source only: `cd manuscript/submission_source`, then
`pdflatex uav_wsn_mission_admission`, `bibtex uav_wsn_mission_admission`,
`pdflatex uav_wsn_mission_admission`, `pdflatex uav_wsn_mission_admission`.

Inside `build/workspace/`, which rebuilds the authors' folder layout, the
manuscript keeps its working name `05_manuscrit/article.tex`: the analysis
scripts copied from the authors' project read it under that name.

## Path B — rerun the experiments from their inputs

The experiments ran on Linux (Stage 1) and in WSL 2 under Ubuntu (Stage 2,
packet-level check). Set up the Python environment once, from the package
root:

```bash
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r environment/requirements-simulation.txt
```

The durations are those of the original runs unless marked otherwise.

### B1. Stage 1: 50-seed campaign and sensitivity sweeps

```bash
cd code/stage1
python uav_wsn_moo_v2.py --mode final --runs 50 --gen 300 --pop 120 --jobs 2 --outdir results_final
```

10 variants × 50 matched seeds (scenario seed 1000 + s, run seed s). Each run
trains its DQN policy (600 episodes) and optimises 300 generations of 120
individuals: 162 s per run on average (104 to 205 s), 22.5 CPU hours, 11.3 h
with 2 workers. Writes `results.csv`, the fronts `F_*.npy`, the per-generation
hypervolume `hv_*.npy` and `hv_norm_box.npy`, the same files as
`data/stage1/results_final/`.

```bash
python uav_wsn_moo_v2.py --mode sensitivity --param fanet_sens_dbm     --runs 5 --gen 200 --pop 120 --outdir results_final
python uav_wsn_moo_v2.py --mode sensitivity --param K_uav              --runs 5 --gen 200 --pop 120 --outdir results_final
python uav_wsn_moo_v2.py --mode sensitivity --param jamming_density    --runs 5 --gen 200 --pop 120 --outdir results_final
python uav_wsn_moo_v2.py --mode sensitivity --param spoofing_intensity --runs 5 --gen 200 --pop 120 --outdir results_final
```

Full method and the variant without the local policy layer, 5 seeds per level
(scenario seed 3000 + s): 50 or 60 runs per sweep; the four sweeps were run
in parallel. Writes `sensitivity_<param>.csv` and the figure.

Short trial (tested, see below): `python uav_wsn_moo_v2.py --mode final --runs 1 --gen 2 --pop 16 --jobs 1 --outdir trial`.

### B2. Stage 2: DQN policies and optimisation at both budgets

```bash
cd code/stage2
python prepare_workspace.py                                    # trained policies + 40x80 reference
python run_stage2.py --seeds 1000-1002 --jobs 3                # 300 x 120 -> results/gen300_pop120_scrit0.70/
python run_stage2.py --seeds 1000-1002 --gen 40 --pop 80 --jobs 3   # 40 x 80 -> results/gen40_pop80_scrit0.70/
python bilan_phase1.py                                         # 300 x 120 vs 40 x 80, convergence
```

For each scenario seed, the five policies (A learned, B, C, D, E) each get
their own NSGA-II optimisation (three objectives, constraints energy ≤ 250 kJ
and S_crit ≥ 0.70), then the selected plan is replayed and its report-level
traces are written. By default the three trained policies of
`data/dqn_policies/` are reused, as in the article. `--no-reuse-policies`
retrains them (`src/train_dqn.py`, 500 episodes, run seed = scenario − 1000).

Durations of the original runs: 300 × 120, about 14 h per scenario seed, the
three seeds in parallel on 4 cores; 40 × 80, 1 h 26 min for the 15 plans
in one process (`data/stage2_40x80/logs/reopt_corrected_v2.log`). The 40 × 80
run was launched as `python src/reopt_corrected.py` (defaults: seeds
1000–1002, 40 × 80), which `run_stage2.py` wraps without modification.

Short trial (tested): `python run_stage2.py --smoke --no-reuse-policies`
(seed 1000, 5 generations × 20, DQN retrained for 20 episodes).

### B3. Stage-2 diagnostics (replays at fixed plan)

On the plans of the article:

```bash
cd code/stage2
python prepare_workspace.py --archived      # copies data/stage2_300x120/runs into results/
python diagnostics_300x120.py               # crossing A/B/C, non-collection, radio coverage
python reaffectation_300x120.py             # repair of assignments, budget-aware variant, indirect losses
python croisement_DE_300x120.py             # D and E at fixed plan
```

They write `etape2_300x120/`, the same content as
`data/stage2_300x120/diagnostics/etape2_300x120/`. Each script first checks
that its replays reproduce the saved traces report by report, and stops
otherwise. On plans of a new run, skip `--archived`. Duration: about
1.5 minutes for the three scripts.

To check that the saved policies are those of the documented training:
`python check_policy_retrain.py` retrains the three policies (500 episodes,
a few seconds each) and compares every weight with `data/dqn_policies/`.

### B4. Recompute the tables from new results

Path A reads `data/`. To use new results, replace the corresponding folders
of `data/` (same names) and run `python regenerate.py`; the comparison with
`expected_outputs/` then shows what changed.

### B5. Packet-level check (OMNeT++ 6.4.0 / INET 4.7.0)

Install OMNeT++ and INET with opp_env (`environment/SOFTWARE.md`). Then:

The article's check uses five plans of the final campaign (300 × 120):

```bash
cd code/omnetpp
python exporter_plans.py --res ../../data/stage2_300x120/diagnostics/etape2_300x120 --out fanet_validation_300x120
for p in s1000_A s1001_A s1002_A s1000_B s1001_C; do bash run_plan.sh $p "" fanet_validation_300x120; done
python compare_resultats.py fanet_validation_300x120     # -> comparaison.csv
python figure_validation.py fanet_validation_300x120     # -> fig_validation_omnetpp.pdf (Figure 3)
```

`exporter_plans.py` replays the five plans (scenarios 1000, 1001 and 1002
with the learned policy, scenario 1000 with rule B and scenario 1001 with
rule C) with the Stage-2 engine. It then rebuilds the UAV trajectories and
writes the BonnMotion traces, the analytic reference and `plans.ini`. It also
copies the unchanged protocol (`omnetpp.ini`, `FanetValidation.ned`) into the
output folder.

Each plan simulates about 2 200 s of mission in about 2 minutes, after about
2 minutes of start-up of the opp_env environment. The authors ran the five
plans in parallel inside one opp_env session with `wsl_run_five_300x120.sh`.
The same commands without `--res`, `--out` or a folder argument rerun the
earlier check on the 40 × 80 plans (`data/omnetpp_validation/fanet_validation_40x80/`).

Short trial (tested): `bash run_plan.sh s1000_A 60s fanet_validation_300x120`.

## What was tested, and how

The package was tested each time from a copy extracted into a new, empty
folder outside the authors' project: Path A on 9 December 2026 (this
version), Path B on 19 November 2026 (the simulation code and data have not
changed since).

**Path A, executed in full** (Windows 10, Python 3.13.9, TeX Live 2017):
`python regenerate.py` succeeded in about 2.5 minutes. Results:
- `MANIFEST.sha256` verified (1580 files);
- the manuscript compiled to 46 pages, with 0 errors, 0 undefined
  references and 0 overfull boxes;
- the number checks passed: abstract, Appendix B and conclusion, 24/24;
  Stage 1, 32/32 values; Stage 2, 124/124 checks; Section 3.2.4, 8/8 checks;
- the hypervolume of every one of the 442 runs with a front is reproduced in
  the saved box to within 1.4e-14; the 58 runs without a front score 0, as
  reported;
- 43/43 generated tables and summaries are identical to `expected_outputs/`,
  including the packet-level comparisons of both budgets;
- the PDF text is identical to `manuscript/uav_wsn_mission_admission.pdf` on
  all 46 pages;
- Figure 1 (supplied illustration) is identical to that of the manuscript;
  the regenerated Figure 2 has the same text as that of the manuscript; the
  regenerated Figures 4–7 show the same content, with a mean pixel difference
  of 0.025 coming from line rendering;
- Table C.14 agrees with the engine on the 40/40 values the code holds as
  constants, and the counts quoted in Appendix C.3 (40 checked, 20 not) match.

An audit hook, loaded by `regenerate.py` and by every Python process it
starts, recorded every file opened, listed or scanned: none lay in the
authors' project. The LaTeX log was checked too.

**Path B, short trials of every environment** (WSL 2, Ubuntu 26.04):

| Command | Result | Time |
|---|---|---|
| new `.venv` from `requirements-simulation.txt` | Python 3.10.22, pymoo 0.6.2, numpy 2.2.6, scipy 1.15.3, pandas 2.3.3, matplotlib 3.10.9 | 12 s |
| `uav_wsn_moo_v2.py --mode final --runs 1 --gen 2 --pop 16 --jobs 1` | 10 variants run, `results.csv` written | 25 s |
| `run_stage2.py --smoke --no-reuse-policies` | DQN retrained, 5 policies optimised and replayed, traces written | 120 s |
| `check_policy_retrain.py` (500 episodes, scenarios 1000–1002) | the three retrained policies are **identical** to `data/dqn_policies/` | a few seconds |
| `prepare_workspace.py --archived`, then the three diagnostic scripts on the article's 15 plans | all replay checks pass; 223 output files identical (or equal in value) to `data/stage2_300x120/diagnostics/`; the other 6 differ only by run times (3 console logs, 3 manifests) | 69 s |
| `exporter_plans.py --res … --out fanet_validation_300x120` | the 5 trajectories and 5 analytic references of the 300 × 120 plans are identical to `data/omnetpp_validation/fanet_validation_300x120/` (exported on Windows, re-exported here on Linux) | 19 s |
| `run_plan.sh s1000_A 60s fanet_validation_300x120` (opp_env 0.36.2, OMNeT++ 6.4.0, INET 4.7.0) | return code 0; the 4 delay vectors of the first 60 s are identical to the saved full run of the article | 158 s, of which about 2 min of nix start-up |

The five full 300 × 120 simulations of the article were run by the authors
with `wsl_run_five_300x120.sh` (one opp_env session, the five plans in
parallel, all return codes 0, 145 s in total including start-up).

**Not executed** (long campaigns, documented above with their original
durations):
- the 50-seed Stage-1 campaign (about 11 h) and the four sensitivity sweeps;
- Stage 2 at 300 × 120 (about 14 h per scenario, the three in parallel)
  and at 40 × 80 (1 h 26 min);
- the five full OMNeT++/INET plans (about 105 s each after start-up).

## Known limits

- **Table C.14** is written by hand, not generated by a script (as stated
  in Appendix C.3 and in the Data availability section of the article).
  `check_hyperparameters.py` checks the 40 values that the code holds as
  constants (40/40 agree); the other 20 rows (optimiser and agent settings
  of both stages, severe-damage radius, presence-budget ranges, Stage-2
  threshold, hold-out draws) are not checked automatically. The rows that
  differ between the stages (presence budget 0–60 s / 0–90 s; DQN with 6 or
  7 inputs, 4 or 3 actions used, 600 or 500 training episodes; Stage-2
  NSGA-II with default operators) were read from the code; TRACEABILITY.md
  names the constants. The FANET range is 3145.6 m in every configuration;
  the text, Table C.14 and Figures 1 and 2 give 3.15 km.
- **Table D.15** (comparison with the works reviewed, Appendix D) is written
  by hand from the cited works; it is not derived from the data.
- **Figure 1** is a schematic illustration composed by the authors in Canva
  and retouched with generative AI, as its caption and the AI declaration of
  the article state (`manuscript/figures_supplied/`); it is not drawn from data and not
  to scale, and no script produces it. `make_figures.py` also draws, for reference only, the
  engine's map of the realised scenario of seed 1000
  (`fig_scenario_map_engine.png`, whose annotation rounds the range to
  3.1 km); the article does not use it.
- **Figure 2** is a schematic drawn by `make_fig_architecture_schematic.py`
  as a vector PDF, after a layout the authors composed in Canva and retouched
  with generative AI (stated in its caption). Its text depends on the font shipped with matplotlib
  only, so the rendering is the same up to matplotlib version differences.
- **Figures 4–7** are raster images: regenerated ones match those of the
  manuscript up to rendering differences between matplotlib and font
  versions (mean absolute pixel difference reported in `build/REPORT.md`).
- **Hypervolume depends on its normalisation box.** The campaign saved the
  box in which it scored every run (`hv_norm_box.npy`, built over the final
  fronts and the per-generation archives); in that box the 442 released
  fronts reproduce every reported run value to within 1.4e-14 (Appendix B,
  Table B.12). The per-generation archives were not saved, so the box cannot
  be rebuilt from the fronts alone: a box built over the final fronts only is
  narrower and raises every mean by 0.43 to 0.82 %, with the same ordering.
- **Bit-for-bit reruns**: the runs are seeded, but floating-point results can
  depend on the platform and on library versions; use the versions of
  `environment/`.
- The column and file names of some outputs are in French (the authors'
  working language); `data/README.md` translates them.
