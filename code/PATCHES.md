# Adapted and edited files

Every file under `code/` is the file used for the paper, or a file written for this package; `ORIGINS.csv` gives its source in the authors' project and its SHA-256. The files below differ from their source only as stated.

Two notions are kept apart below. Byte-for-byte identity means the same bytes, hence the same SHA-256. Equivalence of the executable code means the same program: comments or docstrings may differ, but the abstract syntax tree (docstrings excepted) is identical, and so is the compiled bytecode wherever it is stated.

## Engines: historical copies and corrected comments

The two engines are kept byte for byte, as they produced the saved results, in `code/historical_engines/`. Their SHA-256 are the historical ones and are not rewritten anywhere: the Stage-1 value is that of the campaign engine, and the Stage-2 value is the one recorded for `uav_wsn_moo_v3.py` by the saved run manifests (`data/**/manifest.json`, key `sha256_code`: six manifests give all 64 hexadecimal digits, four give the first 16). Those manifests are unchanged. The other Stage-2 source files in `code/stage2/src/` are byte-identical to their recorded values. The manifests hash every `.py` file present in the source folder at run time, so the four 40 × 80 manifests also record three exploratory scripts that are not part of this package: `pilot2.py`, `pilot_policies.py` and `reopt_feasibility.py`. No file of the package imports or names them.

The engines in use (`code/stage1/`, `code/stage2/src/`) carry corrected comments. Comments that attributed requests to reviewers of a journal were inaccurate, since the article had not been submitted. They are replaced by neutral descriptions, and the docstring line naming a target journal is removed (the following line moves up, and an empty line closes the docstring, so the line count is unchanged). The same four changes are made in both files:

| Where (both files) | Before | After |
|---|---|---|
| module docstring | `Target venue: Ad Hoc Networks (Elsevier).` | removed |
| comment above `EXTERNAL_BASELINES` | `External baselines demanded by Ad Hoc Networks reviewers: an ablation` | `External baseline comparisons: an ablation` |
| same comment, last line | `algorithm, and it is the comparison a reviewer will ask for.` | `algorithm.` |
| comment in `SENSITIVITY_SWEEPS` | `the two network axes — the ones an Ad Hoc Networks reviewer asks about` / `first, because that is where the coverage/connectivity tension lives` | `sensitivity analyses on the two network axes, where the` / `coverage/connectivity tension lives` |

| Engine in use | Historical copy | SHA-256 historical (before) | SHA-256 in use (after) |
|---|---|---|---|
| `code/stage1/uav_wsn_moo_v2.py` | `code/historical_engines/stage1/uav_wsn_moo_v2.py` | `86f75a3b7a18c998d900f5e2e617dc22a5a43936d997f097a3bf51cfde7bb229` | `2beb6262a52fe18b6060f1e9816ae931dba89d060d3eaba52f97c1233b45435d` |
| `code/stage2/src/uav_wsn_moo_v3.py` | `code/historical_engines/stage2/uav_wsn_moo_v3.py` | `0c357051985262c2b7e241f165628db0f4aaa80f3e1c882ef7908dacc9243cad` | `d49fb856f406eefca645995d4d4c4264419030f9c70f64f0380a8d15b56b89cb` |

The two pairs are therefore not byte-identical, but their executable code is equivalent. This was checked in three ways, each comparing the historical copy with the engine in use:

- abstract syntax tree, docstrings removed: identical;
- bytecode compiled with Python 3.13 at `optimize=2`, which drops docstrings: byte-identical once marshalled, line-number tables included (71 code objects for Stage 1, 78 for Stage 2);
- token stream without comments, the module docstring excepted: identical.

The two versions were also run, each in a fresh Python process, on the same seeded inputs, with every output compared exactly:
- Stage 1: the realised scenario, a DQN pre-trained for 30 episodes, the five objectives and the constraints on 48 fixed random decision vectors, the hold-out re-scoring of four of them, the two non-evolutionary baselines, and three-generation runs of three variants;
- Stage 2: 12 fixed random plans under the five policies (the archived DQN policy and policies B to E), through `simulate_mission`, `report_traces` and `corrected_metrics`, and a 30-episode `train_policy`.

All outputs were identical.

A Stage-2 run made with the engine in use writes the new SHA-256 into its own `manifest.json`; the saved manifests keep the historical value, which `code/historical_engines/stage2/uav_wsn_moo_v3.py` matches.

## `code/omnetpp/exporter_plans.py`: input paths adapted

Only where the script looks for its inputs; the authors' original paths are kept as a fallback.

```diff
- ENGINE = next(p for p in (ROOT / "02_scripts/moteur/etape2", ROOT / "revision/code")
+ ENGINE = next(p for p in (ROOT / "code/stage2/src", ROOT / "02_scripts/moteur/etape2", ROOT / "revision/code")
```

```diff
- RES = next(p for p in (ROOT / "03_donnees/disqueE/revision/results_reopt_corrected",
+ RES = next(p for p in (ROOT / "data/stage2_40x80/run", ROOT / "03_donnees/disqueE/revision/results_reopt_corrected",
```

## Comments and docstrings edited

In the files below, comments and docstrings that referred to the submission process or to internal working documents, or that gave outdated versions, were edited. Nothing executable changed: the abstract syntax tree of each Python file, docstrings excepted, is identical to that of its source (checked with Python's `ast` module), and the OMNeT++ configuration files are identical to their source once comments are removed.

| File | SHA-256 of the source file | SHA-256 in this package |
|---|---|---|
| `code/analysis/stage1/tables_manuscrit.py` | `e5391dd823660db6ef9643fc73e316815198690e4b8feb53122eb12eaebbfb24` | `767e485e803d819788d2ac5132abc31b25b9445bfb034c296243f4292244b978` |
| `code/analysis/stage1/verif_04_concordance.py` | `8a347256e52e72e9cc46fb118ac9acb3ff05c21ffca2acdbfaeec6a2e912e358` | `4fcae960d78aea1da6a1c9f155f7a12c5acdf33dc0959aea4d45f7d33ddd20ec` |
| `code/analysis/stage2/verif_coherence_etape2.py` | `f023fd80e486fc5328f654c3418d5014155ad3ef7d0c7f690f206aa2e0a02f0b` | `1ea0314e58b550cb574a16d71e0fb345649bba6ddebc5e47dc7d2ef9d7b2073e` |
| `code/analysis/statistics/reanalyse_statistique.py` | `083c2b9c124394b2239906a3bb693fc02f08ac6a54fe01a38ba35c58e2fd3422` | `3d895de8bdcc8f52a71bc9fdc2abf0f85d76d1063200b01b625f7cd65cd6545c` |
| `code/figures/make_fig_architecture_revise.py` | `d106bed1045df3153b2f11f9ab74d9b40cb9c5e1933dfdc3dd03443a6be2bf96` | `1bbb3477e4cc1b7f1c024b239534a7af14e0ea7d3867b8b8cc4ecda76c35864e` |
| `code/omnetpp/exporter_plans.py` | `46d7800edf368f2a5570e1867117e6626bcf5ce58d8aa2e4b8de0ab108775c01` | `1a673c0fd8b693ddca64c264f55360d5fc04d912902bf78616f234dfd72992d5` |
| `code/omnetpp/fanet_validation/FanetValidation.ned` | `a16275fafe1ef5f7fb5b806c68620c78061a46a63b0a30cf45ba56379bfbc712` | `e40f12abd59b83c52240a65f60c7adc8574eba7b69077786131b28a0f59566c5` |
| `code/omnetpp/fanet_validation/omnetpp.ini` | `771291cb9067d9b7293038c60dcaf5d83ccb54592c67e08ecdecdba809df9c6e` | `23ef925fd18c3cbb665ee074846590f0d961ff24009ca29bab85ef03cfeb0541` |

For `exporter_plans.py` the source SHA-256 above is that of the adapted file.

## Manuscript files renamed

The public manuscript files are named after the article: `manuscript/uav_wsn_mission_admission.pdf`, `manuscript/source/uav_wsn_mission_admission.tex`, and in `manuscript/submission_source/` `uav_wsn_mission_admission.tex` and `.bbl` (formerly `article.*`). Their content is unchanged by the renaming. Two scripts written for this package follow the new names; only these path strings and one report label changed:

- `regenerate.py`: it copies `manuscript/source/uav_wsn_mission_admission.tex` to `build/workspace/05_manuscrit/article.tex`. The analysis scripts copied from the authors' project read the manuscript under that working name and are not modified. The PDF built by Path A is `build/uav_wsn_mission_admission.pdf`, and it is compared with `manuscript/uav_wsn_mission_admission.pdf`.
- `code/analysis/stage1/check_hyperparameters.py`: it reads the counts quoted in Appendix C.3 from `manuscript/source/uav_wsn_mission_admission.tex`.

## New files

`regenerate.py`, `code/figures/make_figures.py`, `code/analysis/stage1/check_hyperparameters.py`, `code/omnetpp/check_omnetpp_numbers.py`, `code/analysis/check_key_numbers.py`, `code/omnetpp/run_plan.sh` (the authors' `wsl_run_plan.sh` with its folder found relative to the script instead of `/home/opp_env`), and `code/stage2/prepare_workspace.py` were written for this package. `code/historical_engines/README.md` describes the historical copies.
