# Licences

| Part of the archive | Licence | File |
|---|---|---|
| Code: `code/`, `regenerate.py` | MIT | `LICENSE` |
| Data: `data/` (simulation outputs, trained policies), `expected_outputs/` | CC BY 4.0 | `LICENSE-DATA` |
| Documentation: `README.md`, `TRACEABILITY.md`, `LICENSES.md`, `data/README.md`, `environment/SOFTWARE.md`, `code/PATCHES.md` | CC BY 4.0 | `LICENSE-DATA` |
| Manuscript: `manuscript/` (text, figures, highlights) | © the authors, all rights reserved | — |

The manuscript is included so that `regenerate.py` can recompile the article
and check every number it quotes. It is shared as a preprint, as Elsevier's
sharing policy allows; the licence of the published article will be set by
the publishing agreement. Figures 1 and 2 were composed in Canva and retouched
with generative AI, as their captions and the article's AI declaration state;
they are part of the manuscript and are not covered by the open licences
above.

The data are synthetic: they contain no personal or third-party data.

## Third-party software (not redistributed here)

| Software | Licence |
|---|---|
| pymoo | Apache-2.0 |
| numpy, scipy, pandas | BSD-3-Clause |
| matplotlib | matplotlib licence (PSF-based) |
| OMNeT++ 6.4.0 | Academic Public License |
| INET 4.7.0 | LGPL-3.0 |

Users install them themselves (`environment/`).

## Trained policies

`data/dqn_policies/*.pkl` (and the identical copies in `data/stage2_40x80/run/`)
are Python pickles, which the experiments reload. Loading a pickle can execute
code: load only the files of this archive, after checking them against
`MANIFEST.sha256`.
