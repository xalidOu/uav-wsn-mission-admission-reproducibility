#!/usr/bin/env python3
"""Regenerate the tables, figures and quoted numbers of the article from the
saved results, recompile the PDF, and compare everything with the expected
outputs.

    python regenerate.py              # full path, a few minutes
    python regenerate.py --no-latex   # tables, figures and checks, no PDF

Nothing is simulated here: every input is a saved result under data/.

The analysis scripts under code/ are the files that produced the paper: their
executable code is unchanged, and code/PATCHES.md lists the few whose input
paths or comments were edited (SHA-256 in MANIFEST.sha256 and
code/ORIGINS.csv).
They locate their inputs relative to their own position, in the authors'
working-directory layout. This driver rebuilds that layout under
build/workspace/ from the package folders (table LAYOUT below), runs the
scripts in the order of the authors' pipeline, compiles the manuscript there,
and writes build/REPORT.md.

Requirements: Python >= 3.10 with numpy, pandas, scipy, matplotlib and pymoo
(environment/requirements-analysis.txt); pdflatex and bibtex on the PATH for
the PDF; PyMuPDF or pypdf (optional) for the text comparison of the PDF.
Exit code 0 only if every step and every comparison succeeds.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
BUILD = PKG / "build"
WS = BUILD / "workspace"
REV = "2026_11_15_revision_Q1"
WSL_RES = f"{REV}/chantier_A_colab/resultats_wsl"
OMN = f"{REV}/chantier_B_omnetpp"
SENS = ["fanet_sens_dbm", "K_uav", "jamming_density", "spoofing_intensity"]

# (path in the package, path in the authors' layout under build/workspace)
LAYOUT = [
    # -- analysis scripts, unmodified ------------------------------------
    ("code/analysis/stage1/verif_01_campagne.py", "02_scripts/verif_01_campagne.py"),
    ("code/analysis/stage1/verif_03_sensibilite.py", "02_scripts/verif_03_sensibilite.py"),
    ("code/analysis/stage1/tables_manuscrit.py", "02_scripts/tables_manuscrit.py"),
    ("code/analysis/stage1/verif_04_concordance.py", "02_scripts/verif_04_concordance.py"),
    ("code/analysis/stage1/verif_hypervolume.py", "02_scripts/moteur/etape2/verif_hypervolume.py"),
    ("code/analysis/statistics/reanalyse_statistique.py", f"{REV}/scripts/reanalyse_statistique.py"),
    *[(f"code/analysis/stage2/{n}", f"{REV}/scripts/{n}") for n in (
        "tables_etape2_300x120.py", "complements_croisement.py",
        "complements_reaffectation.py", "suivi_168_critiques.py",
        "pourquoi_7_sur_90.py", "analyse_DE.py", "verif_coherence_etape2.py")],
    ("code/omnetpp/figure_validation.py", f"{OMN}/figure_validation.py"),
    ("code/omnetpp/compare_resultats.py", f"{OMN}/compare_resultats.py"),
    ("code/omnetpp/comparer_budgets.py", f"{OMN}/comparer_budgets.py"),
    # -- Stage-1 saved results --------------------------------------------
    ("data/stage1/results_final", "results_final"),
    *[(f"data/stage1/results_final/{n}", f"03_donnees/{n}") for n in (
        "results.csv", "stats_vs_baseline.csv", "summary_mean_std.csv",
        *[f"sensitivity_{p}.csv" for p in SENS])],
    # Table C.14 as printed in the article (R_F to two decimals)
    ("manuscript/source/table_hyperparams.tex", "03_donnees/table_hyperparams.tex"),
    # -- Stage-2 saved results, 40 x 80 budget ----------------------------
    *[(f"data/stage2_40x80/run/{n}", f"03_donnees/{n}") for n in (
        "reopt_corrected.csv", "diag_partition.csv", "diag_budget.csv")],
    ("data/stage2_40x80/diagnostics/croisement/croisement.csv", "03_donnees/croisement.csv"),
    ("data/stage2_40x80/diagnostics/croisement/ecarts_A_vs_BC.csv", "03_donnees/ecarts_A_vs_BC.csv"),
    ("data/stage2_40x80/diagnostics/reaffectation/avant_apres.csv", "03_donnees/avant_apres.csv"),
    # -- Stage-2 saved results, 300 x 120 budget --------------------------
    ("data/stage2_300x120/runs/gen300_pop120_scrit0.70", f"{WSL_RES}/gen300_pop120_scrit0.70"),
    ("data/stage2_300x120/diagnostics/etape2_300x120", f"{WSL_RES}/etape2_300x120"),
    # -- packet-level check: plans of the article (300 x 120), and the
    #    earlier check on 40 x 80 plans, kept as a reference -----------------
    ("data/omnetpp_validation/fanet_validation_300x120", f"{OMN}/fanet_validation_300x120"),
    ("data/omnetpp_validation/fanet_validation_40x80", f"{OMN}/fanet_validation"),
    # -- manuscript ---------------------------------------------------------
    ("manuscript/source/uav_wsn_mission_admission.tex", "05_manuscrit/article.tex"),
    # Figure 1 is a schematic illustration supplied by the authors, not drawn
    # from data: used as it is (Figure 2 is drawn by a script, see STEPS)
    ("manuscript/figures_supplied/fig_scenario_schematic.png", "04_figures/fig_scenario_schematic.png"),
    ("manuscript/source/references.bib", "05_manuscrit/references.bib"),
]

# Pipeline of the paper, in order: (label, script in the workspace, arguments)
STEPS = [
    ("Appendix B: hypervolume recomputed from the 442 fronts",
     "02_scripts/moteur/etape2/verif_hypervolume.py",
     ["--fronts", "{WS}/results_final", "--results",
      "{WS}/results_final/results.csv", "--out", "{WS}/03_donnees"]),
    ("Stage 1: campaign recomputation", "02_scripts/verif_01_campagne.py", []),
    ("Stage 1: sensitivity recomputation", "02_scripts/verif_03_sensibilite.py", []),
    ("Stage 1: Tables 3, 5, 6, B.12", "02_scripts/tables_manuscrit.py", []),
    ("Statistics: Tables 4, C.13", f"{REV}/scripts/reanalyse_statistique.py", []),
    ("Stage 2: Tables 7-10", f"{REV}/scripts/tables_etape2_300x120.py", []),
    ("Stage 2: crossing complements", f"{REV}/scripts/complements_croisement.py", []),
    ("Stage 2: reassignment complements", f"{REV}/scripts/complements_reaffectation.py", []),
    ("Stage 2: the 168 critical reports", f"{REV}/scripts/suivi_168_critiques.py", []),
    ("Stage 2: why 7 of 90 are on time", f"{REV}/scripts/pourquoi_7_sur_90.py", []),
    ("Stage 2: Table 11 (D/E)", f"{REV}/scripts/analyse_DE.py", []),
    ("Section 3.2.4: OMNeT++/INET vs disc model, 300 x 120 plans",
     f"{OMN}/compare_resultats.py", ["fanet_validation_300x120"]),
    ("Reference: the same check on 40 x 80 plans", f"{OMN}/compare_resultats.py", ["fanet_validation"]),
    ("Packet-level check: the two budgets side by side", f"{OMN}/comparer_budgets.py", []),
    ("Figure 2 (architecture, vector PDF)", "PKG:code/figures/make_fig_architecture_schematic.py",
     ["--out", "{WS}/04_figures"]),
    ("Figures 4-7 (and a reference view of Figure 1)", "PKG:code/figures/make_figures.py",
     ["--out", "{WS}/04_figures"]),
    ("Figure 3 (OMNeT++/INET)", f"{OMN}/figure_validation.py", ["fanet_validation_300x120"]),
    ("Table C.14 against the engine", "PKG:code/analysis/stage1/check_hyperparameters.py", []),
]
CHECKS = [
    ("Abstract, Appendix B and conclusion: key numbers", "PKG:code/analysis/check_key_numbers.py",
     ["{WS}"]),
    ("Stage 1: numbers quoted in the text (32)", "02_scripts/verif_04_concordance.py", []),
    ("Stage 2: numbers and wording quoted in the text (124)", f"{REV}/scripts/verif_coherence_etape2.py", []),
    ("Section 3.2.4: numbers quoted in the text (8)", "PKG:code/omnetpp/check_omnetpp_numbers.py",
     [f"{{WS}}/{OMN}/fanet_validation_300x120/comparaison.csv", "{WS}/05_manuscrit/article.tex"]),
]


def check_path_lengths() -> None:
    """Windows without long-path support limits paths to 259 characters; the
    authors' layout under build/workspace/ is deep, so fail early and clearly."""
    if os.name != "nt":
        return
    longest = 0
    for src, dst in LAYOUT:
        s = PKG / src
        files = [s] if s.is_file() else [p for p in s.rglob("*") if p.is_file()]
        for f in files:
            rel = dst if s.is_file() else f"{dst}/{f.relative_to(s).as_posix()}"
            longest = max(longest, len(str(WS / rel)))
    if longest > 259:
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"SYSTEM\CurrentControlSet\Control\FileSystem")
            if winreg.QueryValueEx(k, "LongPathsEnabled")[0] == 1:
                return
        except OSError:
            pass
        raise SystemExit(
            f"The deepest file of build/workspace/ would have a {longest}-character path, "
            "over the Windows limit of 259. Move the package to a shorter folder "
            f"(its path is {len(str(PKG))} characters; at most about "
            f"{len(str(PKG)) - (longest - 259)} fit), e.g. a folder directly under the "
            "drive root, or enable long paths.")


def stage_layout() -> None:
    check_path_lengths()
    if BUILD.exists():
        shutil.rmtree(BUILD)
    for src, dst in LAYOUT:
        s, d = PKG / src, WS / dst
        if not s.exists():
            raise SystemExit(f"missing in the package: {src}")
        d.parent.mkdir(parents=True, exist_ok=True)
        if s.is_dir():
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)
    for sub in ("07_build/tables", "07_build/tables_archive_40x80", "04_figures",
                f"{REV}/tableaux_etape2", f"{REV}/tableaux_statistiques"):
        (WS / sub).mkdir(parents=True, exist_ok=True)


def run(cmd: list[str], cwd: Path, log: Path) -> int:
    """Run a command without a console window; retry only on a Windows
    process-launch failure (status >= 0xC0000000, e.g. 0xC0000142 when the
    system runs short of console resources), with a growing pause, never on
    an ordinary error."""
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    flags = 0x08000000 if os.name == "nt" else 0          # CREATE_NO_WINDOW
    for attempt in range(1, 7):
        with open(log, "w", encoding="utf-8", errors="replace") as f:
            rc = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=env,
                                creationflags=flags).returncode
        if rc < 0xC0000000:
            return rc
        time.sleep(2 * attempt)
    return rc


def python_step(label, script, args, logs, report) -> bool:
    path = PKG / script[4:] if script.startswith("PKG:") else WS / script
    argv = [a.replace("{WS}", str(WS)) for a in args]
    log = logs / (re.sub(r"\W+", "_", label).strip("_")[:60] + ".log")
    t0 = time.time()
    rc = run([sys.executable, str(path), *argv], WS, log)
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    report.append((label, rc == 0, f"{time.time() - t0:.0f} s; "
                   + (tail[-1][:120] if tail else "")))
    return rc == 0


def compile_latex(logs, report) -> bool:
    ms = WS / "05_manuscrit"
    for ext in ("aux", "bbl", "blg", "out"):
        (ms / f"article.{ext}").unlink(missing_ok=True)
    for i, cmd in enumerate((["pdflatex", "-interaction=nonstopmode", "article.tex"],
                             ["bibtex", "article"],
                             ["pdflatex", "-interaction=nonstopmode", "article.tex"],
                             ["pdflatex", "-interaction=nonstopmode", "article.tex"])):
        rc = run(cmd, ms, logs / f"latex_{i}_{cmd[0]}.log")
        if rc != 0 and cmd[0] == "bibtex":
            report.append(("LaTeX: bibtex", False, f"return code {rc}"))
            return False
    text = (ms / "article.log").read_text(encoding="latin-1")
    pages = re.search(r"Output written on article\.pdf \((\d+) pages", text)
    errors = len(re.findall(r"^! ", text, re.M))
    undef = len(re.findall(r"Reference .* undefined|Citation .* undefined", text))
    overfull = text.count("Overfull \\hbox")
    ok = bool(pages) and not errors and not undef
    report.append(("LaTeX: pdflatex, bibtex, pdflatex x2", ok,
                   f"{pages.group(1) if pages else '?'} pages, {errors} errors, "
                   f"{undef} undefined references, {overfull} overfull boxes"))
    if pages:
        shutil.copy2(ms / "article.pdf", BUILD / "uav_wsn_mission_admission.pdf")
    return ok


def same_content(a: Path, b: Path) -> tuple[bool, str]:
    """Byte equality after normalising line endings; for CSV and JSON, equal
    values (relative tolerance 1e-9) also count as equal."""
    x, y = a.read_bytes().replace(b"\r\n", b"\n"), b.read_bytes().replace(b"\r\n", b"\n")
    if x == y:
        return True, "identical"
    if a.suffix in (".csv", ".json"):
        try:
            import numpy as np
            import pandas as pd
            if a.suffix == ".csv":
                da, db = pd.read_csv(a), pd.read_csv(b)
                if list(da.columns) != list(db.columns) or da.shape != db.shape:
                    return False, "different columns or shape"
                for c in da.columns:
                    if da[c].dtype.kind in "fi" and db[c].dtype.kind in "fi":
                        if not np.allclose(da[c], db[c], rtol=1e-9, atol=0, equal_nan=True):
                            return False, f"column {c} differs"
                    elif not da[c].astype(str).equals(db[c].astype(str)):
                        return False, f"column {c} differs"
                return True, "equal values (formatting differs)"
            ja, jb = json.loads(x), json.loads(y)

            def eq(u, v):
                if isinstance(u, dict) and isinstance(v, dict):
                    return u.keys() == v.keys() and all(eq(u[k], v[k]) for k in u)
                if isinstance(u, list) and isinstance(v, list):
                    return len(u) == len(v) and all(eq(p, q) for p, q in zip(u, v))
                if isinstance(u, (int, float)) and isinstance(v, (int, float)):
                    return bool(np.isclose(u, v, rtol=1e-9, atol=0, equal_nan=True))
                return u == v
            return (True, "equal values (formatting differs)") if eq(ja, jb) else (False, "values differ")
        except Exception as e:  # noqa: BLE001
            return False, f"not comparable: {e}"
    return False, "content differs"


def compare_expected(report) -> bool:
    exp = PKG / "expected_outputs"
    rows, ok_all = [], True
    for e in sorted(p for p in exp.rglob("*") if p.is_file()):
        rel = e.relative_to(exp)
        got = WS / rel
        if not got.exists():
            rows.append((str(rel.as_posix()), False, "not produced"))
            ok_all = False
            continue
        ok, why = same_content(e, got)
        ok_all &= ok
        rows.append((str(rel.as_posix()), ok, why))
    n_ok = sum(r[1] for r in rows)
    report.append((f"Generated tables and numbers vs expected_outputs/ ({n_ok}/{len(rows)})",
                   ok_all, "see the table below"))
    return ok_all, rows


def compare_figures():
    """Regenerated figures against the figures of the manuscript.
    Raster figures depend on the matplotlib and font versions, so the mean
    absolute pixel difference is reported rather than required to be zero."""
    rows = []
    try:
        import matplotlib.image as mpimg
        import numpy as np
    except ImportError:
        return [("figures", None, "matplotlib not available")]
    sub = PKG / "manuscript" / "submission_source"
    for ref in sorted(sub.glob("fig_*.png")):
        got = WS / "04_figures" / ref.name
        if not got.exists():
            rows.append((ref.name, False, "not regenerated"))
            continue
        a, b = mpimg.imread(ref)[..., :3], mpimg.imread(got)[..., :3]
        if a.shape != b.shape:
            rows.append((ref.name, False, f"size {b.shape} vs {a.shape}"))
            continue
        rows.append((ref.name, True, f"mean |pixel difference| = {float(np.abs(a - b).mean()):.4f}"))
    pdf = WS / OMN / "fanet_validation_300x120" / "fig_validation_omnetpp.pdf"
    rows.append(("fig_validation_omnetpp.pdf", pdf.exists(),
                 "regenerated; its numbers are compared through fig_validation_resume.csv"))
    # Figure 2: vector PDF drawn by script; same text as the manuscript's,
    # rendering compared at 100 dpi when PyMuPDF is available
    ref, got = sub / "fig_architecture_schematic.pdf", WS / "04_figures" / "fig_architecture_schematic.pdf"
    if not got.exists():
        rows.append((ref.name, False, "not regenerated"))
    else:
        try:
            import pymupdf as fitz
        except ImportError:
            try:
                import fitz
            except ImportError:
                fitz = None
        if fitz is None:
            rows.append((ref.name, True, "regenerated (PyMuPDF not available to compare)"))
        else:
            pa, pb = fitz.open(ref)[0], fitz.open(got)[0]
            same_text = pa.get_text() == pb.get_text()
            ia, ib = (np.frombuffer(p.get_pixmap(dpi=100).samples, np.uint8) for p in (pa, pb))
            diff = (f"mean |pixel difference| = {float(np.abs(ia.astype(float) - ib).mean() / 255):.4f}"
                    if ia.shape == ib.shape else f"size {ib.shape} vs {ia.shape}")
            rows.append((ref.name, same_text and ia.shape == ib.shape,
                         f"vector; same text: {same_text}; {diff}"))
    return rows


def compare_pdf_text():
    ref, got = (PKG / "manuscript" / "uav_wsn_mission_admission.pdf",
                BUILD / "uav_wsn_mission_admission.pdf")
    if not got.exists():
        return None, "no PDF built"
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24
    except ImportError:
        try:
            import fitz  # older PyMuPDF
        except ImportError:
            fitz = None
    if fitz is not None:
        pages = lambda p: [pg.get_text() for pg in fitz.open(p)]
    else:
        try:
            from pypdf import PdfReader
        except ImportError:
            return None, "PyMuPDF and pypdf both missing: text comparison skipped"
        pages = lambda p: [pg.extract_text() or "" for pg in PdfReader(p).pages]
    a, b = pages(ref), pages(got)
    norm = lambda t: re.sub(r"\s+", " ", t).strip()
    if len(a) != len(b):
        return False, f"{len(b)} pages vs {len(a)}"
    diff = [i + 1 for i, (x, y) in enumerate(zip(a, b)) if norm(x) != norm(y)]
    # the review-mode footer carries the compilation date
    diff = [i for i in diff if norm(re.sub(r"\w+ \d{1,2}, \d{4}", "", a[i - 1]))
            != norm(re.sub(r"\w+ \d{1,2}, \d{4}", "", b[i - 1]))]
    return (not diff), (f"{len(b)} pages, same text on every page" if not diff
                        else f"text differs on pages {diff}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-latex", action="store_true", help="skip the PDF")
    a = ap.parse_args()

    stage_layout()
    logs = BUILD / "logs"
    logs.mkdir(parents=True)
    report: list[tuple[str, bool, str]] = []
    ok = True
    for label, script, args in STEPS:
        ok &= python_step(label, script, args, logs, report)
    if not a.no_latex:
        ok &= compile_latex(logs, report)
    for label, script, args in CHECKS:
        ok &= python_step(label, script, args, logs, report)
    ok_exp, rows = compare_expected(report)
    ok &= ok_exp
    figs = compare_figures()
    if not a.no_latex:
        pdf_ok, pdf_msg = compare_pdf_text()
        report.append(("PDF text vs manuscript/uav_wsn_mission_admission.pdf",
                       pdf_ok is not False, pdf_msg))
        ok &= pdf_ok is not False

    lines = ["# Regeneration report", "",
             f"Python {sys.version.split()[0]} on {sys.platform}; "
             f"{time.strftime('%Y-%m-%d %H:%M:%S')}", "",
             "| Step | Result | Detail |", "|---|---|---|"]
    lines += [f"| {l} | {'OK' if r else 'FAILED'} | {d} |" for l, r, d in report]
    lines += ["", "## Generated files compared with expected_outputs/", "",
              "| File | Result | Detail |", "|---|---|---|"]
    lines += [f"| `{f}` | {'OK' if r else 'DIFFERENT'} | {d} |" for f, r, d in rows]
    lines += ["", "## Regenerated figures", "", "| Figure | Result | Detail |", "|---|---|---|"]
    lines += [f"| `{f}` | {'OK' if r else ('n/a' if r is None else 'FAILED')} | {d} |"
              for f, r, d in figs]
    lines += ["", f"**{'ALL STEPS AND COMPARISONS SUCCEEDED' if ok else 'AT LEAST ONE STEP OR COMPARISON FAILED'}**"]
    (BUILD / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for l, r, d in report:
        print(f"{'OK    ' if r else 'FAILED'} {l} -- {d}")
    print(f"\nreport: {BUILD / 'REPORT.md'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
