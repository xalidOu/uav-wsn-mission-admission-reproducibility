Self-contained LaTeX source of the article

Manuscript: uav_wsn_mission_admission.tex (elsarticle class, options
review,3p,times)

Compile from this folder with any TeX Live 2017 or later:

    pdflatex uav_wsn_mission_admission
    bibtex   uav_wsn_mission_admission
    pdflatex uav_wsn_mission_admission
    pdflatex uav_wsn_mission_admission

Packages used, all in a standard TeX Live: elsarticle (class and
elsarticle-num.bst), amsmath, amssymb, booktabs, array, enumitem,
longtable, graphicx, fontenc, textcomp, siunitx (v2 or v3), hyperref.

Files:
  uav_wsn_mission_admission.tex
                     manuscript; the 15 tables are all in this file (the 11
                     generated from the data and Table C.14, written by
                     hand, are inlined; Tables 1, 2 and D.15 are written
                     in the file itself)
  references.bib     bibliography database
  uav_wsn_mission_admission.bbl
                     compiled bibliography (used if bibtex is not run)
  fig_*.png, fig_*.pdf   the 7 figures
  highlights.txt     highlights

Expected result: uav_wsn_mission_admission.pdf, 46 pages, no undefined
reference or citation. BibTeX prints one expected warning, "empty pages in
lowe2017maddpg": the NeurIPS 2017 proceedings give no page range for that
conference paper.
