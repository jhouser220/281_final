# NeurIPS 2024 report source

This directory contains the LaTeX source for the standalone cell-phenotyping research manuscript.
It uses the unmodified `neurips_2024.sty` file in `preprint` mode so that the
authors are visible without implying acceptance by the conference.

From this directory:

```powershell
python make_report_figures.py
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The manuscript reads all numerical claims from the committed result artifacts in
`../../results/`.  The generated Pareto figure is report-only and does not run
or modify any model.

