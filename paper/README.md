# Ganjina-Urdu & Bayaan Technical Paper

This directory contains the LaTeX source for the joint **Ganjina-Urdu v3.0** and **Bayaan (`3B` & `4B v2`)** paper:

- `main.tex`: Full manuscript source (standard `pdflatex` + `natbib`, arXiv-ready).
- `references.bib`: BibTeX bibliography.

## Compile on Overleaf or Local TeX Live

1. Upload `main.tex` and `references.bib` into a new [Overleaf](https://www.overleaf.com) project (compiler: `pdfLaTeX`), or run locally:
   ```bash
   pdflatex main.tex
   bibtex main
   pdflatex main.tex
   pdflatex main.tex
   ```
2. Export the compiled PDF for **Zenodo** (linked to dataset DOI `10.5281/zenodo.25624359`) or use Overleaf's **Submit -> arXiv** (`cs.CL`) export bundle.
