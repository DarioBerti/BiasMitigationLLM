# Technical report

LaTeX source of the technical report (limit: 6 pages, excluding references and appendices).
It uses the official course template, i.e. the ACL style files `acl.sty` and `acl_natbib.bst`,
which are kept unmodified.

| File | Content |
|---|---|
| `main.tex` | document class, packages, title and authors; includes the sections in order |
| `sections/*.tex` | one file per section; the comment at the top gives owner, space and expected content |
| `sections/appendix_*.tex` | appendices (not counted in the page limit) |
| `references.bib` | bibliography; entries marked `PREPRINT` are not peer-reviewed |

## Compiling

- **Overleaf**: upload the content of this folder (keeping `sections/`) and compile `main.tex`
  with pdfLaTeX. Figures are read from `../results/figures/`: on Overleaf, copy the needed
  figures next to `main.tex` or change `\graphicspath` in `main.tex`.
- **Locally**: `latexmk -pdf main.tex`, or `tectonic main.tex`.

Build artefacts and `main.pdf` are not committed.
