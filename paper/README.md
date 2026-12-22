# Paper Workspace

This directory contains the PeerJ Computer Science manuscript source.

Main files:

- `main.tex` - top-level manuscript file.
- `sections/*.tex` - manuscript sections.
- `references.bib` - bibliography.
- `tables/*.tex` - tables generated from the experiment results.
- `figures/` - final figure assets used by the manuscript.
- `wlpeerj.cls` - PeerJ LaTeX class file included for local compilation.

The dated ZIP in `peerj-submission/` archives an earlier submission. To build the current
manuscript, run the following command from the `paper/` directory.

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Generated PDF and LaTeX auxiliary files are ignored by git.
