# Manuscript Figures

Figure 1 uses the vector diagram `workflow.pdf`. Its example shows three neurons selecting five features each from an initial pool of 20.

Figures 2 to 9 are generated as separate PNG files. Each panel is labelled alphabetically
from left to right, one row at a time. The manuscript captions explain the line styles,
colors and markers.

| Figure | Source file |
| --- | --- |
| 2 | `colon_diagnostics_low.png` |
| 3 | `colon_class_metrics_low.png` |
| 4 | `synthetic_diagnostics_low.png` |
| 5 | `synthetic_recovery_low.png` |
| 6 | `colon_diagnostics_high.png` |
| 7 | `colon_class_metrics_high.png` |
| 8 | `synthetic_diagnostics_high.png` |
| 9 | `synthetic_recovery_high.png` |

The files are generated from local experiment bundles under `results/revision/` and baseline results under `results/revision_baselines/` using:

```bash
python scripts/generate_paper_panel_figures.py
```

The `results/` directory is ignored by git. To regenerate these figures from scratch, first run the
experiment pipeline described in the repository-level `README.md`, then run the panel-generation script above.

Diagnostic and feature-recovery panels show mean trajectories conditional on depth availability. Shaded bands indicate one sample standard deviation across available folds. Diagnostic panels use balanced accuracy and show unweighted mean training loss (hinge for CPL, squared hinge for SVM and logistic for LR). The colon class-metric panels use up to the requested depth for all 100 splits. Dashed lines indicate the random forest and dotted lines indicate unlayered LR at the matching target width.
