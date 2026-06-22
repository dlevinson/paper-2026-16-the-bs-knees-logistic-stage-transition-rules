# The 'b's' Knees: Logistic Stage-Transition Rules

## Contribution

This note unifies several apparently different rules for identifying the “knees” of logistic diffusion curves. Expressing symmetric transition dates as `t0 ± c/b` shows that derivative, tangent, and percentile conventions differ only in their implied central percentile windows, while a synthetic comparison clarifies how analytic rules relate to segmented regression.

Data, code, and source package for:

Levinson, David. 2026. "The 'b's' Knees: Logistic Stage-Transition Rules as Percentile Conventions on a Standardised Time Scale." Findings, June 1. https://doi.org/10.32866/001c.162369

## Package Status

This is a public reproducibility package. The article is open access under CC BY-SA 4.0. The package contains the official published PDF, manuscript source, bibliography, supplementary Python script, and figure/source outputs used for the synthetic logistic-knee example.

## Contents

- `paper/the-bs-knees-findings-2026.pdf`: official Findings PDF downloaded from the article landing page.
- `code/logistic_knees_si.py`: supplementary Python script that reproduces the synthetic logistic example, analytic transition dates, segmented-regression breakpoints, and figure.
- `source/main.tex`: LaTeX manuscript source from the local submission package.
- `source/logistic_knees.bib`: bibliography source.
- `figures/synthetic-knees.tex`: TikZ/PGF figure source.
- `figures/logistic_knee_summary.csv`: synthetic example summary table.
- `figures/*.png`: generated figure outputs from the submitted source package.
- `metadata/`: package manifest, checksums, and source-provenance notes.

## Data And Code Boundary

The paper uses a synthetic logistic example and closed-form analytic derivations. There are no human-subjects data, restricted data, or proprietary source datasets. The reproducibility target is the supplementary Python script plus the manuscript/figure source.

## Source Provenance

The package was assembled from:

- Official Findings article PDF: https://findingspress.org/article/162369.pdf
- DOI landing page: https://doi.org/10.32866/001c.162369
- Local source folder: `/Users/dlev2617/Documents/Papers/~04-In Press/Findings-Logistic_Knees`
- Local submitted source archive: `Logistic_Knees.zip`

## License

See `LICENSE.md` and `LICENSE_STATUS.md`.
