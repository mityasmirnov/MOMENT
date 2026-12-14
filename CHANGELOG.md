# Changelog

## v0.1.0 (draft release notes, not yet released)
First public release: the curated label layer.

- **Labels.** One row per gene with mode of inheritance (AD / AR / X-linked) and mechanism (loss of function, gain of function, dominant negative), built from dated snapshots of Gene2Phenotype, GenCC, PanelApp England and Australia and ClinGen haploinsufficiency. A gene is positive with two independent sources at Moderate or above, or one at Definitive; unlabelled genes are not negatives; `first_seen` dates support time-split validation.
- **One gene namespace.** `moment.genes` maps every source to current, approved HGNC ids: merged ids are followed, symbols are resolved via approved / previous / alias names, and ambiguous symbols and withdrawn loci are reported, never guessed.
- **CLI.** `moment fetch-labels` (dated raw snapshots with a manifest) and `moment build-labels` (label table; `--g2p`, `--gencc`, `--panelapp`, `--clingen-hi3`, `--hgnc`, `--hgnc-withdrawn`).
- **Feature selection by leakage tag** (`moment.features.select`): label-derived scores are kept out of the headline model.
- **Docs.** README with schema, a quick start on a synthetic example (checked by a test), and a comparison with related tools (docs/LANDSCAPE.md).

Not in this release: trained models and scores (next release, with benchmarks and SHAP).
