# Changelog

## v0.2.0 (draft release notes, not yet released)
The curated label layer, the feature table, calibrated models for eight questions, the time split, and the serving table.

- **Labels** from Gene2Phenotype, GenCC, PanelApp, HPO inheritance annotations, ClinGen dosage, DisMech and Badonyi and Marsh 2024, mapped to current HGNC ids: mode of inheritance (AD, AR, X-linked, mitochondrial), mechanism (loss of function, gain of function, dominant negative, hypomorph) and penetrance annotations. Dated snapshots, with first-seen dates for the inheritance labels.
- **One gene namespace** (`moment.genes`): merged and withdrawn ids followed; symbols via approved, previous and alias names; Ensembl and NCBI ids; ambiguous symbols reported, never guessed.
- **Feature table** (`moment.feature_table`): constraint, selection, GeneBayes components, protein-interaction network, localisation, conservation of UTRs and promoters, complexes, Ribo-seq ORF counts; every column carries a family and a leakage tag; label-derived scores are kept out of the headline set.
- **Training** (`moment.train`): one calibrated LightGBM per question, nested gene-grouped cross-validation, isotonic calibration, paired comparisons of feature sets (Holm-corrected), a time split for the inheritance questions, SHAP by feature family.
- **Serving table** (`moment.export`): per gene and question the curated value where one exists, otherwise a calibrated prediction, with an explicit `curated` / `predicted` flag; out-of-fold predictions for labelled genes.
- **CLI**: `moment fetch-labels`, `moment build-labels` (many source options).
- **Documentation**: data-sources table with licences read from each source, related-tools review, feature-by-tool inventory, README quick start checked by a test.

Not in this release: input data (none are redistributed), trained model files, the variant-level arm, the VEP plugin and the Rust core.

## v0.1.0 (draft, superseded)
First draft of the label layer; folded into v0.2.0.
