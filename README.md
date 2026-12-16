# MOMENT: MOde, MEchanism and peNeTrance

MOMENT predicts, for every human gene, **how its disease is inherited** (autosomal dominant, autosomal recessive, X-linked) and **how its pathogenic variants act** (loss of function, gain of function, dominant negative). The output is calibrated probabilities with per-gene explanations (SHAP). It builds on DOMINO (Quinodoz et al. 2017). It is built for tools that need a mode of inheritance or a mechanism for genes without curated knowledge: variant classification (ACMG PM2 / PM3 / PVS1 thresholds), phenotype-driven gene ranking, and functional-evidence calibration.

![MOMENT schema](docs/moment_schema.png)

## What goes in
- **Gene features, one row per gene, joined on Ensembl / HGNC ids, never on symbols.** Every column carries a leakage tag (see below).
  - Constraint: gnomAD v4 LOEUF, and the gnomAD v4 flagship scores LOEUF-MIS, Discovery Potential (DisPo) and OMELET (XGB stage).
  - Gene embeddings reduced to 32 label-free principal components: functional omics (Brechtmann et al., via FuncRVP), ESM2, enformer, gene2vec; DNA language-model embeddings later.
  - Gene structure and expression breadth.
- **Labels:** dated snapshots of curated gene-disease sources, Gene2Phenotype, GenCC submissions, PanelApp England and PanelApp Australia (green genes), plus ClinGen haploinsufficiency for the mechanism head.

## What comes out
For each gene and question, the curated value with its source where one exists, and a calibrated prediction everywhere.
- **Mode of inheritance:** p(AD) and p(AR), trained as separate classifiers, so dual-mode genes can be high on both; p(X-linked). Location (chrX, mtDNA, mitochondrial proteome) is a feature, not the label: not every chrX gene acts X-linked, and most nuclear mitochondrial genes are AD or AR. A back-compatible score p(AD) / (p(AD) + p(AR)) keeps DOMINO-style cut-offs usable.
- **Mechanism:** p(LoF), p(GoF), p(DN), p(hypomorph), multi-label.
- **Penetrance:** complete / incomplete where curated; predicted only once enough curated genes exist.
- **Phenotype:** affected organ systems (HPO top-level branches).
- SHAP values per gene and per feature family; a model card with label snapshot dates, feature versions and validation metrics.

## Labels: the rule
- A gene is positive for a mode if **at least two independent sources** support it at Moderate or above, or one source at Definitive.
  - GenCC submitters count separately; Gene2Phenotype's own GenCC copy is not counted twice.
  - Semidominant counts as dominant and recessive.
- `first_seen` = the earliest dated qualifying evidence: a GenCC submission date, or a PanelApp first-green / first-seen date. Gene2Phenotype's "date of last review" is not a first-seen date.
- **Genes in no source are unlabelled, not negatives.**
- Mechanism: Gene2Phenotype molecular mechanism (confidence Moderate or above) and ClinGen haploinsufficiency score 3 (loss of function); "undetermined" stays unlabelled.

Current snapshot (Gene2Phenotype all panels and GenCC submissions; PanelApp to be added):

| label | genes |
|---|---|
| dominant (AD) | 1,448 |
| recessive (AR) | 2,351 |
| X-linked | 201 |
| loss of function | 2,086 |
| gain of function | 161 |
| dominant negative | 102 |

## Leakage tags (why some strong features are not used)
| tag | examples | use |
|---|---|---|
| label-free | gnomAD constraint, LOEUF-MIS, DisPo, OMELET-XGB, embeddings | headline model |
| label-derived | Collins 2022 pHaplo / pTriplo, PEPPER / OMELET-LLM, DOMINO, MechPredict | ablation arms only (trained partly on the same curated gene sets) |
| label-source | Gene2Phenotype, GenCC, PanelApp, HPO inheritance annotations, ClinGen, DisMech, Badonyi & Marsh | labels, never features |

## Related tools
A comparison with other MOI, mechanism, dosage and penetrance tools and resources (labels, features, models, licences) is in [docs/LANDSCAPE.md](docs/LANDSCAPE.md); which of their features MOMENT uses is in [docs/FEATURE_INVENTORY.md](docs/FEATURE_INVENTORY.md).

## Training and evaluation design
- **Models:** LightGBM (monotone constraint on constraint metrics) and CatBoost, with nested tuning and isotonic calibration on inner out-of-fold predictions. Baselines: logistic regression with splines, the original 8-feature DOMINO LDA and the published DOMINO score, on the same splits.
- **Splits** (all reported; a and b are the headline):
  - a. gene-grouped cross-validation by paralogue family (no family on both sides);
  - b. time split: train on labels seen up to year T, test on genes first labelled after T (T = 2019, 2021, 2023);
  - c. a prospective set of recently published genes not yet in the databases, used only as a test;
  - d. random cross-validation, only for comparison with earlier reports.
- **Metrics:** AUC and PR-AUC per class, precision at the call threshold, calibration (Brier, ECE, reliability), all by gene-length and expression stratum; paired gene bootstrap against DOMINO; feature-family ablations with SHAP.

## Installation
```bash
git clone https://github.com/mityasmirnov/MOMENT && cd MOMENT
pip install -e .            # labels and features (Python >= 3.10; PyPI name: moment-genes)
pip install -e .[model]     # + LightGBM, CatBoost, scikit-learn, SHAP
```

## Usage
Quick start on the bundled synthetic example (three made-up genes, no download needed):
```bash
moment build-labels examples/toy toy_labels.parquet
# 2 genes; {'label_ad': 1, 'label_ar': 1, 'label_xl': 0, 'label_mt': 0, 'label_mech_lof': 1, 'label_mech_gof': 1, 'label_mech_dn': 0, 'label_mech_hypo': 0}
```
```python
import pandas as pd
print(pd.read_parquet("toy_labels.parquet")[["hgnc_id", "label_ad", "label_ar", "first_seen_ad", "label_mech_lof", "label_mech_gof"]])
#    hgnc_id  label_ad  label_ar first_seen_ad  label_mech_lof  label_mech_gof
# 0        1     False      True           NaT            True           False
# 1        2      True     False    2021-05-01           False            True
```
Gene 1 is recessive because one Definitive source is enough; gene 2 is dominant because two independent sources agree. Gene 3 has only "limited" evidence and gets no label.

The quick start is checked by a test (`pip install -e .[test] && pytest`), which runs these blocks and compares the output.

Real data (dated public snapshots; every source mapped to current HGNC ids):
```bash
moment fetch-labels labels/2026-12-14/        # raw snapshots + MANIFEST.json (url, date, checksum)
moment build-labels labels/2026-12-14/ labels.parquet \
    --hgnc hgnc_complete_set.txt --hgnc-withdrawn withdrawn.txt \
    [--panelapp panelapp_gene_panel.tsv] [--clingen-hi3 hgnc_ids.txt]
```
`moment.features.select(columns_tsv, tags=("label-free",))` picks the headline feature set from a gene table whose column dictionary carries leakage tags.

## Status
- Labels: done (above).
- Feature table, models and the score release: in progress. Scores will be published as a gene lookup table with a model card. Trained weights follow after review.

## Why the name
MOMENT = **MO**de, **ME**chanism and pe**N**e**T**rance: the three things a clinician wants to know about a gene before reading a variant. The project started life as TOPH; it was renamed once it grew beyond inheritance. It is also the moment between finding a variant and knowing what to expect from it, which is exactly where MOMENT tries to help.

## Citation
MOMENT is not published yet; until then please cite this repository (see [CITATION.cff](CITATION.cff)) and the sources you use (see [docs/LANDSCAPE.md](docs/LANDSCAPE.md) and the table above).

## Licence and citation of inputs
- Code: MIT. Input data keep their own licences: gnomAD (CC0); GenCC (CC0); PanelApp (Open Government Licence / its terms); Gene2Phenotype (EMBL-EBI terms); ClinGen (CC0); the embedding sources (see their repositories).
- GTEx: tissue-specificity features use data from the GTEx Portal (terms: https://gtexportal.org/home/license). The data used for the analyses described in this manuscript were obtained from the GTEx Portal on 12/13/2026. If GTEx-derived values are redistributed, they must be the current release or be marked as not reflecting it. Protein tissue-specificity scores come from the supplement of Jiang et al. 2020 (Cell, doi 10.1016/j.cell.2020.08.036, © Elsevier, all rights reserved); they are used for model training only and are not redistributed with this repository or its releases.
- Please cite DOMINO (Quinodoz et al., Am J Hum Genet 2017) and the gnomAD v4 flagship paper (medRxiv 2026.03.23.26349081) when using the constraint features.

## Contact
Questions and issues: please open a GitHub issue.

Author: Dmitrii Smirnov.
