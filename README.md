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
If you use MOMENT, please cite the software:

> Smirnov D. MOMENT: MOde, MEchanism and peNeTrance (version 0.2.0) [software]. 2026. https://github.com/mityasmirnov/MOMENT

```bibtex
@software{smirnov_moment_2026,
  author  = {Smirnov, Dmitrii},
  title   = {{MOMENT}: {MO}de, {ME}chanism and pe{N}e{T}rance},
  version = {0.2.0},
  year    = {2026},
  url     = {https://github.com/mityasmirnov/MOMENT},
  license = {MIT}
}
```

The same information is in [CITATION.cff](CITATION.cff) (GitHub shows it under "Cite this repository"). A DOI will be added with the first complete release. Please also cite the sources you use: the citation of each is in the data-sources table below and in [docs/LANDSCAPE.md](docs/LANDSCAPE.md).

## Rust core (experimental)
`rust/` holds a std-only Rust core and a command line, `moment-rs`: lookup of a gene in the serving table (curated or predicted value of each question, with its source flag) and three network features (physical degree, clustering coefficient, mean neighbour degree). Python is the reference: the frozen test vectors in `tests/vectors` are reproduced within 1e-9, on the toy vectors and on the full serving table (45,326 genes x 8 questions) and the STRING v12 network (19,699 proteins). Measured from file to result on one thread, Rust takes 0.74 s against 1.26 s for pandas on 362,608 lookups and 0.99 s against 1.67 s for scipy on the network features. Conservation over bigWig files, a VEP plugin and Python bindings are not done yet.

```bash
cd rust && cargo build --release        # no dependencies
MOMENT_RS=$PWD/target/release/moment-rs pytest ../tests/test_rust_parity.py
```

## Data sources
This repository ships code and documentation only; no input data are redistributed here. Licences below were read on each source's own page on 2026-12-16 (quotes and URLs: [docs/SOURCE_LICENCES.md](docs/SOURCE_LICENCES.md)); "not found" means no licence statement was on the pages we could read.

| Source | Version used | Licence as stated | Used for | Link | Citation |
|---|---|---|---|---|---|
| Gene2Phenotype | all-panel download, 2026-12-14 | none named; "freely available", EMBL-EBI Terms of Use apply | labels (MOI, mechanism) | [ebi.ac.uk/gene2phenotype](https://www.ebi.ac.uk/gene2phenotype/) | Hunt et al., J Mol Biol 2026, doi 10.1016/j.jmb.2026.169768 |
| GenCC | submissions, 2026-11-07 | CC0 1.0 | labels (MOI) | [thegencc.org](https://thegencc.org/) | DiStefano et al., Genet Med 2022, doi 10.1016/j.gim.2022.04.017 |
| PanelApp England | snapshot 2026-12-14 | PanelApp Terms of Use (Dec 2019): no commercial use "including any commercial research"; "download extracts" only | labels (MOI) | [panelapp.genomicsengland.co.uk](https://panelapp.genomicsengland.co.uk/) | Martin et al., Nat Genet 2019, doi 10.1038/s41588-019-0528-2 |
| PanelApp Australia | snapshot 2026-11-26 | not found | labels (MOI) | [panelapp-aus.org](https://panelapp-aus.org/) | Stark et al., Am J Hum Genet 2021 |
| HPO annotations | release 2026-09-01 | freely available: cite, show version / date, do not alter files | labels (inheritance terms) | [hpo.jax.org](https://hpo.jax.org/) | HPO publications listed on the site |
| ClinGen dosage and validity | 2026-11-05 / 2026-12-13 | CC0 1.0 | labels (haploinsufficiency) | [clinicalgenome.org](https://www.clinicalgenome.org/) | ClinGen, attribution and access date requested |
| DisMech | v0.1.50 | code BSD-3-Clause; site CC BY 4.0; bulk-data licence "not settled yet" | labels (mechanism, penetrance), derived values only | [dismech.monarchinitiative.org](https://dismech.monarchinitiative.org/) | release tag and URL |
| Badonyi and Marsh 2024 | OSF z4dcp, table S1 | CC BY 4.0 | labels (mechanism of dominant genes) | [osf.io/z4dcp](https://osf.io/z4dcp/) | doi 10.1371/journal.pone.0307312 |
| HGNC | complete set 2026-11-07 | CC0 | gene identifiers | [genenames.org](https://www.genenames.org/) | Seal et al., Nucleic Acids Res 2026 |
| gnomAD | v2.1.1 and v4 constraint | CC0 (primary data) | features | [gnomad.broadinstitute.org](https://gnomad.broadinstitute.org/) | Chen et al., Nature 2024, doi 10.1038/s41586-023-06045-0 |
| gnomAD v4 flagship repository (s_het, GeneBayes feature table) | commit 47ad465 | repository MIT; data files not separately licensed | features | [github.com/atgu/gnomAD_v4_flagship_paper](https://github.com/atgu/gnomAD_v4_flagship_paper) | medRxiv doi 10.64898/2026.03.23.26349081 |
| STRING | v12.0 | CC BY 4.0 | features (interaction network) | [string-db.org](https://string-db.org/) | STRING publication (Cite page) |
| UniProt | downloads 2026-11-04 | CC BY 4.0 | features (localisation, protein properties) | [uniprot.org](https://www.uniprot.org/) | UniProt Consortium |
| Complex Portal | 2026-10-29 | not found | features (complexes) | [ebi.ac.uk/complexportal](https://www.ebi.ac.uk/complexportal/) | Complex Portal publication |
| MitoCarta 3.0 | 2026-11-13 | not found | features (mitochondrial localisation) | [broadinstitute.org/mitocarta](https://www.broadinstitute.org/mitocarta) | Rath et al., Nucleic Acids Res 2021 |
| UCSC phyloP 100-way | hg38, 2026-11-19 | "No license is needed for the data files" | features (conservation) | [hgdownload.soe.ucsc.edu](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/phyloP100way/) | UCSC Genome Browser; Pollard et al. |
| Ensembl | release 116 | no restrictions on access or use | features (transcript structure) | [ensembl.org](https://www.ensembl.org/) | Ensembl |
| GENCODE Ribo-seq ORFs, UTRannotator | 2026-12-16 | not found / repository MIT | features (tested, not in the headline set) | [gencodegenes.org](https://www.gencodegenes.org/pages/riboseq_orfs/) | Mudge et al., Nat Biotechnol 2022 |
| Gene embeddings from functional omics (funcRVP) | repository state 2026-03-01 | repository MIT; no statement on the embedding files | features (32 principal components) | [github.com/gagneurlab/funcRVP](https://github.com/gagneurlab/funcRVP) | funcRVP repository |
| CellGemma gene embeddings | google/cellgemma-e4b, last layer | Gemma model terms not checked | features (32 principal components) | [huggingface.co/google](https://huggingface.co/google) | model card |
| Collins et al. 2022 (pHaplo / pTriplo) | Zenodo 6347673 | CC BY 4.0 | comparison only | [doi 10.5281/zenodo.6347673](https://doi.org/10.5281/zenodo.6347673) | Collins et al., Cell 2022 |
| GTEx | portal data, 2026-12-13 | GTEx Portal terms: acknowledge, keep current or say it is not | features (RNA tissue specificity) | [gtexportal.org/home/license](https://gtexportal.org/home/license) | see below |
| Jiang et al. 2020 (supplement) | Cell 2020 | Elsevier, all rights reserved | features (protein tissue specificity), training only, not redistributed | [doi 10.1016/j.cell.2020.08.036](https://doi.org/10.1016/j.cell.2020.08.036) | Jiang et al., Cell 2020 |
| OMIM | not used directly | OMIM Use Agreement forbids copying and distributing OMIM data | OMIM-derived annotations appear inside the HPO and PanelApp files | [omim.org](https://omim.org/) | OMIM, as the agreement asks |

**GTEx acknowledgement.** The data used for the analyses described in this manuscript were obtained from the GTEx Portal on 12/13/2026. GTEx-derived values that are redistributed must be the current release or be marked as not reflecting it. Protein tissue-specificity scores come from the supplement of Jiang et al. 2020 and are not redistributed with this repository or its releases.

**What a data release will contain.** Gene-level model outputs (predictions) and curated-versus-predicted flags. Values that depend on restricted sources (PanelApp England: non-commercial terms; OMIM-derived annotation) are published only after that is settled with the owner; the first GitHub release (v0.2.0) is code and documentation only.

## Contact
Questions and issues: please open a GitHub issue.

Author: Dmitrii Smirnov.
