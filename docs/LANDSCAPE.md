# Related tools and resources

What other tools predict or curate about mode of inheritance (MOI), disease mechanism, dosage sensitivity and penetrance, what they are trained on, and what MOMENT takes from them. Reviewed 2026-12-14 from the papers, repositories and data pages linked below. "Not checked" means we did not find the statement, not that it is absent.

## Mode of inheritance

| Tool | Level | Classes | Labels | Model | Validation and reported result | Downloadable scores, licence |
|---|---|---|---|---|---|---|
| MOI-Pred ([Petrazzini et al. 2024](https://doi.org/10.1016/j.crmeth.2024.100914); [code](https://github.com/rondolab/mode-of-inheritance)) | variant (missense) | AR-pathogenic / AD-pathogenic / benign | ExoVar split into AD / AR by OMIM-derived gene lists; allele-frequency-matched gnomAD benign | random forest on 78 functional, evolutionary, population-frequency and gene-level annotations | gene-stratified 10-fold CV; external ClinVar set, AUROC 0.96-0.99 | 71 M GRCh38 missense, [Zenodo 5565246](https://doi.org/10.5281/zenodo.5565246), CC BY 4.0 |
| ConMOI (same paper) | variant (missense) | as MOI-Pred | consensus of MOI-Pred, MAPPIN, MAVERICK | consensus | biobank validation (homozygous VUS enrichment) | same Zenodo record, CC BY 4.0 |
| MAPPIN ([Gosalia et al. 2017](https://doi.org/10.1093/nar/gkx730)) | variant (nsSNV) | dominant / recessive / benign | ExoVar + OMIM-derived AD / AR genes; ClinVar benign | random forest, 99 features | 10-fold CV, one variant per gene; MOI accuracy 70-79 % on two disease cohorts | [figshare 4639789](https://doi.org/10.6084/m9.figshare.4639789), CC BY-NC 4.0 (evaluation only) |
| MAVERICK ([Danzi et al. 2023](https://doi.org/10.1038/s41467-023-39306-7)) | variant (missense, nonsense, frameshift, indel) | benign / dominant / recessive | ClinVar 2020 with OMIM MOI; gnomAD benign | ensemble of 8 transformers on protein language-model embeddings | time split; auPRC > 0.94 on known genes, dominant auPRC 0.63 on novel genes | all autosomal SNVs (GRCh37 + liftover), code MIT |
| DOMINO ([Quinodoz et al. 2017](https://doi.org/10.1016/j.ajhg.2017.09.001)) | gene (autosomal) | P(AD) vs AR | hand-curated OMIM, RetNet, skeletal nosology, new genes 2009-2015 (291 AD / 694 AR) | LDA on 8 of 432 features | 10×10 CV and a time split; AUC 0.91-0.92 | [web + download](https://wwwfbm.unil.ch/domino/), licence not checked |
| CoNeS / SCoNeS ([Rapaport et al. 2021](https://doi.org/10.1073/pnas.2001248118)) | gene (autosomal) | P(AR) | OMIM, inborn errors of immunity and of neurodevelopment | random forest on 7 selection scores + DOMINO | leave-one-out; better than DOMINO on held-out disease groups | in the paper's supplement |
| Saadat & Fellay 2025 ([iScience](https://doi.org/10.1016/j.isci.2025.112812)) | gene (autosomal) | AD, AR, both; mechanism of AD genes (HI / GoF / DN) | GenCC (definitive-moderate) + OMIM; mechanism from Badonyi & Marsh | graph attention network on the protein interaction graph (78 node features); GCN on AlphaFold structures for mechanism | split by 20 % sequence-identity clusters; MOI F1 0.75 (DOMINO 0.69), mechanism F1 0.63 | proteome-wide, [Zenodo 13969533](https://zenodo.org/records/13969533), CC BY 4.0 |
| mantis-ml NDD ([Dhindsa et al. 2025](https://doi.org/10.1016/j.ajhg.2025.02.001)) | gene | monoallelic vs biallelic risk per neurodevelopmental disorder | SFARI, DDG2P by allelic requirement, OMIM DEE | semi-supervised (positive-unlabelled) | repeated CV + rare-variant burden studies; AUC 0.84-0.95 | [nddgenes.com](https://nddgenes.com), code MPL-2.0 |

## Mechanism, dosage and penetrance

| Tool / resource | Level | Classes | Labels | Model | Downloadable, licence |
|---|---|---|---|---|---|
| PEPPER (gnomAD v4 flagship, [medRxiv 2026](https://doi.org/10.64898/2026.03.23.26349081); [code](https://github.com/atgu/gnomAD_v4_flagship_paper)) | gene × disease | mechanism (LoF / GoF / DN / composite), inheritance, penetrance 1-5, severity | up to 50 PubMed abstracts per gene read by LLM agents | LLM agent chain + Monte Carlo | 21,955 genes, MIT |
| OMELET / DisPo (same paper) | gene | continuous disease-gene scores | PEPPER score as target / prior | XGBoost on gene features, then Beta-Poisson with missense-constraint counts | supplementary dataset, MIT |
| MechPredict = [Badonyi & Marsh 2024](https://doi.org/10.1371/journal.pone.0307312) (VEP plugin) | gene | pDN, pGoF, pLoF | 1,270 dominant genes from OMIM + DDG2P, hand-checked | polynomial SVM on structural and sequence features | UniProt proteome, [OSF z4dcp](https://osf.io/z4dcp/), CC BY 4.0 |
| mLOF ([Badonyi & Marsh 2025](https://doi.org/10.1038/s41467-025-63234-3)) | variant set → gene / phenotype | LoF vs non-LoF | OMIM phenotype-level variants, ClinVar | density model on energy-disruption × ΔΔG | 2,837 phenotypes in 1,979 genes, [OSF ah2uc](https://osf.io/ah2uc/), MIT |
| [Gerasimavicius et al. 2022](https://doi.org/10.1038/s41467-022-31686-6) | variant / gene groups | AR-LoF, AD-HI, AD-DN, AD-GoF | OMIM read by hand + ClinGen HI | analysis (ΔΔG, structure), not a predictor | 1,261 genes, CC BY 4.0 |
| pHaplo / pTriplo ([Collins et al. 2022](https://doi.org/10.1016/j.cell.2022.06.036)) | gene (autosomal) | P(haploinsufficient), P(triplosensitive) | rare CNVs in 950,278 people + curated truth sets | ensemble of 8 models on 145 gene features | 18,641 genes, [Zenodo 6347673](https://doi.org/10.5281/zenodo.6347673), CC BY 4.0 |
| [ClinGen Dosage Sensitivity](https://search.clinicalgenome.org/kb/gene-dosage) | gene / region | HI and TS scores (0-3, 30 = AR, 40 = unlikely) | expert curation | — | FTP TSV / BED, CC0 |
| [Gene2Phenotype](https://www.ebi.ac.uk/gene2phenotype/) | gene × disease | LoF / GoF / DN / undetermined; support inferred vs evidence | expert curation per panel | — | per-panel CSV; licence not checked |
| [DisMech](https://dismech.monarchinitiative.org/) (Monarch) | disorder × gene / variant | LoF, GoF, partial LoF (hypomorph), DN, hypermorph, neomorph; penetrance complete / incomplete / % | AI-assisted curation with human review, PMID-quoted | — | KGX / YAML; code BSD-3, site CC BY 4.0, bulk-data licence not yet settled (derived use only) |
| LoGoFunc ([Stein et al. 2023](https://doi.org/10.1186/s13073-023-01261-9)) | variant (missense) | pathogenic GoF / LoF / neutral | HGMD + ClinVar labelled by text mining; gnomAD neutral | LightGBM ensemble, 474 features | all canonical missense, [Zenodo 10126185](https://doi.org/10.5281/zenodo.10126185) |
| PreMode ([Zhong et al. 2025](https://doi.org/10.1038/s41467-025-62318-4)) | variant (missense), gene-specific | GoF / LoF and other modes of action | LoGoFunc-type labels, MaveDB, funNCion | equivariant GNN + ESM2 | five genes precomputed |
| funNCion ([Heyne et al. 2020](https://doi.org/10.1126/scitranslmed.aay6848)) | variant, sodium / calcium channels | LoF vs GoF | channel variants | ML (R) | SCN / CACNA1 genes, GPL-2.0 |

## What MOMENT takes from this

**Labels**
- MOI: HPO `phenotype.hpoa` inheritance annotations and GenCC (definitive / strong / moderate) next to G2P, PanelApp, ClinGen, Orphanet and OMIM-derived evidence.
  - "Both AD and AR" is its own outcome (about one gene in six); several tools drop these genes.
  - Non-disease, susceptibility and provisional OMIM entries are excluded.
- Mechanism:
  - the Badonyi & Marsh curated dominant-gene set (CC BY);
  - ClinGen HI / TS scores: 3 = positive, 40 = explicit negative;
  - G2P mechanism, weighted by its evidence-vs-inferred support field; "undetermined" is treated as missing;
  - DisMech for hypomorph, hypermorph and penetrance.
  - The mechanism target is multi-label per gene-disease pair: many dominant genes have both LoF and non-LoF disorders.
- Penetrance: DisMech and PEPPER penetrance fields as weak labels with their PMIDs; no genome-wide curated penetrance table exists.
- Model outputs (PEPPER, OMELET, MechPredict, pHaplo / pTriplo, DOMINO) are comparators and ablation arms, never labels or headline features.

**Features we add (label-free)**
- Selection and intolerance: s_het, pRec / pNull, UNEECON, RVIS, GDI, GeVIR; promoter / 5'UTR conservation.
- Protein structure and interactions:
  - FoldX ΔΔG summaries, the ESM-1v / ΔΔG ratio, interface propensity and pLDDT;
  - protein-interaction topology / graph embeddings (STRING ≥ 0.7, BioGRID, HuRI).
- Biology: mRNA half-life, paralogue count and identity, mitochondrial localisation (recessive genes are about three times more often mitochondrial).
- The label-free part of the Collins 145-feature gene matrix (chromatin, expression-outlier intolerance, structural-variant counts), not only the trained pHaplo / pTriplo.

**Leakage we avoid**
- Features computed from known disease genes are ablation-only:
  - network distance or counts to OMIM / training genes (DOMINO, MAPPIN, MOI-Pred's STRING features);
  - OMELET's XGB stage, which is fitted to the literature score.
- Comparisons with a trained tool drop that tool's training genes.

**Validation**
- Three splits on the same genes:
  - gene-grouped CV by paralogue family;
  - a sequence-cluster split (20 % identity);
  - a time split (genes first described after the training cut-off).
- The time split is the one that tests genuinely new genes; MAVERICK's dominant auPRC falls from above 0.94 on known genes to 0.63 on novel genes.
- Variant-level tools are compared after aggregating to genes, and MOMENT may add a variant-level arm: the gene prior from MOMENT combined with a variant-effect score, as MOI-Pred and MAVERICK do.

**Published numbers to beat**
- MOI, gene level: F1 0.75 (Saadat & Fellay 2025).
- Mechanism, gene level: F1 0.63 (Saadat & Fellay); AUROC 0.71-0.76 (MechPredict).
- Missense GoF: average precision 0.52 (LoGoFunc).
